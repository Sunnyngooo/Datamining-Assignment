"""Learn a title model with verified abstracts and public concepts as training targets."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from abstract_sections import embed_sections, load_sections
from build_submission import load_embeddings
from calibrate_grade_priors import prepare_grade_prior_policies
from citation_graph_ranker import concept_weights, read_graph
from evaluate_consensus_and_authors import ABSTRACT, HERE, REFERENCES, UPPER, finish_evaluation
from evaluate_grade_distribution import GAIN
from fetch_openalex_metadata import doi_keys
from specter_adapter_ablation import embed

OUTPUT = HERE.parent / "results" / "abstract_distillation"
EPOCHS = 24
BATCH = 96
SEEDS = (42, 123)
MODES = ("title_control", "with_abstract_teacher", "with_abstract_and_topic_teachers")


class TitleHead(nn.Module):
    def __init__(self, dimensions, abstract_dims, topic_dims):
        super().__init__()
        self.hidden = nn.Sequential(nn.Dropout(.12), nn.Linear(dimensions, 96), nn.LayerNorm(96),
                                    nn.GELU(), nn.Dropout(.25))
        self.grades = nn.Linear(96, 5)
        self.abstract = nn.Linear(96, abstract_dims)
        self.topics = nn.Linear(96, topic_dims)


def teacher_targets(fit_rows, abstract, supported, work):
    # Both projections are fit on the outer training rows only.
    use = supported[fit_rows]
    target = np.zeros((len(fit_rows), 48), dtype=np.float32)
    target[use] = PCA(n_components=48, whiten=True, random_state=42).fit_transform(abstract[fit_rows[use]]).clip(-4, 4)
    concepts = [concept_weights(work[i]) for i in fit_rows]
    available = np.array([bool(item) for item in concepts])
    vector = DictVectorizer().fit_transform([feature for feature in concepts if feature])
    vector = TfidfTransformer().fit_transform(vector)
    latent = TruncatedSVD(n_components=32, random_state=42).fit_transform(vector)
    topic = np.zeros((len(fit_rows), 32), dtype=np.float32)
    topic[available] = StandardScaler().fit_transform(latent).clip(-4, 4)
    return target, use, topic, available


def fit_head(x, y, query, teachers, mode, seed, device):
    torch.manual_seed(seed)
    target, has_abstract, topic, has_topic = (torch.as_tensor(arr, device=device) for arr in teachers)
    x = torch.as_tensor(x, device=device)
    y = torch.as_tensor(y, device=device)
    query = torch.as_tensor(query, device=device)
    model = TitleHead(x.shape[1], target.shape[1], topic.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x), device=device).split(BATCH):
            hidden = model.hidden(x[idx])
            logits = model.grades(hidden)
            threshold = y[idx, None].gt(torch.arange(4, device=device)).float()
            cumulative = 1 - logits.softmax(1).cumsum(1)[:, :-1]
            loss = F.cross_entropy(logits, y[idx]) + .35 * F.binary_cross_entropy(cumulative.clamp(1e-6, 1-1e-6), threshold)
            if mode != "title_control":
                mask = has_abstract[idx].float()
                error = (model.abstract(hidden) - target[idx]).square().mean(1)
                loss = loss + .45 * (error * mask).sum() / mask.sum().clamp_min(1)
            if mode == "with_abstract_and_topic_teachers":
                mask = has_topic[idx].float()
                error = (model.topics(hidden) - topic[idx]).square().mean(1)
                loss = loss + .30 * (error * mask).sum() / mask.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        result = model.grades(model.hidden(query)).softmax(1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite predictions in {mode}, seed {seed}")
    return result


def train_scaled_features(embeddings, metadata, fit):
    # Center every frozen embedding on the training fold and use a shared per-view magnitude.
    blocks = []
    for features in embeddings:
        centered = features - features[fit].mean(0)
        scale = np.sqrt(np.mean(centered[fit] ** 2))
        blocks.append(centered / max(scale, 1e-6))
    meta = StandardScaler().fit(metadata.iloc[fit]).transform(metadata)
    return np.column_stack((*blocks, 2 * meta)).astype(np.float32)


def train_all(train, test, folds, abstract, supported, work, device):
    papers = pd.concat((train, test), ignore_index=True)
    title = embed(papers)
    bge = load_embeddings(papers.id.to_numpy())
    meta = pd.get_dummies(papers[["venue", "year"]], columns=["venue"], dtype=float).fillna(0)
    doi = doi_keys(train)
    labels = train.Label.to_numpy(dtype=np.int64) - 1
    test_rows = np.arange(len(train), len(papers))
    oof = {name: np.full((len(train), 5), np.nan) for name in MODES}
    test_predictions = {name: [] for name in MODES}
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds != fold) & ~doi.isin(set(doi.iloc[held]) - {""}).to_numpy())
        query = np.r_[held, test_rows]
        features = train_scaled_features((*title.values(), bge), meta, fit)
        target = teacher_targets(fit, abstract, supported, work)
        for mode in MODES:
            values = np.mean([fit_head(features[fit], labels[fit], features[query], target, mode, seed + 1000 * fold, device)
                              for seed in SEEDS], axis=0)
            oof[mode][held] = values[:len(held)]
            test_predictions[mode].append(values[len(held):])
        print(f"Distillation fold {fold}/5 | abstract teacher {target[1].sum()} | topic teacher {target[3].sum()}", flush=True)
    return oof, {name: np.mean(prediction, axis=0) for name, prediction in test_predictions.items()}


def policies(existing, grades):
    result = {}
    base = grades["title_control"]
    for mode in MODES:
        gain = grades[mode] @ GAIN
        result[mode + "_standalone"] = (gain, gain)
        if mode == "title_control":
            continue
        change = grades[mode] - base
        change_gain = change @ GAIN
        gate_delta = .5 * np.clip(change_gain - .3 * change[:, 0], -.12, .12)
        order_delta = .5 * np.clip(change_gain, -.12, .12)
        for reference, suffix in ((UPPER, "_upper"), (ABSTRACT, "_abstract")):
            gate, order = existing[reference]
            result[mode + suffix] = (gate + gate_delta, order + order_delta)
    return result


def main():
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    papers = pd.concat((train, test), ignore_index=True)
    supported, starts, ends = load_sections(papers)
    abstract = embed_sections(papers, supported, starts, ends)
    graph, _, matched, snapshot = read_graph(papers)
    print(f"Distillation on {device} | verified abstract {supported.sum()} | verified OpenAlex work {matched.sum()}", flush=True)
    grade_oof, grade_test = train_all(train, test, folds, abstract, supported, graph, device)
    oof = {key: original_oof[key] for key in REFERENCES}
    deployed = {key: original_test[key] for key in REFERENCES}
    oof.update(policies(oof, grade_oof))
    deployed.update(policies(deployed, grade_test))
    modes = tuple(name for name in oof if name not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, OUTPUT, modes)
    mask = train.venue.isin(test.venue).to_numpy()
    truth = train.Label.to_numpy()
    diagnostics = []
    for mode, grades in grade_oof.items():
        for name, sector in (("all", mask), ("abstract_known", mask & supported[:len(train)]),
                             ("abstract_missing", mask & ~supported[:len(train)])):
            label = truth[sector]
            scores = grades[sector]
            diagnostics.append(dict(mode=mode, sector=name, rows=len(label), auc=roc_auc_score(label > 1, 1-scores[:, 0]),
                                    gain_rmse=mean_squared_error((label-1)/4, scores @ GAIN)**.5))
    pd.DataFrame(diagnostics).to_csv(OUTPUT / "teacher_diagnostics.csv", index=False)
    decision.update(snapshot_sha256=snapshot, epochs=EPOCHS, batch=BATCH, training_seeds=SEEDS,
                    abstract_train=int(supported[:len(train)].sum()), abstract_test=int(supported[len(train):].sum()),
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
