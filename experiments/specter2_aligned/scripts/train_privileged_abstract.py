"""Test grade and similarity distillation from verified scientific abstracts."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import torch
from torch.nn import functional as F

from abstract_distillation import BATCH, EPOCHS, SEEDS, TitleHead, train_scaled_features
from abstract_sections import embed_sections, load_sections
from build_submission import TEST_CSV, TRAIN_CSV, load_embeddings, load_specter
from evaluate_daily_shortlist import YEAR_BLOCKS
from evaluate_grade_distribution import GAIN, validate_probabilities
from fetch_openalex_metadata import doi_keys
from shortlist_verifier import make_priority
from specter_adapter_ablation import embed
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score


OUTPUT = Path(__file__).resolve().parent.parent / "results" / "abstract_followup_20261207"
MODES = ("semantic_control", "soft_grade_teacher", "abstract_similarity")


def remove_duplicates(fit, held, titles, dois):
    same_title = titles.iloc[fit].isin(set(titles.iloc[held]) - {""})
    same_doi = dois.iloc[fit].isin(set(dois.iloc[held]) - {""})
    return fit[~(same_title | same_doi).to_numpy()]


def crossfit_grade_teacher(fit, folds, titles, dois, raw_features, metadata, abstract, supported, labels):
    """Produce soft grade targets without training either teacher on its target paper."""
    matched = fit[supported[fit]]
    title_prediction = np.zeros((len(labels), 5), dtype=np.float32)
    abstract_prediction = np.zeros_like(title_prediction)
    for inner in np.unique(folds[matched]):
        held = matched[folds[matched] == inner]
        other = remove_duplicates(matched[folds[matched] != inner], held, titles, dois)
        title_features = train_scaled_features(raw_features, metadata, other)
        all_features = train_scaled_features((*raw_features, abstract), metadata, other)
        for features, target in ((title_features, title_prediction), (all_features, abstract_prediction)):
            model = LogisticRegression(C=.05, max_iter=250).fit(features[other], labels[other])
            if not np.array_equal(model.classes_, np.arange(5)):
                raise ValueError("Every teacher fit needs all five grades")
            target[held] = model.predict_proba(features[held])
    validate_probabilities(title_prediction[matched], len(matched))
    validate_probabilities(abstract_prediction[matched], len(matched))
    teacher_loss = log_loss(labels[matched], abstract_prediction[matched], labels=np.arange(5))
    control_loss = log_loss(labels[matched], title_prediction[matched], labels=np.arange(5))
    return abstract_prediction[fit], control_loss, teacher_loss


def fit_student(features, query, labels, semantic, matched, soft_grades, mode, seed, device):
    torch.manual_seed(seed)
    features, query, labels, semantic, matched, soft_grades = (
        torch.as_tensor(value, device=device) for value in (features, query, labels, semantic, matched, soft_grades)
    )
    model = TitleHead(features.shape[1], semantic.shape[1], 32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    thresholds = labels[:, None].gt(torch.arange(4, device=device)).float()
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(features), device=device).split(BATCH):
            hidden = model.hidden(features[rows])
            logits = model.grades(hidden)
            cumulative = 1 - logits.softmax(1).cumsum(1)[:, :-1]
            loss = F.cross_entropy(logits, labels[rows])
            loss = loss + .35 * F.binary_cross_entropy(cumulative.clamp(1e-6, 1 - 1e-6), thresholds[rows])
            predicted = model.abstract(hidden)
            target = semantic[rows]
            mask = matched[rows].float()
            loss = loss + .45 * ((predicted - target).square().mean(1) * mask).sum() / mask.sum().clamp_min(1)
            if mode == "soft_grade_teacher":
                soft_loss = -(logits.log_softmax(1) * soft_grades[rows]).sum(1)
                loss = loss + .45 * (soft_loss * mask).sum() / mask.sum().clamp_min(1)
            if mode == "abstract_similarity":
                normalized = F.normalize(predicted, dim=1, eps=1e-6)
                target_norm = F.normalize(target, dim=1, eps=1e-6)
                error = normalized @ normalized.T - target_norm @ target_norm.T
                pair_mask = torch.outer(mask, mask) - torch.diag(mask)
                loss = loss + .45 * (error.square() * pair_mask).sum() / pair_mask.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        return model.grades(model.hidden(query)).softmax(1).cpu().numpy()


def run_split(fit, query, number, folds, labels, raw, metadata, abstract, supported, titles, dois, device):
    matched = supported[fit]
    projections = np.zeros((len(fit), 48), dtype=np.float32)
    projections[matched] = PCA(n_components=48, whiten=True, random_state=42).fit_transform(abstract[fit[matched]]).clip(-4, 4)
    teacher, title_loss, abstract_loss = crossfit_grade_teacher(fit, folds, titles, dois, raw, metadata, abstract, supported, labels)
    features = train_scaled_features(raw, metadata, fit)
    predictions = {}
    for mode in MODES:
        values = [fit_student(features[fit], features[query], labels[fit], projections, matched, teacher, mode,
                              seed + 1000 * number, device) for seed in SEEDS]
        predictions[mode] = np.mean(values, axis=0)
        validate_probabilities(predictions[mode], len(query))
    return predictions, dict(fit_rows=len(fit), matched_rows=int(matched.sum()), title_logloss=title_loss,
                             abstract_logloss=abstract_loss)


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, _, _ = load_specter(train, test)
    ids = train.id.to_numpy(dtype=str)
    labels = train.Label.to_numpy(dtype=int) - 1
    rows = np.arange(len(train))
    future = np.arange(len(train), len(train) + len(test))
    titles = normalize_title(train.title)
    dois = doi_keys(train)
    frame = pd.concat((train, test), ignore_index=True)
    raw = (*embed(frame).values(), load_embeddings(frame.id.to_numpy()))
    metadata = pd.get_dummies(frame[["venue", "year"]], columns=["venue"], dtype=float).fillna(0)
    supported, starts, ends = load_sections(frame)
    abstract = embed_sections(frame, supported, starts, ends)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Privileged abstract fits on {device} | matched {supported[:len(train)].sum()}/{len(train)}", flush=True)
    diagnostics, year_scores = [], []
    oof = {mode: np.empty((len(train), 5), dtype=np.float32) for mode in MODES}
    deployed = {mode: [] for mode in MODES}
    for fold in range(1, 6):
        held = rows[folds == fold]
        fit = remove_duplicates(rows[folds != fold], held, titles, dois)
        query = np.r_[held, future]
        predictions, diagnostic = run_split(fit, query, fold, folds, labels, raw, metadata, abstract, supported, titles, dois, device)
        for mode, values in predictions.items():
            oof[mode][held] = values[:len(held)]
            deployed[mode].append(values[len(held):])
        diagnostics.append(dict(scope="grouped_oof", block=fold, **diagnostic))
        print(f"Grouped fold {fold}/5 | {diagnostic}", flush=True)
    artefact = OUTPUT / "aligned_predictions.npz"
    with artefact.with_suffix(".tmp").open("wb") as output:
        np.savez_compressed(output, ids=ids, test_ids=test.id.to_numpy(dtype=str), folds=folds,
                            **{f"oof_{mode}": oof[mode] for mode in MODES},
                            **{f"test_{mode}": np.stack(deployed[mode]).mean(0) for mode in MODES},
                            **{f"test_folds_{mode}": np.stack(deployed[mode]) for mode in MODES})
    artefact.with_suffix(".tmp").replace(artefact)
    for block, (start, end) in enumerate(YEAR_BLOCKS, start=1):
        mask = train.year.between(start, end).to_numpy(dtype=bool)
        held = rows[mask]
        fit = remove_duplicates(rows[~mask], held, titles, dois)
        predictions, diagnostic = run_split(fit, held, block, folds, labels, raw, metadata, abstract, supported, titles, dois, device)
        for mode, values in predictions.items():
            gain = values @ GAIN
            priority = make_priority(ids[held], gain, gain)
            metrics = compute_competition_score(labels[held] + 1, priority, ids[held])
            year_scores.append(dict(start=start, end=end, method=mode, held=len(held), **metrics))
        diagnostics.append(dict(scope="held_year", block=f"{start}-{end}", **diagnostic))
        print(f"Held years {start}-{end} | {diagnostic}", flush=True)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / "teacher_diagnostics.csv", index=False)
    pd.DataFrame(year_scores).to_csv(OUTPUT / "held_year_scores.csv", index=False)
    settings = dict(epochs=EPOCHS, batch=BATCH, seeds=SEEDS, modes=MODES, years=YEAR_BLOCKS,
                    train_sha256=sha256(TRAIN_CSV.read_bytes()).hexdigest(),
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / "training.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
