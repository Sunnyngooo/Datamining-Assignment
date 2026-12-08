"""Evaluate shared references and public topics on the original title-grouped folds."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import mean_squared_error, roc_auc_score

from abstract_sections import fit_predict
from build_submission import kernel_for, load_embeddings
from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, HERE, REFERENCES, UPPER, finish_evaluation
from fetch_openalex_metadata import doi_keys
from openalex_bibliography import metadata_features

OUTPUT = HERE.parent / "results" / "citation_graph"


def read_graph(papers):
    records = {}
    digest = sha256()
    for path in sorted((OUTPUT / "pages").glob("page_*.json")):
        data = path.read_bytes()
        digest.update(data)
        for row in json.loads(data)["records"]:
            records[row["id"].rsplit("/", 1)[-1]] = row
    if not records:
        raise FileNotFoundError("Fetch OpenAlex graph pages with --citation-graph")
    matches = metadata_features(papers, records).openalex_id
    work = [records.get(key, {}) for key in matches]
    references = [set(rec.get("referenced_works") or []) for rec in work]
    return work, references, matches.notna().to_numpy(), digest.hexdigest()


def concept_weights(record):
    weights = {}
    for rank, topic in enumerate((record.get("topics") or [])[:3], start=1):
        for key, scale in (("id", 1.), ("subfield", .3)):
            value = topic.get(key)
            identifier = value.get("id") if isinstance(value, dict) else value
            if identifier:
                weights[identifier] = max(weights.get(identifier, 0.), scale / rank)
    for keyword in (record.get("keywords") or [])[:8]:
        if keyword.get("id"):
            weights[keyword["id"]] = .35 * float(keyword.get("score", 1.))
    return weights


def coupling(features, fit, query):
    mapping = DictVectorizer(dtype=np.float64)
    train = mapping.fit_transform([features[i] for i in fit])
    held = mapping.transform([features[i] for i in query])
    encoder = TfidfTransformer().fit(train)
    train = encoder.transform(train)
    held = encoder.transform(held)
    return (train @ train.T).toarray(), (held @ train.T).toarray()


def fit_graph(train, test, folds, graph, references):
    papers = pd.concat((train, test), ignore_index=True)
    names = [record.get("id") for record in graph]
    ref_entries = [{ref: 1. for ref in refs} for refs in references]
    concepts = [concept_weights(rec) for rec in graph]
    embeddings = load_embeddings(papers.id.to_numpy())
    labels = train.Label.to_numpy()
    targets = np.column_stack(((labels - 1) / 4, labels > 1))
    doi = doi_keys(train)
    test_rows = np.arange(len(train), len(papers))
    modes = ("control", "ref_kernel", "topic_kernel", "joint_kernel", "direct_delta")
    oof = {mode: np.full((len(train), 2), np.nan) for mode in modes}
    deploy = {mode: [] for mode in modes}
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        blocked = set(doi.iloc[valid]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(blocked).to_numpy())
        query = np.r_[valid, test_rows]
        blocks = kernel_for(train.iloc[fit], papers.iloc[query], embeddings, fit, query)
        ref = coupling(ref_entries, fit, query)
        topic = coupling(concepts, fit, query)
        y = targets[fit]
        control = fit_predict(blocks[0].copy(), blocks[1], y)
        predictions = {"control": control}
        for mode, ref_weight, topic_weight in (("ref_kernel", .4, 0.), ("topic_kernel", 0., .4), ("joint_kernel", .3, .3)):
            design, cross = (base + ref_weight * r + topic_weight * t for base, r, t in zip(blocks, ref, topic, strict=True))
            predictions[mode] = fit_predict(design, cross, y)
        # A direct edge can be informative even if the two reference lists have no terms in common.
        backwards = np.array([[names[j] in references[i] for j in fit] for i in query], dtype=float)
        forwards = np.array([[names[i] in references[j] for j in fit] for i in query], dtype=float)
        affinities = .7 * ref[1] + backwards + forwards
        affinities[affinities < .08] = 0
        fit_scores = fit_predict(blocks[0].copy(), blocks[0], y)
        residual = affinities @ (y - fit_scores) / (affinities.sum(axis=1, keepdims=True) + 4)
        predictions["direct_delta"] = control + residual
        for mode, score in predictions.items():
            oof[mode][valid] = score[:len(valid)]
            deploy[mode].append(score[len(valid):])
        print(f"Citation graph fold {fold}/5 | direct edges {int(backwards.sum()+forwards.sum())}", flush=True)
    return oof, {mode: np.mean(scores, axis=0) for mode, scores in deploy.items()}


def priority_policies(existing, predictions, covered):
    gate, order = existing[UPPER]
    abs_gate, abs_order = existing[ABSTRACT]
    outputs = {}
    for mode in ("control", "ref_kernel", "topic_kernel", "joint_kernel", "direct_delta"):
        gain, _ = predictions[mode].T
        outputs[mode + "_standalone"] = (gain, gain)
        if mode == "control":
            continue
        delta_gain, delta_worthwhile = (predictions[mode] - predictions["control"]).T
        select = .5 * np.clip(delta_gain + .3 * delta_worthwhile, -.14, .14) * covered
        rank = .5 * np.clip(delta_gain, -.14, .14) * covered
        outputs[mode + "_upper"] = (gate + select, order + rank)
        outputs[mode + "_abstract"] = (abs_gate + select, abs_order + rank)
    return outputs


def main():
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    papers = pd.concat((train, test), ignore_index=True)
    graph, references, matched, snapshot = read_graph(papers)
    covered = matched & np.array([bool(refs or rec.get("topics")) for rec, refs in zip(graph, references, strict=True)])
    print(f"Verified graph coverage: {covered[:len(train)].sum()} train | {covered[len(train):].sum()} test", flush=True)
    prediction, predicted_test = fit_graph(train, test, folds, graph, references)
    oof = {name: original_oof[name] for name in REFERENCES}
    deployed = {name: original_test[name] for name in REFERENCES}
    oof.update(priority_policies(oof, prediction, covered[:len(train)]))
    deployed.update(priority_policies(deployed, predicted_test, covered[len(train):]))
    modes = tuple(name for name in oof if name not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, OUTPUT, modes)
    eligible = covered[:len(train)] & train.venue.isin(test.venue).to_numpy()
    labels = train.Label.to_numpy()[eligible]
    diagnostic = []
    for mode, score in prediction.items():
        gain, worthwhile = score[eligible].T
        diagnostic.append(dict(method=mode, n=len(labels), gain_rmse=mean_squared_error((labels-1)/4, gain)**.5,
                               worthwhile_auc=roc_auc_score(labels > 1, worthwhile)))
    pd.DataFrame(diagnostic).to_csv(OUTPUT / "graph_diagnostics.csv", index=False)
    decision.update(snapshot_sha256=snapshot, graph_train=int(covered[:len(train)].sum()),
                    graph_test=int(covered[len(train):].sum()),
                    reference_train=sum(bool(item) for item in references[:len(train)]),
                    reference_test=sum(bool(item) for item in references[len(train):]))
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
