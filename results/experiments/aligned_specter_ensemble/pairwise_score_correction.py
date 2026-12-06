"""Fit pairwise corrections to aligned SPECTER2 scores without using Kaggle scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate_grade_distribution import GAIN, assess_policies, read_distributions
from residual_ranker import metadata_features
from shortlist_verifier import fit_verifier, model_features
from src.data.data import load_input

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "pairwise_score_correction"
MODES = ("pairwise_selection", "pairwise_order", "pairwise_both")
CORRECTION_SCALE = .10
TEMPERATURE = .20
REGULARIZATION = .08


def design(meta, title, ordinal, kernel, hard, scibert):
    features = model_features(meta, title, ordinal, kernel)
    for name, distribution in (("hard", hard), ("scibert", scibert)):
        features[f"{name}_gain"] = distribution @ GAIN
        features[f"{name}_worthwhile"] = 1 - distribution[:, 0]
        features[f"{name}_upper"] = distribution[:, 3:].sum(axis=1)
    return features


def fit_ranker(frame, anchor, label, *, selection):
    scaler = StandardScaler().fit(frame)
    features = np.clip(scaler.transform(frame), -4, 4)
    gain = (label - 1) / 4
    utility = gain + .5 * (label > 1) if selection else gain
    higher, lower = np.nonzero(utility[:, None] > utility[None, :])
    if not len(higher):
        raise ValueError("Pairwise fit needs at least two grades")
    if selection:
        cutoff = np.quantile(anchor, 1 - 358 / 596)
        weight = np.exp(-np.abs(anchor - cutoff) / .16)
    else:
        ranks = np.argsort(np.argsort(-anchor, kind="stable"), kind="stable")
        weight = 1 / np.log2(2 + .5 * ranks)
    pair_weight = np.sqrt(weight[higher] * weight[lower]) * (utility[higher] - utility[lower])
    pair_weight /= pair_weight.sum()
    differences = CORRECTION_SCALE / TEMPERATURE * (features[higher] - features[lower])
    margin = (anchor[higher] - anchor[lower]) / TEMPERATURE

    def objective(parameters):
        score = differences @ parameters + margin
        loss = np.dot(pair_weight, np.logaddexp(0, -score)) + .5 * REGULARIZATION * parameters @ parameters
        gradient = differences.T @ (-pair_weight * expit(-score)) + REGULARIZATION * parameters
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Pairwise fit failed: {result.message}")
    return scaler, result.x


def corrections(fitted, frame):
    scale, weights = fitted
    score = CORRECTION_SCALE * (np.clip(scale.transform(frame), -4, 4) @ weights)
    return np.clip(score, -.10, .10)


def crossfit(train, test, folds, held, features, query, anchors):
    labels = train.Label.to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    oof = np.full((len(train), 2), np.nan)
    predicted = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)

        def fit_and_predict(fit, predict):
            return np.column_stack([
                corrections(fit_ranker(features.iloc[fit], anchor[fit], labels[fit], selection=selection), predict)
                for anchor, selection in zip(anchors, (True, False), strict=True)
            ])

        for source, valid in held:
            if source != fold:
                continue
            held_doi = set(doi.iloc[valid]) - {""}
            fit = rows[~np.isin(rows, valid) & ~doi.iloc[rows].isin(held_doi).to_numpy()]
            oof[valid] = fit_and_predict(fit, features.iloc[valid])
        predicted.append(fit_and_predict(rows, query[fold - 1]))
        print(f"Pairwise correction fold {fold}/5", flush=True)
    test_values = np.mean(predicted, axis=0)
    if test_values.shape != (len(test), 2) or not np.isfinite(oof).all() or not np.isfinite(test_values).all():
        raise ValueError("Pairwise predictions are incomplete")
    return oof, test_values


def policies(raw, ordinal, upper, delta):
    rank = raw + .2 * upper
    gate = .8 * raw + .2 * ordinal
    select, order = (.65 * delta).T
    return {
        "title_baseline": (raw, raw),
        "ordinal_reference": (gate, gate),
        "upper_tail_reference": (raw, rank),
        "static_combination": (gate, rank),
        "pairwise_selection": (gate + select, rank),
        "pairwise_order": (raw, rank + order),
        "pairwise_both": (gate + select, rank + order),
    }


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    hard_oof, hard_test, _ = read_distributions(HERE / "hard_pairs_local_output/graded_results", train, test, folds, [42, 123])
    scibert_oof, scibert_test, _ = read_distributions(HERE / "scibert_local_output/graded_results", train, test, folds, [42])
    meta = metadata_features(pd.concat((train, test), ignore_index=True))
    x = design(meta.iloc[:len(train)], title_oof, ordinal_oof, kernel_oof, hard_oof, scibert_oof)
    query = []
    for fold in range(1, 6):
        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["test_ids"], test.id)
            index = fold - 1
            query.append(design(meta.iloc[len(train):], title_test[index], data["test"], kernel_test[index],
                                hard_test[index], scibert_test[index]))
    delta_oof, delta_test = crossfit(train, test, folds, held, x, query, (.8 * raw_oof + .2 * ordinal_oof, raw_oof))
    decision = assess_policies(train, test, policies(raw_oof, ordinal_oof, upper_oof[:, 1], delta_oof),
                               policies(raw_test, ordinal_test, upper_test[:, 1], delta_test),
                               held, OUTPUT, "specter_pairwise_correction", MODES)
    pd.DataFrame({"id": train.id, "fold": folds, "selection_delta": delta_oof[:, 0], "rank_delta": delta_oof[:, 1]}).to_csv(
        OUTPUT / "oof_corrections.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
