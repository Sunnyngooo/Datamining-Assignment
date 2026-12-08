"""Calibrate SPECTER2 and evaluate a whole-cohort cutoff on held-out halves."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score

BASE_FRACTION = 358 / 596
LIMITS = (.55, .70)
SAMPLE_SEED = 42
SCORE_COLUMNS = ["raw_gain", "worthwhile_probability"]


def align(frame, ids):
    if frame.id.duplicated().any() or set(frame.id) != set(ids):
        raise ValueError("Prediction IDs differ from input IDs")
    return frame.set_index("id").loc[ids].reset_index()


def read_archive(archive_path, train_path, test_path, train, test):
    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for path in (train_path, test_path):
            raw = path.read_bytes()
            expected = manifest["data_sha256"][path.name]
            if sha256(raw).hexdigest() != expected and sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
                raise ValueError(f"Input differs from the archived training run: {path}")

        def read(name):
            return pd.read_csv(BytesIO(archive.read(name)), dtype={"id": str})

        oof = align(read("oof_title_multiseed.csv"), train.id)
        fold_map = align(read("folds.csv"), train.id)
        test_fold = read("test_fold_raw_title_multiseed.csv")
        test_average = align(read("test_raw_title_multiseed.csv"), test.id)
    np.testing.assert_array_equal(oof.Label, train.Label)
    np.testing.assert_array_equal(oof.venue, train.venue)
    np.testing.assert_array_equal(oof.fold, fold_map.fold)
    if fold_map.groupby("group", dropna=True).fold.nunique().gt(1).any():
        raise ValueError("A nonempty title group crosses the archived folds")
    folds = oof.fold.to_numpy(dtype=int)
    np.testing.assert_array_equal(np.unique(folds), np.arange(1, 6))
    np.testing.assert_array_equal(np.unique(test_fold.fold), np.arange(1, 6))
    by_fold = np.stack([
        align(test_fold.loc[test_fold.fold == fold], test.id)[SCORE_COLUMNS].to_numpy(dtype=float)
        for fold in range(1, 6)
    ])
    np.testing.assert_allclose(by_fold.mean(axis=0), test_average[SCORE_COLUMNS], rtol=1e-6, atol=1e-8)
    values = oof[SCORE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(by_fold).all():
        raise ValueError("A raw prediction is nonfinite")
    return folds, fold_map.group.fillna(fold_map.id).to_numpy(), values, by_fold


def probability_features(values):
    worthwhile = np.clip(values[:, 1], 1e-5, 1 - 1e-5)
    return np.column_stack((values[:, 0], np.log(worthwhile / (1 - worthwhile))))


def fit_calibration(values, labels):
    gain = LinearRegression(positive=True).fit(values[:, :1], (labels - 1) / 4)
    worthwhile = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=1000))
    worthwhile.fit(probability_features(values), labels > 1)
    return gain, worthwhile


def calibrated(models, values):
    gain, worthwhile = models
    g = np.clip(gain.predict(values[:, :1]), 0, 1)
    p = worthwhile.predict_proba(probability_features(values))[:, 1]
    # For labels in [1, 5], mean gain <= P(label > 1) and >= .25*P(label > 1).
    return np.column_stack((np.clip(g, .25 * p, p), p))


def fit_cross_fitted(train, folds, title_groups, raw_oof, raw_test_by_fold):
    labels = train.Label.to_numpy(dtype=int)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    estimates = np.full_like(raw_oof, np.nan)
    test_estimates = []
    held_out_blocks = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SAMPLE_SEED + fold)
        # Calibrators use only base predictions from one base fold. Base training
        # has already excluded the entire fold before any calibration split.
        for fit, valid in splitter.split(raw_oof[rows], labels[rows], groups=title_groups[rows]):
            fit_rows, valid_rows = rows[fit], rows[valid]
            held_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[~doi.iloc[fit_rows].isin(held_doi).to_numpy()]
            models = fit_calibration(raw_oof[fit_rows], labels[fit_rows])
            estimates[valid_rows] = calibrated(models, raw_oof[valid_rows])
            held_out_blocks.append((fold, valid_rows))
        models = fit_calibration(raw_oof[rows], labels[rows])
        test_estimates.append(calibrated(models, raw_test_by_fold[fold-1]))
    if not np.isfinite(estimates).all() or not np.isfinite(test_estimates).all():
        raise ValueError("Missing calibrated probabilities")
    return estimates, np.mean(test_estimates, axis=0), held_out_blocks


def expected_curve(order, estimates, split_size):
    n = len(order)
    adjusted_rank = 1.0 + np.arange(n) * (split_size - 1) / max(n - 1, 1)
    weight = 1.0 / np.log2(1.0 + adjusted_rank)
    gain, probability = estimates[order].T
    q = np.cumsum(weight * gain) / np.cumsum(weight)
    r = np.cumsum(probability) / max(probability.sum(), 1e-8)
    return 2.0 * q * r / np.maximum(q + r, 1e-8)


def priority_from_order(order, count):
    priority = np.zeros(len(order), dtype=int)
    priority[order[:count]] = np.arange(count, 0, -1)
    return priority


def policies(raw, estimates, ids):
    n = len(ids)
    order = np.lexsort((ids, -raw))
    curve = expected_curve(order, estimates, n // 2)
    lower, upper = round(LIMITS[0] * n), round(LIMITS[1] * n)
    candidate_counts = np.arange(lower, upper + 1)
    baseline = round(BASE_FRACTION * n)
    # Prefer the cutoff closest to baseline for exact ties.
    preference = np.lexsort((candidate_counts, np.abs(candidate_counts - baseline), -curve[candidate_counts - 1]))
    direct = int(candidate_counts[preference[0]])
    counts = {
        "fixed_333": round(333 / 596 * n),
        "fixed_358": baseline,
        "fixed_387": round(387 / 596 * n),
        "adaptive": direct,
        "adaptive_half_step": round((direct + baseline) / 2),
    }
    return {name: priority_from_order(order, count) for name, count in counts.items()}, curve


def evaluate_cohorts(train, test, raw, estimates, held_out_blocks, draws):
    y = train.Label.to_numpy()
    ids = train.id.to_numpy(dtype=str)
    venues = test.venue.value_counts().sort_index()
    pools = {venue: np.flatnonzero(train.venue.eq(venue).to_numpy()) for venue in venues.index}
    eligible = np.flatnonzero(train.venue.isin(venues.index).to_numpy())
    rng = np.random.default_rng(SAMPLE_SEED)
    records = []

    def evaluate(screen, splits, scope, draw, fold=0):
        decisions, _ = policies(raw[screen], estimates[screen], ids[screen])
        for policy, priority in decisions.items():
            for split, grade in enumerate(splits, start=1):
                metric = compute_competition_score(y[screen][grade], priority[grade], ids[screen][grade])
                records.append({"scope": scope, "draw": draw, "half": split, "fold": fold,
                                "method": policy, "selected": int(np.count_nonzero(priority)), **metric})

    for draw in range(draws):
        matched = np.concatenate([rng.choice(pools[v], size=int(count), replace=False) for v, count in venues.items()])
        random = rng.choice(eligible, size=len(test), replace=False)
        for scope, cohort in (("venue_matched", matched), ("unstratified", random)):
            shuffled = rng.permutation(len(cohort))
            halves = np.array_split(shuffled, 2)
            evaluate(cohort, halves, scope, draw)

    # All rows inside a held-out calibration block are scored by the same base and
    # calibration models, with no labels from the block used by either model fit.
    for draw, (fold, rows) in enumerate(held_out_blocks):
        cohort = rows[np.isin(rows, eligible)]
        halves = np.array_split(rng.permutation(len(cohort)), 2)
        evaluate(cohort, halves, "held_out_calibration_block", draw, fold)
    return pd.DataFrame(records)


def summarize(metrics):
    results = []
    for scope, table in metrics.groupby("scope", sort=False):
        keys = ["fold"] if scope == "held_out_calibration_block" else ["draw"]
        means = table.groupby([*keys, "method"]).score.mean().unstack("method")
        metric_means = table.groupby("method")[["relevance", "coverage", "selected"]].mean()
        for name in means:
            delta = means[name] - means.fixed_358
            results.append({"scope": scope, "method": name, "score": means[name].mean(), "delta": delta.mean(),
                            "wins": int(delta.gt(0).sum()), "pairs": len(delta),
                            "win_fraction": delta.gt(0).mean(), "q05_delta": delta.quantile(.05),
                            "q95_delta": delta.quantile(.95), **metric_means.loc[name].to_dict()})
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home()/"Downloads/aligned_specter_oof_results.zip")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"experiments/lexical_and_stacking/results/adaptive_cutoff")
    parser.add_argument("--draws", type=int, default=500)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("Draw count must be positive")
    train_path, test_path = ROOT/"data/train.csv", ROOT/"data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train.venue), train_flag=False)
    folds, groups, raw_oof, raw_test = read_archive(args.archive, train_path, test_path, train, test)
    estimates_oof, estimates_test, blocks = fit_cross_fitted(train, folds, groups, raw_oof, raw_test)
    metrics = evaluate_cohorts(train, test, raw_oof[:, 0], estimates_oof, blocks, args.draws)
    summary = summarize(metrics)
    ids = test.id.to_numpy(dtype=str)
    test_gain = raw_test.mean(axis=0)[:, 0]
    test_policies, curve = policies(test_gain, estimates_test, ids)
    reference = ROOT/"submissions/candidates/aligned_specter_title_gain_60_top358.csv"
    if reference.is_file() and args.archive.name == "aligned_specter_oof_results.zip":
        saved = align(pd.read_csv(reference, dtype={"id": str}), ids)
        np.testing.assert_array_equal(test_policies["fixed_358"], saved.priority)
    counts = {name: int(np.count_nonzero(priority)) for name, priority in test_policies.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir/"summary.csv", index=False)
    metrics.to_csv(args.output_dir/"paired_halves.csv", index=False)
    pd.DataFrame({"k": np.arange(1, len(test)+1), "estimated_score": curve}).to_csv(
        args.output_dir/"test_expected_curve.csv", index=False)

    winners = []
    for method in ("adaptive", "adaptive_half_step"):
        evidence = summary.loc[summary.method == method].set_index("scope")
        paired = evidence.loc[["venue_matched", "unstratified"]]
        if (paired.delta.ge(.005) & paired.win_fraction.ge(.70)).all() and evidence.loc[
            "held_out_calibration_block", "wins"
        ] >= 4 and counts[method] != counts["fixed_358"]:
            winners.append(method)
    venue_scores = summary.loc[summary.scope == "venue_matched"].set_index("method").score
    method = max(winners, key=venue_scores.get, default=None)
    candidate = None
    if method:
        candidate = ROOT/"submissions/candidates"/f"aligned_specter_{method}_top{counts[method]}.csv"
        proposal = pd.DataFrame({"id": ids, "priority": test_policies[method]})
        candidate.parent.mkdir(parents=True, exist_ok=True)
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposal)
        else:
            proposal.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, test_path)

    decision = {
        "candidate": str(candidate) if candidate else None,
        "archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "test_selection_counts": counts,
        "cohorts_per_mix": args.draws,
        "cohort_size": len(test), "held_out_blocks": len(blocks),
        "criterion": "+0.005 and >=70% wins in both cohort mixes, plus >=4/5 fold wins",
    }
    (args.output_dir/"decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
