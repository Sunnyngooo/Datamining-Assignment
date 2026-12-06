"""Check grade-distribution models with paired OOF, venue/year matching, and held-out blocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score

OUTPUT = Path(__file__).resolve().parent / "grade_distribution_kaggle_output"
SEEDS = (42, 137)
MODES = ("grade_native", "grade35_selection", "grade35_selection_and_order")
GAIN = np.arange(5) / 4


def validate_probabilities(array, count):
    if array.shape != (count, 5) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("Invalid grade distribution")
    np.testing.assert_allclose(array.sum(axis=1), 1, atol=1e-6, rtol=0)


def read_distributions(folder, train, test, folds, seeds, view=None):
    oof = np.full((len(train), 5), np.nan)
    aggregate = []
    signatures = set()
    for fold in range(1, 6):
        held = folds == fold
        fold_oof, fold_test = [], []
        for seed in seeds:
            with np.load(folder / f"graded_fold{fold}_seed{seed}.npz", allow_pickle=False) as out:
                signatures.add(out["signature"].item())
                np.testing.assert_array_equal(out["valid_ids"], train.id[held])
                np.testing.assert_array_equal(out["test_ids"], test.id)
                valid = out[f"valid_{view}" if view else "valid"]
                predicted = out[f"test_{view}" if view else "test"]
                validate_probabilities(valid, int(held.sum()))
                validate_probabilities(predicted, len(test))
                fold_oof.append(valid.astype(np.float64))
                fold_test.append(predicted.astype(np.float64))
        oof[held] = np.mean(fold_oof, axis=0)
        aggregate.append(np.mean(fold_test, axis=0))
    if len(signatures) != 1:
        raise ValueError("Mixing results from different training configurations")
    return oof, np.stack(aggregate), json.loads(signatures.pop())


def policies(title, ordinal, upper, distribution):
    rank = title + .2 * upper
    ordinal_mix = .8 * title + .2 * ordinal
    utility = distribution @ GAIN
    mixed = .65 * title + .35 * utility
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (title, rank),
        "static_combination": (ordinal_mix, rank),
        "grade_native": (utility, utility),
        "grade35_selection": (mixed, rank),
        "grade35_selection_and_order": (mixed, .65 * rank + .35 * utility),
    }


def venue_year_details(train, test, methods, seed, *, priority_builder=None):
    groups = train.groupby(["venue", "year"], sort=True).indices
    target = test.groupby(["venue", "year"], sort=True).size()
    if any(len(groups[key]) < n for key, n in target.items()):
        raise ValueError("Not enough OOF rows to match test venue/year")
    rng = np.random.default_rng(seed)
    y = train.Label.to_numpy(dtype=int)
    ids = train.id.to_numpy(dtype=str)
    result = []
    if priority_builder is None:
        priority_builder = lambda name, paper_ids, gate, rank: make_priority(paper_ids, gate, rank)
    for draw in range(500):
        rows = np.concatenate([rng.choice(groups[key], int(count), replace=False) for key, count in target.items()])
        parts = np.array_split(rng.permutation(len(rows)), 2)
        for name, (gate, rank) in methods.items():
            priority = priority_builder(name, ids[rows], gate[rows], rank[rows])
            scores = [compute_competition_score(y[rows][part], priority[part], ids[rows][part])["score"] for part in parts]
            result.append({"scope": "venue_year_matched", "draw": draw, "fold": 0, "method": name,
                           "score": np.mean(scores), "seed": seed})
    return pd.DataFrame(result)


def comparisons(details, modes=MODES):
    rows = []
    for (seed, scope), data in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        score = data.groupby([key, "method"]).score.mean().unstack()
        for method in modes:
            for ref in ("upper_tail_reference", "static_combination"):
                delta = score[method] - score[ref]
                rows.append({"seed": seed, "scope": scope, "method": method, "reference": ref,
                             "score": score[method].mean(), "baseline": score[ref].mean(), "delta": delta.mean(),
                             "wins": int(delta.gt(0).sum()), "pairs": len(delta), "win_fraction": delta.gt(0).mean(),
                             "p05_delta": delta.quantile(.05), "p95_delta": delta.quantile(.95)})
    return pd.DataFrame(rows)


def confirm_candidate(train, test, policies, held, candidate, references, seeds):
    names = dict.fromkeys(("title_baseline", *references, candidate))
    subset = {name: policies[name] for name in names}
    paired = []
    for seed in seeds:
        details = compare(train, test, subset, held, seed=seed)[1]
        details = pd.concat((details, venue_year_details(train, test, subset, seed)), ignore_index=True)
        for scope, table in details.groupby("scope"):
            key = "fold" if scope == "strict_fold" else "draw"
            values = table.groupby([key, "method"]).score.mean().unstack()
            for reference in references:
                delta = values[candidate] - values[reference]
                paired.append(dict(seed=seed, scope=scope, reference=reference, delta=delta.mean(),
                                   wins=int(delta.gt(0).sum()), pairs=len(delta)))
    return pd.DataFrame(paired)


def qualify(pairs, modes=MODES):
    eligible = []
    for name in modes:
        score = pairs.loc[pairs.method.eq(name)]
        matched = score.loc[score.scope.eq("venue_matched") & score.reference.eq("upper_tail_reference")]
        fixed_combo = score.loc[score.scope.isin(["venue_matched", "venue_year_matched"]) & score.reference.eq("static_combination")]
        broader = score.loc[score.scope.isin(["unstratified", "venue_year_matched"]) & score.reference.eq("upper_tail_reference")]
        strict = score.loc[score.scope.eq("strict_fold") & score.reference.eq("upper_tail_reference")]
        if (len(matched) == len(strict) == len(SEEDS) and len(fixed_combo) == len(broader) == 2 * len(SEEDS)
                and matched.delta.ge(.002).all() and matched.win_fraction.ge(.60).all()
                and fixed_combo.delta.gt(0).all() and broader.delta.gt(0).all() and strict.wins.ge(3).all()):
            eligible.append(name)
    results = pairs.loc[pairs.reference.eq("upper_tail_reference") & pairs.scope.eq("venue_year_matched")]
    return max(eligible, key=results.groupby("method").delta.mean().get, default=None), eligible


def write_candidate(ids, priority, winner, candidate_tag):
    result = pd.DataFrame({"id": ids, "priority": priority[winner]})
    assert result.priority.gt(0).sum() == 358
    if any(np.array_equal(result.priority.to_numpy(), priority[ref]) for ref in REFERENCES):
        raise ValueError("A candidate duplicates a reference submission")
    candidate = ROOT / "submissions/candidates" / f"aligned_{candidate_tag}_{winner}_top358_trial.csv"
    if candidate.exists():
        pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
    else:
        result.to_csv(candidate, index=False, mode="x")
    validate_submission(candidate, TEST_CSV)
    return candidate


def assess_policies(train, test, oof, deployed, held, report_dir, candidate_tag, modes=MODES, *, export_candidate=True,
                    priority_builder=None):
    ids = test.id.to_numpy(dtype=str)
    if priority_builder is None:
        priority_builder = lambda name, paper_ids, gate, rank: make_priority(paper_ids, gate, rank)
    priority = {name: priority_builder(name, ids, *scores) for name, scores in deployed.items()}
    require_reference_matches(priority, ids)
    draws = [compare(train, test, oof, held, seed=seed, priority_builder=priority_builder)[1].assign(seed=seed) for seed in SEEDS]
    draws.extend(venue_year_details(train, test, oof, seed, priority_builder=priority_builder) for seed in SEEDS)
    detail = pd.concat(draws, ignore_index=True)
    pairs = comparisons(detail, modes)
    report_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(report_dir / "paired_comparisons.csv", index=False)
    detail.to_csv(report_dir / "paired_scores.csv", index=False)
    pd.DataFrame({"id": ids, **priority}).to_csv(report_dir / "test_policy_priorities.csv", index=False)
    winner, qualified = qualify(pairs, modes)
    candidate = write_candidate(ids, priority, winner, candidate_tag) if winner and export_candidate else None
    print(pairs.loc[pairs.reference.eq("upper_tail_reference")].round(5).to_string(index=False))
    return {
        "candidate": str(candidate) if candidate else None,
        "qualified": qualified,
        "criterion": "at least +0.002 and 60% wins vs current on both venue mixes; positive vs both "
                     "strong references on venue/year; >=3 held-out fold wins vs current",
        "baseline_sha256": sha256(REFERENCES["upper_tail_reference"].read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-output", type=Path, default=OUTPUT / "graded_results")
    parser.add_argument("--report-dir", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--combine", nargs="*", type=Path, default=[])
    parser.add_argument("--candidate-tag", default="specter")
    parser.add_argument("--view", choices=("title", "abstract"))
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be unique")
    if not re.fullmatch(r"[a-z0-9_]+", args.candidate_tag):
        parser.error("Candidate tag must use lowercase letters, digits, or underscores")
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    inputs = [args.model_output, *args.combine]
    if len(set(path.resolve() for path in inputs)) != len(inputs):
        parser.error("Distribution inputs must be distinct runs")
    distributions = [read_distributions(path, train, test, folds, args.seeds, args.view) for path in inputs]
    distribution_oof = np.mean([data[0] for data in distributions], axis=0)
    distribution_test = np.mean([data[1] for data in distributions], axis=(0, 1))
    configs = [data[2] for data in distributions]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], distribution_oof)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], distribution_test)
    decision = assess_policies(train, test, oof, deployed, held, args.report_dir, args.candidate_tag)
    pd.DataFrame({"id": train.id, "fold": folds, **{f"p_label{i+1}": distribution_oof[:, i] for i in range(5)}}).to_csv(
        args.report_dir / "oof_grade_probabilities.csv", index=False)
    target_mask = train.venue.isin(test.venue.unique()).to_numpy()
    target = train.Label.gt(1).to_numpy()[target_mask]
    auc = {"reference": roc_auc_score(target, title_oof[target_mask, 1]),
           "grade_model": roc_auc_score(target, 1-distribution_oof[target_mask, 0])}

    decision.update(worthwhile_auc=auc, training_seeds=args.seeds, configs=configs, view=args.view)
    (args.report_dir / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
