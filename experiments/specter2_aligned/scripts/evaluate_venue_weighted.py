"""Evaluate a matched venue-weighted/unweighted SPECTER2 run against the saved submissions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from evaluate_grade_distribution import assess_policies
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "venue_weighted_kaggle_output"
LOCAL_OUTPUT = OUTPUT.with_name("venue_weighted_local_control")
LOCAL_GPU_OUTPUT = OUTPUT.with_name("venue_weighted_local_gpu")
SEEDS = (42, 137)
MODES = ("unweighted", "venue_weighted")


def read_paired_outputs(folder, train, test, folds, *, require_manifest=True):
    oof, test_predictions = {}, {}
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8")) if require_manifest else None
    for mode in MODES:
        values = np.full((len(train), 2), np.nan)
        test_parts = []
        for fold in range(1, 6):
            held = np.flatnonzero(folds == fold)
            name = f"venue_{mode}_fold{fold}.npz"
            if manifest is not None and name not in manifest["files"]:
                raise ValueError(f"Manifest is missing {name}")
            with np.load(folder / name, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["valid_ids"], train.id.iloc[held])
                np.testing.assert_array_equal(data["test_ids"], test.id)
                if data["valid"].shape != (len(held), 2) or data["test"].shape != (len(test), 2):
                    raise ValueError(f"Unexpected prediction shapes in {name}")
                values[held] = data["valid"]
                test_parts.append(data["test"])
        if not np.isfinite(values).all() or not np.isfinite(test_parts).all():
            raise ValueError(f"Missing or nonfinite predictions for {mode}")
        oof[mode] = values[:, 0]
        test_predictions[mode] = np.mean(test_parts, axis=0)[:, 0]
    return oof, test_predictions


def strategies(title, ordinal, upper, variants):
    ordinal_mix = .8 * title + .2 * ordinal
    rank = title + .20 * upper
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (title, rank),
        "static_combination": (ordinal_mix, rank),
        "unweighted_native": (variants["unweighted"], variants["unweighted"]),
        "venue_weighted_native": (variants["venue_weighted"], variants["venue_weighted"]),
        "title80_unweighted20": (.8 * title + .2 * variants["unweighted"], rank),
        "title80_venue_weighted20": (.8 * title + .2 * variants["venue_weighted"], rank),
    }


def local_gpu_strategies(title, ordinal, upper, variants):
    policies = strategies(title, ordinal, upper, variants)
    rank = policies["upper_tail_reference"][1]
    weighted = variants["venue_weighted"]
    delta = weighted - variants["unweighted"]
    policies["title65_weighted35"] = (.65 * title + .35 * weighted, .65 * rank + .35 * weighted)
    policies["reweighting_delta35"] = (title + .35 * delta, rank + .35 * delta)
    return policies


def paired_table(details):
    rows = []
    for (seed, scope), frame in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        means = frame.groupby([key, "method"]).score.mean().unstack()
        for who, refs in (
            ("venue_weighted_native", ("unweighted_native", "upper_tail_reference")),
            ("title80_venue_weighted20", ("title80_unweighted20", "upper_tail_reference", "static_combination")),
        ):
            for ref in refs:
                delta = means[who] - means[ref]
                rows.append({"seed": seed, "scope": scope, "method": who, "reference": ref,
                             "score": means[who].mean(), "reference_score": means[ref].mean(),
                             "delta": delta.mean(), "wins": int(delta.gt(0).sum()), "pairs": len(delta),
                             "win_fraction": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def trial_supported(pairs):
    evidence = pairs.loc[pairs.method.eq("title80_venue_weighted20")]
    matched = evidence.loc[evidence.scope.eq("venue_matched")]
    ordinary = evidence.loc[evidence.scope.eq("unstratified")]
    folds = evidence.loc[evidence.scope.eq("strict_fold") & evidence.reference.eq("upper_tail_reference")]
    return bool(matched.delta.gt(0).all() and matched.win_fraction.ge(.50).all()
                and ordinary.delta.gt(0).all() and folds.wins.ge(3).all())


def local_importance(fit_venues, test_venues):
    fit_share = fit_venues.value_counts(normalize=True)
    ratio = test_venues.value_counts(normalize=True).reindex(fit_share.index, fill_value=0) / fit_share
    weights = fit_venues.map(np.sqrt(ratio).clip(.25, 2.0)).to_numpy(dtype=np.float32)
    return weights / weights.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-output", type=Path, default=OUTPUT / "venue_results")
    parser.add_argument("--local-kernel-control", action="store_true")
    parser.add_argument("--local-gpu", action="store_true")
    args = parser.parse_args()
    if args.local_gpu and args.local_kernel_control:
        parser.error("Select either GPU fits or the local kernel control")
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    output = LOCAL_OUTPUT if args.local_kernel_control else OUTPUT
    if args.local_kernel_control:
        weighted_oof, weighted_test = train_local_kernel(train, test, folds, fit_weights=local_importance)
        oof = {"unweighted": kernel_oof[:, 0], "venue_weighted": weighted_oof[:, 0]}
        test_scores = {"unweighted": kernel_test.mean(axis=0)[:, 0], "venue_weighted": weighted_test.mean(axis=0)[:, 0]}
    elif args.local_gpu:
        oof, test_scores = read_paired_outputs(LOCAL_GPU_OUTPUT / "venue_results", train, test, folds, require_manifest=False)
    else:
        oof, test_scores = read_paired_outputs(args.model_output, train, test, folds)
    verifier_oof, verifier_test, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernel_oof, kernel_test)
    if args.local_gpu:
        oof_policy = local_gpu_strategies(raw_oof, ordinal_oof, verifier_oof[:, 1], oof)
        test_policy = local_gpu_strategies(raw_test, ordinal_test, verifier_test[:, 1], test_scores)
        modes = ("unweighted_native", "venue_weighted_native", "title80_unweighted20", "title80_venue_weighted20",
                 "title65_weighted35", "reweighting_delta35")
        decision = assess_policies(train, test, oof_policy, test_policy, held, LOCAL_GPU_OUTPUT, "specter_venue", modes)
        (LOCAL_GPU_OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
        print(json.dumps(decision, indent=2))
        return
    oof_policy = strategies(raw_oof, ordinal_oof, verifier_oof[:, 1], oof)
    test_policy = strategies(raw_test, ordinal_test, verifier_test[:, 1], test_scores)
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *scores) for name, scores in test_policy.items()}
    require_reference_matches(priorities, ids)

    checked = [compare(train, test, oof_policy, held, seed=seed) for seed in SEEDS]
    summary = pd.concat([r[0].assign(seed=seed) for seed, r in zip(SEEDS, checked)], ignore_index=True)
    details = pd.concat([r[1].assign(seed=seed) for seed, r in zip(SEEDS, checked)], ignore_index=True)
    pairs = paired_table(details)
    output.mkdir(exist_ok=True)
    summary.to_csv(output / "summary.csv", index=False)
    details.to_csv(output / "paired_halves.csv", index=False)
    pairs.to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(output / "test_policy_priorities.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, **oof}).to_csv(output / "paired_model_oof.csv", index=False)

    winner = priorities["title80_venue_weighted20"]
    candidate = None
    if trial_supported(pairs) and all(not np.array_equal(winner, priorities[ref]) for ref in REFERENCES):
        assert np.count_nonzero(winner) == 358
        suffix = "venue_kernel20" if args.local_kernel_control else "venue_weighted20"
        candidate = ROOT / "submissions/candidates" / f"aligned_specter80_{suffix}_top358_trial.csv"
        proposed = pd.DataFrame({"id": ids, "priority": winner})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposed)
        else:
            proposed.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decisions = {"candidate": str(candidate) if candidate else None,
                 "mode": "local kernel control" if args.local_kernel_control else "paired SPECTER2 encoder fits",
                 "test_swaps_vs_upper_tail": int(np.count_nonzero((winner > 0) & (priorities["upper_tail_reference"] == 0))),
                 "trial_criterion": "positive paired means vs unweighted blend and both ranking references at both "
                                    "draw seeds/mixes, >=50% venue-matched wins, and >=3/5 strict folds vs upper tail",
                 "reference_sha256": {k: sha256(p.read_bytes()).hexdigest() for k, p in REFERENCES.items()}}
    (output / "decision.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    print(summary.loc[summary.method.isin(["upper_tail_reference", "unweighted_native", "venue_weighted_native",
                                          "title80_unweighted20", "title80_venue_weighted20"]),
                      ["seed", "scope", "method", "mean"]].round(5).to_string(index=False))
    print(pairs.loc[pairs.reference.eq("upper_tail_reference"),
                    ["seed", "scope", "method", "delta", "wins", "pairs"]].round(5).to_string(index=False))
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
