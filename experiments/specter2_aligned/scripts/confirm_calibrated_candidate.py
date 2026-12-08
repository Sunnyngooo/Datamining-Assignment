"""Check one fixed two-seed policy on fresh paired OOF partitions."""

import json
from pathlib import Path

import pandas as pd

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import require_reference_matches
from ensemble_calibrated_rank import HERE, policies
from evaluate_grade_distribution import GAIN, comparisons, read_distributions, venue_year_details, write_candidate
from evaluate_venue_weighted import LOCAL_GPU_OUTPUT, read_paired_outputs
from shortlist_verifier import compare, fit_verifier, make_priority
from src.data.data import load_input
from venue_year_calibration import fit_adjustments

OUTPUT = Path(__file__).resolve().parent / "calibrated_candidate_confirmation"
METHOD = "year_selection_venue_ordering"
SAMPLING_SEEDS = (2027, 4021, 9049, 12983)
TRAINING_SEEDS = (42, 123)
REFERENCES = ("title_baseline", "ordinal_reference", "upper_tail_reference", "static_combination")


def make_policies(train, test):
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test[:, :, 0].mean(axis=0)
    offset_oof, offset_test, _ = fit_adjustments(train, test, folds, raw_oof, title_test[:, :, 0])
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    hard_oof, hard_test, config = read_distributions(HERE / "hard_pairs_local_output/graded_results", train, test, folds,
                                                     TRAINING_SEEDS)
    weighted_oof, weighted_test = read_paired_outputs(LOCAL_GPU_OUTPUT / "venue_results", train, test, folds,
                                                      require_manifest=False)
    difference_oof = weighted_oof["venue_weighted"] - weighted_oof["unweighted"]
    difference_test = weighted_test["venue_weighted"] - weighted_test["unweighted"]
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], hard_oof @ GAIN, offset_oof, difference_oof, split_adjustments=True)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], hard_test.mean(axis=0) @ GAIN, offset_test,
                        difference_test, split_adjustments=True)
    keys = (*REFERENCES, METHOD)
    return {name: oof[name] for name in keys}, {name: deployed[name] for name in keys}, held, config


def evidence(details):
    pairs = comparisons(details, (METHOD,))
    primary = pairs.query("scope == 'venue_matched' and reference == 'upper_tail_reference'")
    broader = pairs.query("scope in ('unstratified', 'venue_year_matched') and reference == 'upper_tail_reference'")
    fixed = pairs.query("scope in ('venue_matched', 'venue_year_matched') and reference == 'static_combination'")
    strict = details.loc[details.scope.eq("strict_fold")].groupby(["fold", "method"]).score.mean().unstack()
    fold_delta = strict[METHOD] - strict.upper_tail_reference
    passed = (primary.delta.mean() >= .002 and primary.delta.ge(.0015).all() and primary.win_fraction.ge(.70).all()
              and broader.delta.gt(0).all() and fixed.delta.gt(0).all() and fold_delta.mean() > 0
              and fold_delta.gt(0).sum() >= 3)
    return pairs, fold_delta, bool(passed)


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    oof, deployed, held, config = make_policies(train, test)
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *scores) for name, scores in deployed.items()}
    require_reference_matches(priorities, ids)
    draws = []
    for seed in SAMPLING_SEEDS:
        draws.append(compare(train, test, oof, held, seed=seed)[1].assign(seed=seed))
        draws.append(venue_year_details(train, test, oof, seed))
    details = pd.concat(draws, ignore_index=True)
    pairs, fold_delta, passed = evidence(details)
    OUTPUT.mkdir(exist_ok=True)
    details.to_csv(OUTPUT / "paired_scores.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    fold_delta.rename("delta").to_csv(OUTPUT / "fold_deltas.csv")
    candidate = write_candidate(ids, priorities, METHOD, "specter_ordinal_hard_pairs_2seed") if passed else None
    decision = {
        "candidate": str(candidate) if candidate else None, "confirmed": passed, "method": METHOD,
        "sampling_seeds": SAMPLING_SEEDS, "training_seeds": TRAINING_SEEDS, "hard_pairs_config": config,
        "criterion": "mean venue delta >= .002; each venue delta >= .0015 and 70% wins; positive in both broader "
                     "views and against static combination; positive aggregate held-fold delta on >= 3 of 5 folds",
    }
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(pairs.loc[pairs.reference.eq("upper_tail_reference")].round(5).to_string(index=False))
    print(fold_delta.round(5).to_string())
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
