"""Test whether the independently trained ranking and year adjustments add together."""

import argparse
import json
from pathlib import Path

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate_grade_distribution import GAIN, assess_policies, read_distributions
from evaluate_venue_weighted import LOCAL_GPU_OUTPUT, read_paired_outputs
from shortlist_verifier import fit_verifier
from src.data.data import load_input
from venue_year_calibration import fit_adjustments

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "ensemble_calibrated_rank"
MODES = ("ordinal_hard_pairs", "ordinal_hard_pairs_calibrated", "ordinal_calibrated")
SPLIT_MODES = ("year_selection", "year_ordering", "year_selection_and_venue", "year_selection_venue_ordering")
TARGETED_MODES = ("year_and_venue_gate_venue_rank", "year_and_venue_gate_upper_tail_rank")


def policies(title, ordinal, upper, hard_pairs, year_adjustment, venue_delta=None, *, split_adjustments=False,
             targeted_order=False):
    upper_rank = title + .2 * upper
    ordinal_gate = .8 * title + .2 * ordinal
    dual_gate = .6 * title + .2 * ordinal + .2 * hard_pairs
    dual_rank = .8 * upper_rank + .2 * hard_pairs
    year = .5 * year_adjustment
    result = {
        "title_baseline": (title, title),
        "ordinal_reference": (ordinal_gate, ordinal_gate),
        "upper_tail_reference": (title, upper_rank),
        "static_combination": (ordinal_gate, upper_rank),
        "ordinal_hard_pairs": (dual_gate, dual_rank),
        "ordinal_hard_pairs_calibrated": (dual_gate + year, dual_rank + year),
        "ordinal_calibrated": (ordinal_gate + year, upper_rank + year),
    }
    if venue_delta is not None:
        result["ordinal_hard_pairs_year_and_venue"] = (dual_gate + year + .35 * venue_delta,
                                                       dual_rank + year + .35 * venue_delta)
    if split_adjustments:
        venue = .35 * venue_delta
        result.update(year_selection=(dual_gate + year, dual_rank), year_ordering=(dual_gate, dual_rank + year),
                      year_selection_and_venue=(dual_gate + year + venue, dual_rank),
                      year_selection_venue_ordering=(dual_gate + year, dual_rank + venue))
    if targeted_order:
        venue = .35 * venue_delta
        gate = dual_gate + year + venue
        result.update(year_and_venue_gate_venue_rank=(gate, dual_rank + venue),
                      year_and_venue_gate_upper_tail_rank=(gate, upper_rank + venue))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--with-venue-delta", action="store_true")
    parser.add_argument("--split-adjustments", action="store_true")
    parser.add_argument("--targeted-order", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.hard_seeds)) != len(args.hard_seeds):
        parser.error("Training seeds must be distinct")
    if (args.split_adjustments or args.targeted_order) and not args.with_venue_delta:
        parser.error("Split adjustments require the paired venue-weighted fits")
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test[:, :, 0].mean(axis=0)
    offset_oof, offset_test, _ = fit_adjustments(train, test, folds, raw_oof, title_test[:, :, 0])
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    hard_oof, hard_test, config = read_distributions(HERE / "hard_pairs_local_output/graded_results", train, test, folds,
                                                     args.hard_seeds)
    delta_oof, delta_test = None, None
    mode, suffix = MODES, "".join(f"_{seed}" for seed in args.hard_seeds) if args.hard_seeds != [42] else ""
    if args.with_venue_delta:
        gpu_oof, gpu_test = read_paired_outputs(LOCAL_GPU_OUTPUT / "venue_results", train, test, folds,
                                                require_manifest=False)
        delta_oof = gpu_oof["venue_weighted"] - gpu_oof["unweighted"]
        delta_test = gpu_test["venue_weighted"] - gpu_test["unweighted"]
        mode = (*MODES, "ordinal_hard_pairs_year_and_venue")
        suffix += "_venue"
    if args.split_adjustments:
        mode = (*mode, *SPLIT_MODES)
        suffix += "_split"
    if args.targeted_order:
        mode = (*mode, *TARGETED_MODES)
        suffix += "_targeted"
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], hard_oof @ GAIN, offset_oof, delta_oof,
                   split_adjustments=args.split_adjustments, targeted_order=args.targeted_order)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], hard_test.mean(axis=0) @ GAIN, offset_test, delta_test,
                        split_adjustments=args.split_adjustments, targeted_order=args.targeted_order)
    report = OUTPUT.with_name(OUTPUT.name + suffix)
    decision = assess_policies(train, test, oof, deployed, held, report, "calibrated_rank" + suffix, mode,
                               export_candidate=not args.report_only)
    decision.update(hard_pairs_config=config, hard_pairs_seeds=args.hard_seeds, venue_delta=args.with_venue_delta)
    (report / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
