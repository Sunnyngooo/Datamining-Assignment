"""Separate venue-year worthwhile-paper effects from venue-year grade effects."""

import json
from pathlib import Path

from build_submission import TEST_CSV, TRAIN_CSV, load_specter
from confirm_calibrated_candidate import METHOD, make_policies
from evaluate_grade_distribution import assess_policies
from src.data.data import load_input
from venue_year_calibration import fit_adjustments

OUTPUT = Path(__file__).resolve().parent / "venue_year_coverage"
MODES = ("worthwhile_year_gate", "gain_and_worthwhile_year_gate")


def augment(policies, gain_adjustment, coverage_adjustment):
    gate, rank = policies[METHOD]
    adjusted = gate + .25 * coverage_adjustment
    return dict(policies, worthwhile_year_gate=(adjusted - .5 * gain_adjustment, rank),
                gain_and_worthwhile_year_gate=(adjusted, rank))


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    oof, deployed, held, config = make_policies(train, test)
    folds, title_oof, title_test = load_specter(train, test)
    gain_oof, gain_test, _ = fit_adjustments(train, test, folds, title_oof[:, 0], title_test[:, :, 0])
    coverage_oof, coverage_test, stats = fit_adjustments(train, test, folds, title_oof[:, 1], title_test[:, :, 1],
                                                        target=train.Label.gt(1).to_numpy(dtype=float))
    decision = assess_policies(train, test, augment(oof, gain_oof, coverage_oof),
                               augment(deployed, gain_test, coverage_test), held, OUTPUT, "specter_year_coverage", MODES)
    decision["hard_pairs_config"] = config
    stats.to_csv(OUTPUT / "fold_coverage_adjustments.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
