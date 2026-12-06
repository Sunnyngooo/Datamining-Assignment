"""Check uncertainty-aware shrinkage of the year effect used for selection."""

import json
from pathlib import Path

from build_submission import TEST_CSV, TRAIN_CSV, load_specter
from confirm_calibrated_candidate import METHOD, make_policies
from evaluate_grade_distribution import assess_policies
from src.data.data import load_input
from venue_year_calibration import fit_adjustments

OUTPUT = Path(__file__).resolve().parent / "venue_year_reliability"
MODES = ("reliable_year_selection", "reliable_year_selection_and_ordering")


def revised(policies, year, reliable_year):
    gate, rank = policies[METHOD]
    corrected = gate + .5 * (reliable_year - year)
    return dict(policies, reliable_year_selection=(corrected, rank),
                reliable_year_selection_and_ordering=(corrected, rank + .5 * reliable_year))


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    oof, deployed, held, config = make_policies(train, test)
    folds, title_oof, title_test = load_specter(train, test)
    original_oof, original_test, _ = fit_adjustments(train, test, folds, title_oof[:, 0], title_test[:, :, 0])
    robust_oof, robust_test, stats = fit_adjustments(train, test, folds, title_oof[:, 0], title_test[:, :, 0], reliability=True)
    decision = assess_policies(train, test, revised(oof, original_oof, robust_oof),
                               revised(deployed, original_test, robust_test), held,
                               OUTPUT, "reliable_year_shrinkage", MODES)
    decision["hard_pairs_config"] = config
    stats.to_csv(OUTPUT / "fold_adjustments.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
