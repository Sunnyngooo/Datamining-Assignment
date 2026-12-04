"""Evaluate the listwise encoder against both previously submitted SPECTER2 references."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_submission import load_specter
from compact_abstract_delta import prepare_policies
from ensemble_best_components import require_reference_matches
from evaluate import ROOT
from evaluate_grade_distribution import GAIN, assess_policies, confirm_candidate, read_distributions, write_candidate
from shortlist_verifier import make_priority

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "listwise_local_output"
ABSTRACT = "abstract_utility_reliable_year"
ABSTRACT_PATH = ROOT / "submissions/candidates/aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv"
CONFIRM_SEEDS = (104729, 130363)
MODES = ("listwise_native", "title65_listwise35", "abstract80_listwise20", "abstract80_listwise20_select")


def augment(policies, distribution):
    expected = distribution @ GAIN
    base_gate, base_order = policies["upper_tail_reference"]
    gate, order = policies[ABSTRACT]
    select = .8 * gate + .2 * expected
    return dict(policies,
                listwise_native=(expected, expected),
                title65_listwise35=(.65 * base_gate + .35 * expected, .65 * base_order + .35 * expected),
                abstract80_listwise20=(select, .8 * order + .2 * expected),
                abstract80_listwise20_select=(select, order))


def main():
    train, test, oof, test_policies, held, _ = prepare_policies()
    folds, _, _ = load_specter(train, test)
    valid, predicted, signature = read_distributions(OUTPUT / "graded_results", train, test, folds, [42])
    oof = augment(oof, valid)
    test_policies = augment(test_policies, predicted.mean(axis=0))
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *scores) for name, scores in test_policies.items()}
    require_reference_matches(priorities, ids)
    abstract = pd.read_csv(ABSTRACT_PATH, dtype={"id": str})
    np.testing.assert_array_equal(abstract.id, ids)
    np.testing.assert_array_equal(abstract.priority, priorities[ABSTRACT])
    decision = assess_policies(train, test, oof, test_policies, held, OUTPUT, "specter_listwise", MODES,
                               export_candidate=False)
    report = pd.read_csv(OUTPUT / "paired_comparisons.csv")
    ranked = report.query("scope == 'venue_year_matched' and reference == 'upper_tail_reference'").groupby("method").delta.mean()
    candidate = max(decision["qualified"], key=ranked.get, default=None)
    if candidate:
        evidence = confirm_candidate(train, test, oof, held, candidate, ("upper_tail_reference", ABSTRACT), CONFIRM_SEEDS)
        evidence.to_csv(OUTPUT / "confirmation.csv", index=False)
        against_base = evidence.query("reference == 'upper_tail_reference' and scope != 'strict_fold'")
        against_abstract = evidence.query("reference == @ABSTRACT and scope == 'venue_matched'")
        if against_base.delta.gt(0).all() and against_abstract.delta.gt(0).all():
            path = write_candidate(ids, priorities, candidate, "specter_listwise")
            decision["candidate"] = str(path)
    decision.update(config=signature, confirmation_seeds=CONFIRM_SEEDS, confirmation_policy=candidate)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
