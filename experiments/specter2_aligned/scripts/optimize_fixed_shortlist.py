"""Optimize a fixed-size shortlist with position discounts and predicted coverage."""

import json
from pathlib import Path

import numpy as np

from build_submission import load_specter
from compact_abstract_delta import prepare_policies
from evaluate_grade_distribution import assess_policies, read_distributions
from shortlist_verifier import FRACTION, make_priority

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "fixed_shortlist_optimizer"
MODES = ("dynamic_title", "dynamic_abstract")


def best_subsequence(gain, worthwhile, count, discount, coverage_weight):
    """Maximize discounted gain plus coverage at each position in a fixed reading order."""
    state = np.full(count + 1, -np.inf)
    state[0] = 0
    decision = np.zeros((len(gain), count), dtype=bool)
    for row, (value, probability) in enumerate(zip(gain, worthwhile, strict=True)):
        take = state[:-1] + discount * value + coverage_weight * probability
        decision[row] = take > state[1:]
        np.maximum(state[1:], take, out=state[1:])

    chosen = []
    left = count
    for row in range(len(gain) - 1, -1, -1):
        if decision[row, left - 1]:
            chosen.append(row)
            left -= 1
            if left == 0:
                break
    if left:
        raise RuntimeError("Could not reconstruct the fixed-size shortlist")
    return np.asarray(chosen[::-1], dtype=int)


def optimized_priority(name, ids, gate, rank):
    if name not in MODES:
        return make_priority(ids, gate, rank)
    selection, worthwhile = gate.T
    count = round(FRACTION * len(ids))
    if not count:
        return np.zeros(len(ids), dtype=int)
    order = np.lexsort((ids, -rank))
    estimate = np.clip(.65 * rank + .35 * selection, 0, 1)
    anchor = np.lexsort((ids, -selection))[:count]
    anchor = anchor[np.lexsort((ids[anchor], -rank[anchor]))]
    # Approximate expected discount after the full list is split in half for scoring.
    discount = 1 / np.log2(2 + .5 * np.arange(count))
    total_worthwhile = max(worthwhile.sum(), 1e-8)
    relevance = float(discount @ estimate[anchor] / discount.sum())
    coverage = float(worthwhile[anchor].sum() / total_worthwhile)
    # Ratio of the partial derivatives of the harmonic mean at the anchor list.
    coverage_weight = (relevance / max(coverage, 1e-8)) ** 2 * discount.sum() / total_worthwhile
    selected = order[best_subsequence(estimate[order], worthwhile[order], count, discount, coverage_weight)]
    priority = np.zeros(len(ids), dtype=int)
    priority[selected] = np.arange(count, 0, -1)
    return priority


def add_policies(policies, probability):
    for name, reference in zip(MODES, ("upper_tail_reference", "abstract_utility_reliable_year"), strict=True):
        gate, rank = policies[reference]
        policies[name] = (np.column_stack((gate, probability)), rank)
    return policies


def main():
    train, test, oof, deployed, held, _ = prepare_policies()
    folds, title_oof, title_test = load_specter(train, test)
    hard_oof, hard_test, _ = read_distributions(HERE / "hard_pairs_local_output/graded_results", train, test, folds, [42, 123])
    prob_oof = .7 * title_oof[:, 1] + .3 * (1 - hard_oof[:, 0])
    prob_test = .7 * title_test[:, :, 1].mean(axis=0) + .3 * (1 - hard_test[:, :, 0].mean(axis=0))
    keys = ("title_baseline", "ordinal_reference", "upper_tail_reference", "static_combination", "abstract_utility_reliable_year")
    oof = add_policies({key: oof[key] for key in keys}, prob_oof)
    deployed = add_policies({key: deployed[key] for key in keys}, prob_test)
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "specter_fixed_budget", MODES,
                               priority_builder=optimized_priority)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
