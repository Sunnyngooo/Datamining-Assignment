"""Measure the selection changes needed for 0.70 on labeled OOF simulations."""

import numpy as np
import pandas as pd

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import HERE, UPPER
from shortlist_verifier import make_priority
from src.metrics import compute_competition_score

OUTPUT = HERE.parent / "results" / "target_score_diagnostic"
TARGET = .70
SWAPS = (0, 5, 10, 15, 20, 25, 30, 40, 60)


def score_swaps(ids, labels, priority, ordering, halves):
    chosen = priority > 0
    dropped = np.flatnonzero(chosen)
    admitted = np.flatnonzero(~chosen)
    dropped = dropped[np.lexsort((ids[dropped], labels[dropped]))]
    admitted = admitted[np.lexsort((ids[admitted], -labels[admitted]))]
    improvements = int(np.count_nonzero(labels[admitted] > labels[dropped[:len(admitted)]]))
    for limit in SWAPS:
        count = min(limit, improvements)
        mask = chosen.copy()
        mask[dropped[:count]] = False
        mask[admitted[:count]] = True
        for name, score in (("model_order", ordering), ("oracle_order", labels)):
            policy = make_priority(ids, mask.astype(int), score)
            values = [compute_competition_score(labels[part], policy[part], ids[part])["score"] for part in halves]
            yield dict(swaps=limit, order=name, score=np.mean(values), would_reach_target=np.mean(values) >= TARGET)


def main():
    train, test, _, oof, _, _ = prepare_grade_prior_policies()
    ids = train.id.to_numpy(dtype=str)
    labels = train.Label.to_numpy(dtype=int)
    select, ordering = oof[UPPER]
    pools = train.groupby("venue").indices
    counts = test.groupby("venue").size()
    generator = np.random.default_rng(5963)
    rows = []
    for sample in range(500):
        block = np.concatenate([generator.choice(pools[venue], count, replace=False) for venue, count in counts.items()])
        halves = np.array_split(generator.permutation(len(block)), 2)
        priority = make_priority(ids[block], select[block], ordering[block])
        rows.extend(dict(sample=sample, **result) for result in score_swaps(ids[block], labels[block], priority,
                                                                           ordering[block], halves))
    values = pd.DataFrame(rows)
    summary = values.groupby(["order", "swaps"], as_index=False).agg(
        mean_score=("score", "mean"), reach_070=("would_reach_target", "mean"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    values.to_csv(OUTPUT / "paired_scores.csv", index=False)
    summary.to_csv(OUTPUT / "target_sensitivity.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
