"""Measure how much OOF headroom comes from ordering versus choosing papers."""

from pathlib import Path

import numpy as np
import pandas as pd

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from residual_ranker import matching_venue_counts
from shortlist_verifier import fit_verifier, make_priority
from src.data.data import load_input
from src.metrics import compute_competition_score

OUTPUT = Path(__file__).resolve().parent / "top358_diagnosis"


def score_cohort(ids, labels, title, upper, score_half):
    current = make_priority(ids, title, upper)
    chosen = current > 0
    # Reorder only the items in the existing shortlist using known validation labels.
    order = make_priority(ids, chosen.astype(int), labels)
    # Choose and rank the same number of rows with knowledge of the validation labels.
    same_size_oracle = make_priority(ids, labels, labels)
    np.testing.assert_array_equal(chosen, order > 0)
    return {
        method: compute_competition_score(labels[score_half], p[score_half], ids[score_half])
        for method, p in (("current", current), ("oracle_order", order), ("oracle_select_and_order", same_size_oracle))
    }, chosen


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, oof_title, test_title = load_specter(train, test)
    title_gain, test_gain = oof_title[:, 0], test_title.mean(axis=0)[:, 0]
    ordinal, test_ordinal = load_ordinal(train, test, folds, title_gain, test_gain)
    kernel, test_kernel = train_local_kernel(train, test, folds)
    verifier, test_verifier, _ = fit_verifier(train, test, folds, oof_title, test_title, ordinal, kernel, test_kernel)
    order_score = title_gain + .20 * verifier[:, 1]
    ids_test = test.id.to_numpy(dtype=str)
    ordinal_blend = .80 * test_gain + .20 * test_ordinal
    require_reference_matches({
        "title_baseline": make_priority(ids_test, test_gain, test_gain),
        "ordinal_reference": make_priority(ids_test, ordinal_blend, ordinal_blend),
        "upper_tail_reference": make_priority(ids_test, test_gain, test_gain + .20 * test_verifier[:, 1]),
    }, ids_test)

    ids, labels, venues = train.id.to_numpy(dtype=str), train.Label.to_numpy(dtype=int), train.venue.to_numpy()
    counts = matching_venue_counts(test, len(test))
    pools = {venue: np.flatnonzero(venues == venue) for venue in counts.index}
    rng = np.random.default_rng(42)
    metrics = []
    errors = []
    for draw in range(500):
        rows = np.concatenate([rng.choice(pools[venue], int(count), replace=False) for venue, count in counts.items()])
        sample_labels, sample_venue = labels[rows], venues[rows]
        for half, grade in enumerate(np.array_split(rng.permutation(len(rows)), 2), start=1):
            measured, chosen = score_cohort(ids[rows], sample_labels, title_gain[rows], order_score[rows], grade)
            for method, result in measured.items():
                metrics.append({"draw": draw, "half": half, "method": method, **result})
        for venue in counts.index:
            local = sample_venue == venue
            worth = local & (sample_labels > 1)
            high = local & (sample_labels >= 4)
            errors.append({"draw": draw, "venue": venue,
                           "worthwhile": int(worth.sum()), "missed_worthwhile": int((worth & ~chosen).sum()),
                           "high": int(high.sum()), "missed_high": int((high & ~chosen).sum()),
                           "selected": int((local & chosen).sum()),
                           "selected_label1": int((local & chosen & (sample_labels == 1)).sum())})
    detail = pd.DataFrame(metrics)
    gap = detail.groupby("method")[["score", "relevance", "coverage"]].mean()
    gap["gap_vs_current"] = gap.score - gap.loc["current", "score"]
    by_venue = pd.DataFrame(errors).groupby("venue").mean().drop(columns="draw")
    by_venue["missed_high_rate"] = by_venue.missed_high / by_venue.high
    by_venue["selected_label1_rate"] = by_venue.selected_label1 / by_venue.selected
    OUTPUT.mkdir(exist_ok=True)
    detail.to_csv(OUTPUT / "oracle_paired_halves.csv", index=False)
    gap.to_csv(OUTPUT / "oracle_headroom.csv")
    by_venue.to_csv(OUTPUT / "missed_papers_by_venue.csv")
    print(gap.round(5).to_string())
    print(by_venue.round(3).to_string())


if __name__ == "__main__":
    main()
