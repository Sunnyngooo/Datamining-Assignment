"""Check abstract performance by coverage and evaluate one gated rank blend."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate import DOWNLOADS, OUTPUT, ROOT, TOP_K, align, evaluate, read_csv


def main():
    input_bundle = ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.zip"
    with ZipFile(input_bundle) as bundle, ZipFile(DOWNLOADS / "aligned_specter_oof_results.zip") as results:
        matches = read_csv(bundle, "project/data/abstract_matches.csv")
        title = read_csv(results, "oof_title_multiseed.csv")
        abstract = align(read_csv(results, "oof_abstract_multiseed.csv"), title.id)
        test = read_csv(results, "test_raw_title_multiseed.csv")

    pd.testing.assert_frame_equal(title[["id", "fold", "Label"]], abstract[["id", "fold", "Label"]])
    if matches.id.duplicated().any() or set(matches.id) != set(title.id) | set(test.id):
        raise ValueError("Abstract metadata IDs differ from result IDs")
    matches = matches.set_index("id")
    eligible = matches.status.str.casefold().eq("matched") & matches.abstract.fillna("").str.strip().str.len().ge(100)
    strong_match = eligible & matches.title_similarity.ge(.95)
    has_abstract = eligible.loc[title.id].to_numpy()
    high_confidence = strong_match.loc[title.id].to_numpy()
    test_high_confidence = strong_match.loc[test.id].to_numpy()
    in_test_venues = title.venue.isin(test.venue.unique()).to_numpy()
    fraction = TOP_K / len(test)
    labels = title.Label.to_numpy()
    ids = title.id.to_numpy()
    title_raw = title.raw_gain.to_numpy()
    abstract_raw = abstract.raw_gain.to_numpy()
    rank_title = title.groupby("fold").raw_gain.rank(pct=True).to_numpy()
    rank_abstract = abstract.groupby("fold").raw_gain.rank(pct=True).to_numpy()
    gated = rank_title + .20 * (rank_abstract - rank_title) * high_confidence

    diagnostics = []
    for name, subset in {
        "all_test_venues": in_test_venues,
        "abstract_similarity_ge_095": in_test_venues & high_confidence,
        "no_usable_abstract": in_test_venues & ~has_abstract,
    }.items():
        rows = np.flatnonzero(subset)
        title_score = evaluate(labels, title_raw, ids, rows, fraction)
        abstract_score = evaluate(labels, abstract_raw, ids, rows, fraction)
        diagnostics.append({
            "subset": name, "rows": len(rows), "title": title_score,
            "title_abstract": abstract_score, "delta": abstract_score - title_score,
            "title_worthwhile_auc": roc_auc_score(labels[rows] > 1, title.worthwhile_probability.iloc[rows]),
            "abstract_worthwhile_auc": roc_auc_score(labels[rows] > 1, abstract.worthwhile_probability.iloc[rows]),
        })
    diagnostics = pd.DataFrame(diagnostics).set_index("subset")

    coverage = pd.concat([
        title.assign(split="oof", eligible=has_abstract, strong_match=high_confidence),
        test.assign(split="test", eligible=eligible.loc[test.id].to_numpy(), strong_match=test_high_confidence),
    ]).loc[lambda frame: frame.venue.isin(test.venue.unique())]
    venue_coverage = coverage.groupby(["split", "venue"])[["eligible", "strong_match"]].agg(["size", "sum", "mean"])

    methods = {"title_raw": title_raw, "title_rank": rank_title, "gated_20pct_abstract": gated}
    test_venue_rows = np.flatnonzero(in_test_venues)
    rng = np.random.default_rng(42)
    paired = pd.DataFrame([
        {name: evaluate(labels, scores, ids, rows, fraction) for name, scores in methods.items()}
        for rows in (rng.choice(test_venue_rows, size=298, replace=False) for _ in range(500))
    ])
    folds = title.fold.to_numpy()
    by_fold = pd.DataFrame([
        {name: evaluate(labels, scores, ids, rows, fraction) for name, scores in methods.items()}
        for rows in (np.flatnonzero(in_test_venues & (folds == fold)) for fold in range(1, 6))
    ], index=pd.Index(range(1, 6), name="fold"))
    comparisons = []
    for baseline in ("title_raw", "title_rank"):
        delta = paired.gated_20pct_abstract - paired[baseline]
        comparisons.append({
            "baseline": baseline, "mean_baseline": paired[baseline].mean(),
            "mean_gated_blend": paired.gated_20pct_abstract.mean(), "mean_delta": delta.mean(),
            "sample_win_fraction": delta.gt(0).mean(), "fold_wins": (by_fold.gated_20pct_abstract > by_fold[baseline]).sum(),
        })
    comparisons = pd.DataFrame(comparisons).set_index("baseline")
    diagnostics.to_csv(OUTPUT / "abstract_subset_scores.csv")
    venue_coverage.to_csv(OUTPUT / "abstract_venue_coverage.csv")
    comparisons.to_csv(OUTPUT / "abstract_gated_comparison.csv")
    by_fold.to_csv(OUTPUT / "abstract_gated_folds.csv")
    print(diagnostics.round(5).to_string())
    print(f"Test reliable abstracts: {test_high_confidence.sum()}/{len(test)}")
    print(venue_coverage.round(3).to_string())
    print(comparisons.round(5).to_string())


if __name__ == "__main__":
    main()
