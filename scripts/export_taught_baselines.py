"""Export two taught-method baselines as Kaggle submissions (for the report, not for the final pick).

- Apriori recommender: association rules mined on all train papers of the test venues;
  each test paper scores the weighted mean confidence of the rules it matches.
- KMeans recommender: worthwhile rate of the paper's topic cluster within its venue
  (smoothed toward the venue rate), estimated from train labels.

Both are also scored out-of-fold with the same protocol as the main model.

Usage:
    python scripts/export_taught_baselines.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import insight_rules_clusters as M  # noqa: E402

SMOOTH = 10  # pseudo-count that pulls a small cluster's rate toward the venue rate


def cluster_rate(fit: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    venue_rate = fit.groupby("venue")["worth"].mean()
    stats = fit.groupby(["cluster", "venue"])["worth"].agg(["sum", "count"])
    out = []
    for c, v in zip(rows["cluster"], rows["venue"]):
        s, n = stats.loc[(c, v)] if (c, v) in stats.index else (0.0, 0.0)
        out.append((s + SMOOTH * venue_rate[v]) / (n + SMOOTH))
    return np.array(out)


def write_submission(test: pd.DataFrame, score: np.ndarray, path: Path) -> None:
    score = score + np.random.default_rng(M.SEED).uniform(0, 1e-9, len(score))  # stable tie-break
    sub = pd.DataFrame({"id": test["id"].astype(int), "priority": M.top_k(score, M.N_SELECT).round(9)})
    assert len(sub) == 596 and sub["id"].is_unique and (sub["priority"] > 0).sum() == M.N_SELECT
    sub.to_csv(path, index=False, lineterminator="\n")
    print("Wrote", path)


def main() -> None:
    root = M.PROJECT_ROOT
    out = root / "results" / "insights"
    out.mkdir(parents=True, exist_ok=True)

    train, _ = M.load_input(root / "data" / "train.csv", train_flag=True)
    test, _ = M.load_input(root / "data" / "Test.csv", known_venues=set(train["venue"]) - {""}, train_flag=False)
    train["id"], test["id"] = train["id"].astype(str), test["id"].astype(str)
    train["fold"] = train["id"].map(pd.read_csv(root / "data" / "folds" / "bge_oof_folds.csv", dtype={"id": str})
                                    .set_index("id")["fold"]).astype(int)
    assign = pd.read_csv(out / "cluster_assignments.csv", dtype={"id": str})
    cmap = dict(zip(assign["split"] + ":" + assign["id"], assign["cluster"]))
    train["cluster"] = ("train:" + train["id"]).map(cmap)
    test["cluster"] = ("test:" + test["id"]).map(cmap)
    train["worth"] = train["Label"] > 1
    tv = train[train["venue"].isin(M.TEST_VENUES)].reset_index(drop=True)
    labels, venue = tv["Label"].to_numpy(), tv["venue"].to_numpy()
    counts = test["venue"].value_counts().reindex(M.TEST_VENUES).fillna(0).astype(int).to_dict()

    # ---- OOF for the KMeans recommender
    oof_cluster = np.zeros(len(tv))
    for f in range(1, 6):
        fit, val = tv["fold"].ne(f), tv["fold"].eq(f)
        oof_cluster[val.to_numpy()] = cluster_rate(tv[fit], tv[val])
    rule_scores = pd.read_csv(out / "rule_recommender_scores.csv", index_col=0)
    jitter = np.random.default_rng(M.SEED).uniform(0, 1e-9, len(tv))
    km = {s: M.venue_matched(oof_cluster + jitter, labels, venue, counts, s) for s in (42, 137)}
    print("Venue-matched OOF (sampling seed 42 / 137):")
    print(rule_scores.round(4).to_string())
    print(f"KMeans (worthwhile rate of the cluster × venue) {km[42]:.4f} {km[137]:.4f}")

    # ---- Submission files: fit on all train papers of the test venues
    oh_train, vocab = M.build_transactions(tv)
    rules = M.mine_rules(oh_train)
    oh_test, _ = M.build_transactions(test, vocab=vocab)
    venue_base = tv.groupby("venue")["worth"].mean()
    apriori_test = M.rule_score(oh_test, rules, test["venue"].map(venue_base))
    write_submission(test, apriori_test, out / "submission_apriori_rules_top358.csv")
    write_submission(test, cluster_rate(tv, test), out / "submission_kmeans_cluster_top358.csv")


if __name__ == "__main__":
    main()
