"""Insight analyses for the report: association rules on title phrases and topic clustering.

1. Apriori (frequent itemsets + association rules) on title terms/bigrams + venue,
   with the target items WORTH (Label > 1) and SKIP (Label = 1). Rules are mined on
   4 folds and their confidence is re-measured on the held-out fold (stability check).
   A pure rule-based recommender is scored with the competition metric as a taught-method baseline.
2. KMeans on TF-IDF + SVD (LSA) title embeddings: worthwhile rate per topic cluster and
   where the SPECTER2 model (OOF) selects wrongly (error analysis).

Usage:
    python scripts/insight_rules_clusters.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.data import load_input  # noqa: E402

TEST_VENUES = ["cav", "lics", "kr", "lpnmr"]
N_SELECT, N_TEST_ROWS = 358, 596
SEED = 42
MIN_ITEM_DF = 15          # a word or phrase must appear in >= 15 titles before it becomes an item
MIN_RULE_COUNT = 15       # a rule must be based on >= 15 papers
N_CLUSTERS = 16
SVD_DIMS = 30
FRONTMATTER = {"proceeding", "conference", "international", "symposium", "workshop", "annual",
               "volume", "july", "june", "august", "cav", "lics", "ieee", "acm", "lncs", "edition",
               "computer"}  # "Computer Aided Verification - 3xth International Conference" (proceedings title)
EXTRA_STOP = {"using", "based", "via", "towards", "toward", "new", "approach", "approaches",
              "study", "case", "paper", "results", "revisited", "short", "extended", "abstract"}
STOP = set(ENGLISH_STOP_WORDS) | EXTRA_STOP


# ---------------------------------------------------------------- metric
def official_score(priority: np.ndarray, label: np.ndarray) -> tuple[float, float, float]:
    sel = np.flatnonzero(priority > 0)
    total = int((label > 1).sum())
    if len(sel) == 0 or total == 0:
        return 0.0, 0.0, 0.0
    order = sel[np.argsort(-priority[sel], kind="stable")]
    w = 1 / np.log2(np.arange(2, len(order) + 2))
    q = float((w * (label[order] - 1) / 4).sum() / w.sum())
    r = float((label[order] > 1).sum() / total)
    return (2 * q * r / (q + r) if q + r else 0.0), q, r


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    p = np.zeros(len(score))
    top = np.argsort(-score, kind="stable")[:k]
    p[top] = score[top] - score.min() + 1.0
    return p


def venue_matched(score, labels, venue, test_counts, seed, n_samples=500):
    """596 OOF papers drawn with the test venue mix -> top 358 -> score two 298-paper halves."""
    rng = np.random.default_rng(seed)
    pools = {v: np.flatnonzero(venue == v) for v in TEST_VENUES}
    vals = []
    for _ in range(n_samples):
        idx = np.concatenate([rng.choice(pools[v], n, replace=True) for v, n in test_counts.items()])
        half = rng.permutation(len(idx))
        p, lab = top_k(score[idx], N_SELECT), labels[idx]
        h1, h2 = half[: len(idx) // 2], half[len(idx) // 2:]
        vals.append((official_score(p[h1], lab[h1])[0] + official_score(p[h2], lab[h2])[0]) / 2)
    return float(np.mean(vals))


# ---------------------------------------------------------------- text → items
def tokens(title: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9\-]+", str(title).lower())
    out = []
    for w in words:
        w = w.strip("-")
        if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
            w = w[:-1]                         # simple plural fold: networks → network
        if len(w) >= 3 and w not in STOP:
            out.append(w)
    return out


def title_items(title: str) -> set[str]:
    toks = tokens(title)
    return set(toks) | {f"{a} {b}" for a, b in zip(toks, toks[1:])}


def build_transactions(df: pd.DataFrame, vocab: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    items = df["title"].map(title_items)
    if vocab is None:
        counts = pd.Series([i for s in items for i in s]).value_counts()
        vocab = sorted(counts[counts >= MIN_ITEM_DF].index)
    vset = set(vocab)
    rows = [sorted(s & vset) for s in items]
    onehot = pd.DataFrame(False, index=df.index, columns=vocab + [f"venue={v}" for v in TEST_VENUES] + ["WORTH", "SKIP"])
    for i, r in zip(df.index, rows):
        onehot.loc[i, r] = True
    for v in TEST_VENUES:
        onehot[f"venue={v}"] = df["venue"].eq(v).to_numpy()
    if "Label" in df:
        onehot["WORTH"] = df["Label"].gt(1).to_numpy()
        onehot["SKIP"] = df["Label"].eq(1).to_numpy()
    return onehot, vocab


def mine_rules(onehot: pd.DataFrame) -> pd.DataFrame:
    min_support = MIN_RULE_COUNT / len(onehot)
    freq = apriori(onehot, min_support=min_support, use_colnames=True, max_len=3)
    rules = association_rules(freq, metric="confidence", min_threshold=0.0)
    rules = rules[rules["consequents"].isin([frozenset({"WORTH"}), frozenset({"SKIP"})])]
    rules = rules[~rules["antecedents"].map(lambda a: bool(a & {"WORTH", "SKIP"}))]
    # drop rules that contain only the venue (that is the venue base rate, not a topic)
    rules = rules[rules["antecedents"].map(lambda a: any(not x.startswith("venue=") for x in a))]
    rules = rules.assign(
        target=rules["consequents"].map(lambda c: next(iter(c))),
        antecedent=rules["antecedents"].map(lambda a: " + ".join(sorted(a))),
        n=(rules["support"] * len(onehot)).round().astype(int),
    )
    # drop redundant rules that contain both a bigram and its own unigram ("answer + answer set")
    def redundant(a):
        bigrams = [x for x in a if " " in x]
        return any(w in a for b in bigrams for w in b.split())
    rules = rules[~rules["antecedents"].map(redundant)]
    # drop rules that do not improve: a child rule (fewer conditions) has the same target and nearly the same confidence
    best = {}
    for a, t, c in zip(rules["antecedents"], rules["target"], rules["confidence"]):
        best[(a, t)] = c
    keep = []
    for a, t, c in zip(rules["antecedents"], rules["target"], rules["confidence"]):
        subs = [best[(b, t)] for (b, tt) in best if tt == t and b < a]
        keep.append(not subs or c > max(subs) + 0.02)
    rules = rules[keep]
    rules = rules.assign(frontmatter=rules["antecedents"].map(lambda a: bool({w for x in a for w in x.split()} & FRONTMATTER)))
    return rules[["antecedent", "target", "n", "support", "confidence", "lift", "frontmatter"]].reset_index(drop=True)


def rule_score(onehot: pd.DataFrame, rules: pd.DataFrame, base: pd.Series) -> np.ndarray:
    """Itemset-based recommender: P(worth) = mean confidence of the matching rules (a SKIP rule contributes 1 - conf)."""
    est = np.zeros(len(onehot)); cnt = np.zeros(len(onehot))
    for _, r in rules.iterrows():
        cols = r["antecedent"].split(" + ")
        if not all(c in onehot.columns for c in cols):
            continue
        m = onehot[cols].all(axis=1).to_numpy()
        p = r["confidence"] if r["target"] == "WORTH" else 1 - r["confidence"]
        w = abs(np.log(r["lift"]))           # a rule that departs further from the base rate gets more weight
        est[m] += w * p; cnt[m] += w
    fallback = base.to_numpy()
    return np.where(cnt > 0, (est + fallback * 0.5) / (cnt + 0.5), fallback)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=PROJECT_ROOT / "data" / "train.csv")
    ap.add_argument("--test", type=Path, default=PROJECT_ROOT / "data" / "Test.csv")
    ap.add_argument("--folds", type=Path, default=PROJECT_ROOT / "data" / "folds" / "bge_oof_folds.csv")
    ap.add_argument("--oof", type=Path, default=PROJECT_ROOT / "results/model/oof_title_e4_8seed.csv",
                    help="OOF CSV with columns id, raw_gain")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "insights")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train, _ = load_input(args.train, train_flag=True)
    test, _ = load_input(args.test, known_venues=set(train["venue"]) - {""}, train_flag=False)
    train["id"], test["id"] = train["id"].astype(str), test["id"].astype(str)
    folds = pd.read_csv(args.folds, dtype={"id": str}).set_index("id")["fold"]
    oof = pd.read_csv(args.oof, dtype={"id": str}).set_index("id")
    train["fold"] = train["id"].map(folds).astype(int)
    train["raw_gain"] = train["id"].map(oof["raw_gain"])
    tv = train[train["venue"].isin(TEST_VENUES)].reset_index(drop=True)
    labels, venue = tv["Label"].to_numpy(), tv["venue"].to_numpy()
    test_counts = test["venue"].value_counts().reindex(TEST_VENUES).fillna(0).astype(int).to_dict()
    print(f"{len(tv)} train papers in the test venues; worthwhile base rate = {(labels > 1).mean():.3f}")

    # ============ 1. Apriori ============
    onehot, vocab = build_transactions(tv)
    print(f"{len(vocab)} word/phrase items (appearing in >= {MIN_ITEM_DF} titles)")
    rules_all = mine_rules(onehot)

    # Stability: mine on 4 folds, remeasure confidence on the held-out fold
    held = []
    oof_rule_score = np.zeros(len(tv))
    for f in range(1, 6):
        fit, val = tv["fold"].ne(f).to_numpy(), tv["fold"].eq(f).to_numpy()
        oh_fit, voc = build_transactions(tv[fit])
        r = mine_rules(oh_fit)
        oh_val, _ = build_transactions(tv[val], vocab=voc)
        for _, rr in r.iterrows():
            m = oh_val[rr["antecedent"].split(" + ")].all(axis=1)
            if m.sum() >= 3:
                held.append({"antecedent": rr["antecedent"], "target": rr["target"], "fold": f,
                             "fit_conf": float(rr["confidence"]),
                             "held_conf": float(oh_val.loc[m, rr["target"]].mean())})
        base_rate = tv[fit].groupby("venue")["Label"].apply(lambda x: (x > 1).mean())
        oof_rule_score[val] = rule_score(oh_val, r, tv.loc[val, "venue"].map(base_rate))
    held = pd.DataFrame(held)
    stab = (held.groupby(["antecedent", "target"])[["fold", "fit_conf", "held_conf"]]
                .apply(lambda g: pd.Series({"folds_found": g["fold"].nunique(),
                                            "fit_conf": g["fit_conf"].mean(),      # confidence on the 4 folds used for mining
                                            "held_conf": g["held_conf"].mean()}))  # remeasured on the held-out fold
                .reset_index())
    rules_all = rules_all.merge(stab, on=["antecedent", "target"], how="left")
    rules_all["folds_found"] = rules_all["folds_found"].fillna(0).astype(int)
    base_worth = (labels > 1).mean()
    rules_all["held_lift"] = np.where(rules_all["target"] == "WORTH",
                                      rules_all["held_conf"] / base_worth,
                                      rules_all["held_conf"] / (1 - base_worth))
    stable = rules_all[(rules_all["folds_found"] >= 4) & (rules_all["held_lift"] > 1.1)]
    groups = {"worth": stable["target"].eq("WORTH") & ~stable["frontmatter"],
              "skip_topic": stable["target"].eq("SKIP") & ~stable["frontmatter"],
              "skip_frontmatter": stable["target"].eq("SKIP") & stable["frontmatter"]}
    for name, mask in groups.items():
        t = stable[mask].sort_values(["lift", "n"], ascending=False).drop_duplicates("antecedent")
        t.round(3).to_csv(args.out / f"rules_{name}.csv", index=False, lineterminator="\n")
        print(f"\nStable rules — {name} ({len(t)} rules, top 12 by lift):")
        print(t.head(12)[["antecedent", "n", "confidence", "lift", "fit_conf", "held_conf", "held_lift"]].round(3).to_string(index=False))
    rules_all.round(4).to_csv(args.out / "rules_all.csv", index=False, lineterminator="\n")

    # Rule-only recommender (itemset-method baseline), scored with the assignment metric
    tv["rule_score"] = oof_rule_score
    venue_base = tv.groupby("venue")["Label"].apply(lambda x: (x > 1).mean())
    baselines = {
        "venue base rate only": tv["venue"].map(venue_base).to_numpy() + np.random.default_rng(SEED).uniform(0, 1e-6, len(tv)),
        "association rules (Apriori)": oof_rule_score,
        "SPECTER2 e4_8seed": tv["raw_gain"].to_numpy(),
    }
    rank = lambda x: pd.Series(x).rank(pct=True).to_numpy()
    baselines["90% SPECTER2 + 10% rules (rank)"] = 0.9 * rank(baselines["SPECTER2 e4_8seed"]) + 0.1 * rank(oof_rule_score)
    scores = {k: {s: venue_matched(v, labels, venue, test_counts, s) for s in (42, 137)} for k, v in baselines.items()}
    sc = pd.DataFrame(scores).T.rename(columns={42: "OOF_42", 137: "OOF_137"}).round(5)
    print("\nRecommender comparison (venue-matched OOF, top 358):")
    print(sc.to_string())
    sc.to_csv(args.out / "rule_recommender_scores.csv", lineterminator="\n")

    # ============ 2. KMeans ============
    all_titles = pd.concat([train["title"], test["title"]], ignore_index=True).fillna("")
    tfidf = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2), min_df=3, sublinear_tf=True, lowercase=False)
    X = tfidf.fit_transform(all_titles)
    svd = TruncatedSVD(SVD_DIMS, random_state=SEED)
    Z = normalize(svd.fit_transform(X))
    sil = []
    for k in (8, 10, 12, 14, 16, 18, 20):
        lab_k = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
        sil.append({"k": k, "silhouette": silhouette_score(Z, lab_k, sample_size=2000, random_state=SEED)})
    pd.DataFrame(sil).round(4).to_csv(args.out / "kmeans_silhouette.csv", index=False, lineterminator="\n")
    km = KMeans(N_CLUSTERS, n_init=20, random_state=SEED).fit(Z)
    cl = km.labels_
    terms = np.array(tfidf.get_feature_names_out())
    centers = svd.inverse_transform(km.cluster_centers_)
    top_terms = {c: ", ".join(terms[np.argsort(-centers[c])[:6]]) for c in range(N_CLUSTERS)}

    n_train = len(train)
    train["cluster"], test["cluster"] = cl[:n_train], cl[n_train:]
    tvc = train[train["venue"].isin(TEST_VENUES)].copy()
    # the model selects papers in each fold the way scoring does: top 60% by raw_gain
    tvc["selected"] = False
    for f in range(1, 6):
        m = tvc["fold"].eq(f)
        k = round(m.sum() * N_SELECT / N_TEST_ROWS)
        tvc.loc[tvc[m].nlargest(k, "raw_gain").index, "selected"] = True
    tvc["worth"] = tvc["Label"] > 1
    tvc["gain"] = (tvc["Label"] - 1) / 4
    rows = []
    for c, g in tvc.groupby("cluster"):
        rows.append({
            "cluster": c, "topic (characteristic terms)": top_terms[c], "n_train": len(g),
            "n_test": int((test["cluster"] == c).sum()),
            "worthwhile rate": g["worth"].mean(), "mean label": g["Label"].mean(),
            "selection rate": g["selected"].mean(),
            "false selection (label 1 among selected)": (g["selected"] & ~g["worth"]).sum() / max(g["selected"].sum(), 1),
            "missed worthwhile paper": (~g["selected"] & g["worth"]).sum() / max(g["worth"].sum(), 1),
            "prediction bias (predicted gain - true)": (g["raw_gain"] - g["gain"]).mean(),
        })
    clusters = pd.DataFrame(rows).sort_values("worthwhile rate", ascending=False).round(3)
    clusters.to_csv(args.out / "clusters.csv", index=False, lineterminator="\n")
    pd.concat([train[["id", "venue", "cluster"]].assign(split="train"),
               test[["id", "venue", "cluster"]].assign(split="test")]).to_csv(args.out / "cluster_assignments.csv", index=False, lineterminator="\n")
    print("\nSilhouette:", pd.DataFrame(sil).round(3).to_dict("records"))
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(clusters.to_string(index=False))

    (args.out / "manifest.json").write_text(json.dumps({
        "oof": (args.oof.resolve().relative_to(PROJECT_ROOT).as_posix()
                if args.oof.resolve().is_relative_to(PROJECT_ROOT) else args.oof.name), "min_item_df": MIN_ITEM_DF, "min_rule_count": MIN_RULE_COUNT,
        "n_clusters": N_CLUSTERS, "seed": SEED, "tfidf_fit": "train+test titles (unsupervised, no labels)",
    }, indent=2))


if __name__ == "__main__":
    main()
