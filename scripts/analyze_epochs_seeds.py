"""Re-score the Kaggle epoch x seed experiment and reproduce every number in the 06/12 hand-over.

Inputs are the outputs of notebooks/02_train_specter2_e4_8seed_kaggle.ipynb (runs/*.npz).
The evaluation protocol is identical to the notebook: 500 OOF lists of 596 papers drawn with the
test venue mix (seeds 42 and 137), top 358 selected on the whole list, two 298-paper halves scored
with the official metric and averaged.

Outputs (results/analysis/):
  configs.csv          — every configuration/variant vs the e3_3seed replica and vs e4_8seed
  test_differences.csv — papers that differ between e4_8seed and the reference submission
  public_private.json  — how much one 298-paper half (Public) says about the other (Private)
  disagreement_penalty.csv — selection by mean gain − λ · (std across the 8 seeds), λ ∈ {0.25, 0.5, 1}
  error_cases.csv      — most confident wrong selections / misses of e4_8seed (out-of-fold)

Usage:
    python scripts/analyze_epochs_seeds.py \
        --runs results/model/runs \
        --reference submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.data import load_input  # noqa: E402

TEST_VENUES = ["cav", "lics", "kr", "lpnmr"]
SEEDS = [42, 123, 456, 7, 2024, 31337, 777, 1001]   # same order as the notebook
EPOCHS = [3, 4, 5]
N_FOLDS, N_SELECT, N_ROWS = 5, 358, 596
EVAL_SEEDS, EVAL_SAMPLES = [42, 137], 500


def official_score(priority, label):
    sel = np.flatnonzero(priority > 0)
    total = int((label > 1).sum())
    if len(sel) == 0 or total == 0:
        return 0.0, 0.0, 0.0
    order = sel[np.argsort(-priority[sel], kind="stable")]
    w = 1 / np.log2(np.arange(2, len(order) + 2))
    q = float((w * (label[order] - 1) / 4).sum() / w.sum())
    r = float((label[order] > 1).sum() / total)
    return (2 * q * r / (q + r) if q + r else 0.0), q, r


def top_k(score, k):
    p = np.zeros(len(score))
    top = np.argsort(-score, kind="stable")[:k]
    p[top] = score[top] - score.min() + 1.0
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=PROJECT_ROOT / "results/model/runs")
    ap.add_argument("--train", type=Path, default=PROJECT_ROOT / "data/train.csv")
    ap.add_argument("--test", type=Path, default=PROJECT_ROOT / "data/Test.csv")
    ap.add_argument("--reference", type=Path,
                    default=PROJECT_ROOT / "submissions/final/aligned_specter_upper_tail_rerank_top358_trial.csv")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results/analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train, _ = load_input(args.train, train_flag=True)
    test, _ = load_input(args.test, known_venues=set(train["venue"]) - {""}, train_flag=False)
    train["id"], test["id"] = train["id"].astype(str), test["id"].astype(str)
    labels, venue = train["Label"].to_numpy(), train["venue"].to_numpy()
    n_train, n_test = len(train), len(test)

    def load(epochs, seeds):
        oof, tst = np.zeros((n_train, 2)), np.zeros((n_test, 2))
        for s in seeds:
            for f in range(1, N_FOLDS + 1):
                d = np.load(args.runs / f"e{epochs}_s{s}_f{f}.npz")
                oof[d["val_idx"]] += d["val"][-1]
                tst += d["test"][-1] / N_FOLDS
        return oof / len(seeds), tst / len(seeds)

    # Sample exactly as the notebook does
    counts = test["venue"].value_counts().reindex(TEST_VENUES).fillna(0).astype(int).to_dict()
    pools = {v: np.flatnonzero(venue == v) for v in TEST_VENUES}
    draws = {}
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed)
        draws[seed] = []
        for _ in range(EVAL_SAMPLES):
            idx = np.concatenate([rng.choice(pools[v], n, replace=True) for v, n in counts.items()])
            half = rng.permutation(len(idx))
            draws[seed].append((idx, half[: len(idx) // 2], half[len(idx) // 2:]))

    def halves(select, order, k=N_SELECT):
        """Score of each half (Public-like, Private-like) for every simulated list."""
        out = {}
        for seed in EVAL_SEEDS:
            h = []
            for idx, h1, h2 in draws[seed]:
                top = np.argsort(-select[idx], kind="stable")[:k]
                p = np.zeros(len(idx)); p[top] = order[idx][top] - order.min() + 1.0
                lab = labels[idx]
                h.append((official_score(p[h1], lab[h1])[0], official_score(p[h2], lab[h2])[0]))
            out[seed] = np.array(h)
        return out

    tv = np.isin(venue, TEST_VENUES)
    fold_ids = None
    # each paper's fold is taken from the npz files themselves
    fold_ids = np.zeros(n_train, int)
    for f in range(1, N_FOLDS + 1):
        fold_ids[np.load(args.runs / f"e3_s42_f{f}.npz")["val_idx"]] = f

    def folds(select, order):
        res = []
        for f in range(1, N_FOLDS + 1):
            m = np.flatnonzero((fold_ids == f) & tv)
            k = round(len(m) * N_SELECT / N_ROWS)
            top = np.argsort(-select[m], kind="stable")[:k]
            p = np.zeros(len(m)); p[top] = order[m][top] - order.min() + 1.0
            res.append(official_score(p, labels[m])[0])
        return np.array(res)

    o = {(e, n): load(e, SEEDS[:n]) for e in EPOCHS for n in (1, 3, 8)}
    rank = lambda x: pd.Series(x).rank(pct=True).to_numpy()
    variants = {f"e{e}_{n}seed": (o[(e, n)][0][:, 0], o[(e, n)][0][:, 0], o[(e, n)][1][:, 0], N_SELECT)
                for e in EPOCHS for n in (1, 3, 8)}
    g = lambda e: o[(e, 8)][0][:, 0]
    t = lambda e: o[(e, 8)][1][:, 0]
    variants["avg_e3_e4_e5_8seed"] = ((g(3) + g(4) + g(5)) / 3,) * 2 + ((t(3) + t(4) + t(5)) / 3, N_SELECT)
    variants["avg_e4_e5_8seed"] = ((g(4) + g(5)) / 2,) * 2 + ((t(4) + t(5)) / 2, N_SELECT)
    p4 = o[(4, 8)][0][:, 1]
    variants["e4_8seed_select85gain15prob"] = (0.85 * rank(g(4)) + 0.15 * rank(p4), g(4), None, N_SELECT)
    variants["e4_8seed_top333"] = (g(4), g(4), None, 333)
    variants["e4_8seed_top387"] = (g(4), g(4), None, 387)

    scored = {name: (halves(s, ordr, k), folds(s, ordr) if k == N_SELECT else None)
              for name, (s, ordr, _, k) in variants.items()}
    rows = []
    base, best = scored["e3_3seed"], scored["e4_8seed"]
    for name, (h, fs) in scored.items():
        r = {"variant": name}
        for s in EVAL_SEEDS:
            m = h[s].mean(1)
            r[f"oof_{s}"] = m.mean()
            r[f"delta_vs_e3_3seed_{s}"] = (m - base[0][s].mean(1)).mean()
            r[f"delta_vs_e4_8seed_{s}"] = (m - best[0][s].mean(1)).mean()
            r[f"win%_vs_e3_3seed_{s}"] = 100 * (m > base[0][s].mean(1)).mean()
        if fs is not None:
            r["outer_fold_mean"] = fs.mean()
            r["fold_wins_vs_e3_3seed"] = int((fs > base[1]).sum())
            r["fold_wins_vs_e4_8seed"] = int((fs > best[1]).sum())
        rows.append(r)
    configs = pd.DataFrame(rows).round(5)
    configs.to_csv(args.out / "configs.csv", index=False, lineterminator="\n")
    with pd.option_context("display.width", 250):
        print(configs.to_string(index=False))

    # Public vs Private: e4_8seed - e3_3seed gap on the two halves of the same list
    d_pub = np.concatenate([best[0][s][:, 0] - base[0][s][:, 0] for s in EVAL_SEEDS])
    d_pri = np.concatenate([best[0][s][:, 1] - base[0][s][:, 1] for s in EVAL_SEEDS])
    bad = d_pub <= -0.006
    pp = {
        "half_delta_mean": round(float(d_pub.mean()), 5),
        "half_delta_sd": round(float(d_pub.std()), 5),
        "p_public_drop_le_0.0083": round(float((d_pub <= -0.0083).mean()), 3),
        "corr_public_private_delta": round(float(np.corrcoef(d_pub, d_pri)[0, 1]), 3),
        "p_private_better_unconditional": round(float((d_pri > 0).mean()), 3),
        "p_private_better_given_public_drop_le_0.006": round(float((d_pri[bad] > 0).mean()), 3),
        "n_lists_with_public_drop_le_0.006": int(bad.sum()),
    }
    (args.out / "public_private.json").write_text(json.dumps(pp, indent=2))
    print(json.dumps(pp, indent=2))

    # Test-set difference between e4_8seed and the reference submission (0.66879)
    ref = pd.read_csv(args.reference, dtype={"id": str})
    ref_sel = set(ref.loc[ref["priority"] > 0, "id"])
    e4_sel = set(test["id"].to_numpy()[np.argsort(-t(4), kind="stable")[:N_SELECT]])
    diff = pd.concat([test.loc[test["id"].isin(e4_sel - ref_sel), ["id", "venue", "title"]].assign(change="in (selected only by e4_8seed)"),
                      test.loc[test["id"].isin(ref_sel - e4_sel), ["id", "venue", "title"]].assign(change="out (selected only by the reference submission)")])
    diff.to_csv(args.out / "test_differences.csv", index=False, lineterminator="\n")
    print(f"\ne4_8seed differs from the reference submission by {len(e4_sel - ref_sel)} papers in / {len(ref_sel - e4_sel)} papers out")
    print(diff.groupby(["change", "venue"]).size().to_string())

    # Seed-disagreement penalty (original design: s_ens − λ · disagreement), keeping k = 358
    per_seed, per_seed_test = np.zeros((len(SEEDS), n_train)), np.zeros((len(SEEDS), n_test))
    for i, s in enumerate(SEEDS):
        for f in range(1, N_FOLDS + 1):
            d = np.load(args.runs / f"e4_s{s}_f{f}.npz")
            per_seed[i, d["val_idx"]] = d["val"][-1][:, 0]
            per_seed_test[i] += d["test"][-1][:, 0] / N_FOLDS
    mean, spread = per_seed.mean(0), per_seed.std(0)
    test_spread = per_seed_test.std(0)
    base_sel = set(np.argsort(-t(4), kind="stable")[:N_SELECT])
    lam_rows = []
    for lam in (0.25, 0.5, 1.0):
        h, fs = halves(mean - lam * spread, mean), folds(mean - lam * spread, mean)
        r = {"lambda": lam}
        for s in EVAL_SEEDS:
            d = h[s].mean(1) - best[0][s].mean(1)
            r[f"delta_vs_e4_8seed_{s}"], r[f"win%_{s}"] = d.mean(), 100 * (d > 0).mean()
        r["fold_wins_vs_e4_8seed"] = int((fs > best[1]).sum())
        r["test_papers_changed"] = len(set(np.argsort(-(t(4) - lam * test_spread), kind="stable")[:N_SELECT]) - base_sel)
        lam_rows.append(r)
    lam_df = pd.DataFrame(lam_rows).round(5)
    lam_df.to_csv(args.out / "disagreement_penalty.csv", index=False, lineterminator="\n")
    print(f"\nStandard deviation across 8 seeds: OOF {spread.mean():.4f}, test {test_spread.mean():.4f} "
          "(test is smaller because each seed is already a mean of 5 folds)")
    print(lam_df.to_string(index=False))

    # Representative error cases (OOF, the 4 test venues, select 60% of each fold the way scoring does)
    tvdf = train.loc[tv, ["id", "venue", "year", "title", "Label"]].copy()
    tvdf["pred_gain"], tvdf["fold"] = g(4)[tv], fold_ids[tv]
    tvdf["selected"] = False
    for f in range(1, N_FOLDS + 1):
        m = tvdf["fold"].eq(f)
        tvdf.loc[tvdf[m].nlargest(round(m.sum() * N_SELECT / N_ROWS), "pred_gain").index, "selected"] = True
    wrong_in = tvdf[tvdf["selected"] & tvdf["Label"].eq(1)].nlargest(8, "pred_gain").assign(error="false selection: label 1 but a very high score")
    missed = tvdf[~tvdf["selected"] & tvdf["Label"].ge(4)].nsmallest(8, "pred_gain").assign(error="missed worthwhile paper: label 4–5 but a very low score")
    cases = pd.concat([wrong_in, missed])[["error", "id", "venue", "year", "Label", "pred_gain", "title"]].round(4)
    cases.to_csv(args.out / "error_cases.csv", index=False, lineterminator="\n")
    with pd.option_context("display.max_colwidth", 70, "display.width", 200):
        print("\n" + cases.to_string(index=False))


if __name__ == "__main__":
    main()
