"""Mechanistic offline generalization audit for H2 (Frozen Qwen3-Embedding-4B).

Checks whether H2's OOF gain comes from true paper-level semantic signal or
from dataset metadata/year/capacity overfitting before submitting to Kaggle:
  1. Adversarial Validation: Train(test-venues) vs Test.csv ROC-AUC on PCA(qwen_emb).
  2. Within-(venue, year) demeaned residual correlation + forward-year holdout (<=2019 -> >=2020).
  3. Capacity & weight sweep (pca_dim in [64, 128, 256], weights 10-20%, plus Order-Only shortlist-safe mode) across Seed 42 & 137.
  4. Test.csv shortlist diff vs Public #1 (0.66879) to inspect added/dropped papers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.audits_h1_h2_h3.scripts.audit_a1_a5 import _normalize_doi
from experiments.audits_h1_h2_h3.scripts.evaluate_h2_frozen_llm import fit_h2_oof, load_h2_features
from experiments.audits_h1_h2_h3.scripts.evaluate_hybrid_aux import (
    TOP_K,
    build_priority,
    evaluate_methods,
    fold_rank,
    load_hybrid_archive,
    pct_rank,
    summarize,
)
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score


def adversarial_drift_check(
    train: pd.DataFrame,
    test: pd.DataFrame,
    tr_emb: np.ndarray,
    te_emb: np.ndarray,
) -> dict[str, float]:
    test_venues = set(test["venue"].astype(str))
    mask = train["venue"].isin(test_venues).to_numpy()
    X = np.vstack([tr_emb[mask], te_emb])
    y = np.concatenate([np.zeros(int(mask.sum()), dtype=int), np.ones(len(test), dtype=int)])
    groups = np.concatenate([
        normalize_title(train.loc[mask, "title"]).to_numpy(),
        normalize_title(test["title"]).to_numpy(),
    ])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs: dict[str, float] = {}
    for dim in (64, 256):
        oof = np.zeros(len(y), dtype=float)
        for tr_idx, va_idx in skf.split(X, y):
            va_titles = set(groups[va_idx]) - {""}
            keep = tr_idx[~np.isin(groups[tr_idx], list(va_titles))]
            pipe = make_pipeline(
                PCA(n_components=min(dim, len(keep) - 1), random_state=42),
                StandardScaler(),
                LogisticRegression(C=0.25, max_iter=1000, random_state=42),
            )
            pipe.fit(X[keep], y[keep])
            oof[va_idx] = pipe.predict_proba(X[va_idx])[:, 1]
        aucs[f"adv_auc_pca{dim}"] = float(roc_auc_score(y, oof))
    return aucs


def within_venue_year_check(
    train: pd.DataFrame,
    sp_g: np.ndarray,
    oof_eg: np.ndarray,
) -> dict[str, float]:
    df = train[["venue", "year", "Label"]].copy()
    df["y_gain"] = (df["Label"].to_numpy(float) - 1.0) / 4.0
    df["sp_g"] = sp_g
    df["h2_g"] = oof_eg
    df = df[df["venue"].isin(["cav", "lics"]) & df["year"].notna()].copy()

    # Demean within exact (venue, year) cells having >= 5 papers
    cell_sizes = df.groupby(["venue", "year"])["y_gain"].transform("size")
    df = df[cell_sizes >= 5].copy()
    for col in ("y_gain", "sp_g", "h2_g"):
        df[col + "_dm"] = df[col] - df.groupby(["venue", "year"])[col].transform("mean")
    df["sp_res_dm"] = df["y_gain_dm"] - df["sp_g_dm"]

    rho_y = float(spearmanr(df["h2_g_dm"], df["y_gain_dm"]).statistic)
    rho_res = float(spearmanr(df["h2_g_dm"], df["sp_res_dm"]).statistic)

    # Pairwise concordance within exact (venue, year)
    sp_ok = blend_ok = total_pairs = 0
    blend_dm = 0.80 * pct_rank(df["sp_g"].to_numpy()) + 0.20 * pct_rank(df["h2_g"].to_numpy())
    df["blend"] = blend_dm
    for _, grp in df.groupby(["venue", "year"]):
        yv = grp["Label"].to_numpy(int)
        sv = grp["sp_g"].to_numpy(float)
        bv = grp["blend"].to_numpy(float)
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                if yv[i] == yv[j]:
                    continue
                sign = 1 if yv[i] > yv[j] else -1
                total_pairs += 1
                if (sv[i] - sv[j]) * sign > 0:
                    sp_ok += 1
                if (bv[i] - bv[j]) * sign > 0:
                    blend_ok += 1

    return {
        "n_cells_ge5": int(len(df)),
        "within_vy_spearman_h2_vs_label": rho_y,
        "within_vy_spearman_h2_vs_sp_residual": rho_res,
        "within_vy_pairwise_acc_sp": sp_ok / max(total_pairs, 1),
        "within_vy_pairwise_acc_blend80_20": blend_ok / max(total_pairs, 1),
        "within_vy_total_pairs": int(total_pairs),
    }


def forward_year_holdout_check(
    train: pd.DataFrame,
    tr_emb: np.ndarray,
    sp_g: np.ndarray,
    cutoff_year: int = 2019,
    pca_dim: int = 128,
) -> dict[str, float]:
    years = train["year"].fillna(-1).astype(int).to_numpy()
    title_norm = normalize_title(train["title"]).to_numpy()
    doi_norm = _normalize_doi(train["doi"]).to_numpy()
    y_gain = (train["Label"].to_numpy(float) - 1.0) / 4.0

    future_mask = (years > cutoff_year) & train["venue"].isin(["cav", "lics"]).to_numpy()
    fut_titles = set(title_norm[future_mask]) - {""}
    fut_dois = set(doi_norm[future_mask]) - {""}
    past_mask = (
        (years > 0)
        & (years <= cutoff_year)
        & (~np.isin(title_norm, list(fut_titles)))
        & (~np.isin(doi_norm, list(fut_dois)))
    )
    pipe = make_pipeline(
        PCA(n_components=min(pca_dim, int(past_mask.sum()) - 1), random_state=42),
        RidgeCV(alphas=np.logspace(-1, 4, 21)),
    )
    pipe.fit(tr_emb[past_mask], y_gain[past_mask])
    fut_h2 = pipe.predict(tr_emb[future_mask])
    fut_sp = sp_g[future_mask]
    fut_y = train.loc[future_mask, "Label"].to_numpy(int)
    fut_ids = train.loc[future_mask, "id"].to_numpy(str)

    fut_sp_r = pct_rank(fut_sp)
    fut_h2_r = pct_rank(fut_h2)
    k = round(TOP_K / 596 * len(fut_y))

    res: dict[str, float] = {
        "cutoff_year": int(cutoff_year),
        "n_past_fit": int(past_mask.sum()),
        "n_future_cav_lics": int(future_mask.sum()),
        "future_spearman_h2_vs_sp_residual": float(
            spearmanr(fut_h2, (fut_y - 1.0) / 4.0 - fut_sp).statistic
        ),
        "future_auc_sp": float(roc_auc_score((fut_y > 1).astype(int), fut_sp)),
        "future_auc_85_15": float(roc_auc_score((fut_y > 1).astype(int), 0.85 * fut_sp_r + 0.15 * fut_h2_r)),
        "future_auc_80_20": float(roc_auc_score((fut_y > 1).astype(int), 0.80 * fut_sp_r + 0.20 * fut_h2_r)),
    }
    for name, sel, ord_ in (
        ("sp", fut_sp, fut_sp),
        ("blend85_15", 0.85 * fut_sp_r + 0.15 * fut_h2_r, 0.85 * fut_sp_r + 0.15 * fut_h2_r),
        ("blend80_20", 0.80 * fut_sp_r + 0.20 * fut_h2_r, 0.80 * fut_sp_r + 0.20 * fut_h2_r),
        ("ord_only_80_20", fut_sp, 0.80 * fut_sp_r + 0.20 * fut_h2_r),
    ):
        prio = build_priority(sel, ord_, fut_ids, k)
        m = compute_competition_score(fut_y, prio, fut_ids)
        res[f"future_score_{name}"] = float(m["score"])
    return res


def test_shortlist_diff(
    test: pd.DataFrame,
    te_sp_g: np.ndarray,
    te_eg: np.ndarray,
    upper_tail_csv: Path,
) -> dict[str, object]:
    te_sp_r = pct_rank(te_sp_g)
    te_eg_r = pct_rank(te_eg)
    ids = test["id"].to_numpy(str)

    top_base = set(ids[build_priority(te_sp_g, te_sp_g, ids, TOP_K) > 0])
    top_85 = set(ids[build_priority(0.85 * te_sp_r + 0.15 * te_eg_r, te_sp_g, ids, TOP_K) > 0])
    top_80 = set(ids[build_priority(0.80 * te_sp_r + 0.20 * te_eg_r, te_sp_g, ids, TOP_K) > 0])

    top_ut: set[str] = set()
    if upper_tail_csv.is_file():
        ut_df = pd.read_csv(upper_tail_csv, dtype={"id": str})
        top_ut = set(ut_df.loc[ut_df["priority"] > 0, "id"].astype(str))

    added_80 = sorted(top_80 - top_base)
    dropped_80 = sorted(top_base - top_80)
    idx_map = test.set_index("id")

    def _describe(paper_ids: list[str]) -> list[dict[str, str]]:
        rows = []
        for pid in paper_ids[:10]:
            r = idx_map.loc[pid]
            rows.append({
                "id": pid,
                "venue": str(r["venue"]),
                "year": str(int(r["year"])) if pd.notna(r["year"]) else "",
                "title": str(r["title"])[:90],
            })
        return rows

    return {
        "overlap_base_vs_ut": len(top_base & top_ut) if top_ut else None,
        "changed_papers_85_15_vs_base": len(top_85 - top_base),
        "changed_papers_80_20_vs_base": len(top_80 - top_base),
        "sample_added_by_80_20": _describe(added_80),
        "sample_dropped_by_80_20": _describe(dropped_80),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h2-features", type=Path, default=ROOT / "h2_frozen_llm_features.npz")
    parser.add_argument("--oof-archive", type=Path, default=ROOT / "aligned_specter_oof_results.zip")
    parser.add_argument(
        "--upper-tail-csv",
        type=Path,
        default=ROOT / "submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv",
    )
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/h2_generalization_audit",
    )
    args = parser.parse_args()

    train_path, test_path = ROOT / "data/train.csv", ROOT / "data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)

    folds, sp_g, _, te_sp_g, _ = load_hybrid_archive(
        args.oof_archive, train_path, test_path, train, test
    )
    tr_emb, te_emb, tr_genre, te_genre, _ = load_h2_features(args.h2_features, train, test)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("== 1. Adversarial Validation (Train test-venues vs Test.csv) ==")
    adv = adversarial_drift_check(train, test, tr_emb, te_emb)
    for k, v in adv.items():
        print(f"  {k}: {v:.4f} (closer to 0.50 = lower train/test shift)")

    # Fit default PCA=128 & PCA=256 for structural checks
    oof_eg_128, te_eg_128, *_ = fit_h2_oof(train, folds, tr_emb, te_emb, None, None, sp_g, te_sp_g, pca_dim=128)
    oof_eg_256, te_eg_256, *_ = fit_h2_oof(train, folds, tr_emb, te_emb, None, None, sp_g, te_sp_g, pca_dim=256)

    print("\n== 2. Within-(Venue x Year) & Forward-Time Generalization ==")
    vy128 = within_venue_year_check(train, sp_g, oof_eg_128)
    vy256 = within_venue_year_check(train, sp_g, oof_eg_256)
    fwd128 = forward_year_holdout_check(train, tr_emb, sp_g, cutoff_year=2019, pca_dim=128)
    print(
        f"  Within (venue,year) n={vy128['n_cells_ge5']} | "
        f"Spearman(H2_128, sp_res)={vy128['within_vy_spearman_h2_vs_sp_residual']:+.4f} | "
        f"Spearman(H2_256, sp_res)={vy256['within_vy_spearman_h2_vs_sp_residual']:+.4f}"
    )
    print(
        f"  Within (venue,year) pairwise acc ({vy128['within_vy_total_pairs']} pairs): "
        f"SP={vy128['within_vy_pairwise_acc_sp']:.4f} vs Blend80/20(pca128)={vy128['within_vy_pairwise_acc_blend80_20']:.4f}"
    )
    print(
        f"  Forward holdout (>2019 CAV U LICS, n={fwd128['n_future_cav_lics']}): "
        f"Spearman(H2_128, sp_res)={fwd128['future_spearman_h2_vs_sp_residual']:+.4f} | "
        f"SP={fwd128['future_score_sp']:.5f} | OrdOnly80/20={fwd128['future_score_ord_only_80_20']:.5f} | "
        f"Blend85/15={fwd128['future_score_blend85_15']:.5f} | Blend80/20={fwd128['future_score_blend80_20']:.5f}"
    )

    print("\n== 3. PCA Capacity Sweep + Order-Only (Shortlist-Preserving) across Seeds 42 & 137 ==")
    sp_gr = fold_rank(sp_g, folds)
    sweep_rows = []
    for dim in (64, 128, 256):
        oof_eg, _, _, _, *_ = fit_h2_oof(train, folds, tr_emb, te_emb, None, None, sp_g, te_sp_g, pca_dim=dim)
        eg_r = fold_rank(oof_eg, folds)
        methods = {
            "specter_base": (sp_g, sp_g),
            "ord_only_90_10": (sp_g, 0.90 * sp_gr + 0.10 * eg_r),
            "ord_only_85_15": (sp_g, 0.85 * sp_gr + 0.15 * eg_r),
            "ord_only_80_20": (sp_g, 0.80 * sp_gr + 0.20 * eg_r),
            "blend_90_10": (0.90 * sp_gr + 0.10 * eg_r, 0.90 * sp_gr + 0.10 * eg_r),
            "blend_85_15": (0.85 * sp_gr + 0.15 * eg_r, 0.85 * sp_gr + 0.15 * eg_r),
            "blend_80_20": (0.80 * sp_gr + 0.20 * eg_r, 0.80 * sp_gr + 0.20 * eg_r),
        }
        for seed in (42, 137):
            tbl = evaluate_methods(train, test, folds, methods, args.draws, seed)
            sm = summarize(tbl, reference="specter_base")
            sm["pca_dim"] = dim
            sm["seed"] = seed
            sweep_rows.append(sm)

    sweep_df = pd.concat(sweep_rows, ignore_index=True)
    sweep_df.to_csv(args.output_dir / "pca_sweep.csv", index=False)

    piv = sweep_df[sweep_df["method"] != "specter_base"].pivot_table(
        index=["pca_dim", "method"],
        columns=["scope", "seed"],
        values=["delta_vs_base", "wins"],
    )
    print(piv.round(5).to_string())

    print("\n== 4. Test.csv Shortlist Diff vs specter_base / 0.66879 ==")
    diff = test_shortlist_diff(test, te_sp_g, te_eg_128, args.upper_tail_csv)
    print(f"  Changed papers in top 358 (pca128): 85/15={diff['changed_papers_85_15_vs_base']} | 80/20={diff['changed_papers_80_20_vs_base']}")
    print("  Sample added (80/20):", diff["sample_added_by_80_20"][:5])
    print("  Sample dropped (80/20):", diff["sample_dropped_by_80_20"][:5])

    report = {
        "adversarial": adv,
        "within_venue_year_pca128": vy128,
        "within_venue_year_pca256": vy256,
        "forward_holdout_pca128": fwd128,
        "test_diff_pca128": diff,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved full audit to {args.output_dir}")


if __name__ == "__main__":
    main()
