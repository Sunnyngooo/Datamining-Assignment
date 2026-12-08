"""Probe H1: Proceedings-structure features (DOI volume + id/ordinal neighbors).

Computes leak-controlled out-of-fold proceedings features strictly from outer-train
residuals (excluding validation fold, matching titles, and matching DOIs), then evaluates
direct additive and nested-Ridge stacked adjustments on the standard 500 paired
venue-matched cohorts + 5 outer folds.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.audits_h1_h2_h3.scripts.audit_a1_a5 import _normalize_doi, parse_doi_parts
from experiments.audits_h1_h2_h3.scripts.evaluate_hybrid_aux import (
    SAMPLE_SEED,
    TOP_K,
    build_priority,
    evaluate_methods,
    fold_rank,
    load_hybrid_archive,
    pct_rank,
    summarize,
)
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title


def _extract_meta(df: pd.DataFrame) -> pd.DataFrame:
    parsed = [parse_doi_parts(d) for d in df["doi"]]
    out = pd.DataFrame(
        {
            "id_num": pd.to_numeric(df["id"], errors="coerce").to_numpy(dtype=float),
            "venue": df["venue"].astype(str).to_numpy(),
            "year": df["year"].fillna(-1).astype(int).to_numpy(),
            "vol": [p[1] for p in parsed],
            "ord": [p[2] for p in parsed],
            "title_norm": normalize_title(df["title"]).to_numpy(),
            "doi_norm": _normalize_doi(df["doi"]).to_numpy(),
        }
    )
    # Normalized ID position within (venue, year)
    out["norm_pos"] = out.groupby(["venue", "year"])["id_num"].transform(
        lambda s: (s - s.min()) / max(float(s.max() - s.min()), 1.0)
    ).fillna(0.5)
    return out


def _compute_features_for_target(
    fit_meta: pd.DataFrame,
    fit_res: np.ndarray,
    fit_wres: np.ndarray,
    tgt_meta: pd.DataFrame,
) -> np.ndarray:
    """Compute 7 leak-free proceedings features for tgt_meta using only fit_meta labels."""
    n_tgt = len(tgt_meta)
    feats = np.zeros((n_tgt, 7), dtype=float)

    # Pre-index fit rows by volume and by (venue, year)
    vol_stats: dict[str, tuple[float, float, int]] = {}
    for vol, grp in fit_meta[fit_meta["vol"] != ""].groupby("vol"):
        idx = grp.index.to_numpy()
        n = len(idx)
        shrink = n / (n + 10.0)
        vol_stats[vol] = (
            float(fit_res[idx].mean()) * shrink,
            float(fit_wres[idx].mean()) * shrink,
            n,
        )

    vy_index: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, grp in fit_meta.groupby(["venue", "year"]):
        idx = grp.index.to_numpy()
        vy_index[key] = (
            grp["id_num"].to_numpy(dtype=float),
            fit_res[idx],
            fit_wres[idx],
        )

    vol_ord_index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    valid_ord = fit_meta[(fit_meta["vol"] != "") & fit_meta["ord"].notna()]
    for vol, grp in valid_ord.groupby("vol"):
        idx = grp.index.to_numpy()
        vol_ord_index[vol] = (grp["ord"].to_numpy(dtype=float), fit_res[idx])

    tgt_vols = tgt_meta["vol"].to_numpy()
    tgt_venues = tgt_meta["venue"].to_numpy()
    tgt_years = tgt_meta["year"].to_numpy()
    tgt_ids = tgt_meta["id_num"].to_numpy(dtype=float)
    tgt_ords = tgt_meta["ord"].to_numpy(dtype=float)
    tgt_pos = tgt_meta["norm_pos"].to_numpy(dtype=float)

    for i in range(n_tgt):
        vol = tgt_vols[i]
        if vol in vol_stats:
            feats[i, 0] = vol_stats[vol][0]
            feats[i, 1] = vol_stats[vol][1]

        key = (tgt_venues[i], int(tgt_years[i]))
        if key in vy_index and np.isfinite(tgt_ids[i]):
            f_ids, f_res, f_wres = vy_index[key]
            dist = np.abs(f_ids - tgt_ids[i])
            for col_r, col_w, win, prior in ((2, 4, 3.0, 2.0), (3, -1, 8.0, 3.0)):
                m = (dist > 0) & (dist <= win)
                if np.any(m):
                    w = 1.0 / dist[m]
                    w_sum = float(w.sum())
                    feats[i, col_r] = float(np.dot(w, f_res[m]) / (w_sum + prior))
                    if col_w >= 0:
                        feats[i, col_w] = float(np.dot(w, f_wres[m]) / (w_sum + prior))

        if vol in vol_ord_index and np.isfinite(tgt_ords[i]):
            f_ords, f_res = vol_ord_index[vol]
            dist = np.abs(f_ords - tgt_ords[i])
            m = (dist > 0) & (dist <= 3.0)
            if np.any(m):
                w = 1.0 / dist[m]
                feats[i, 5] = float(np.dot(w, f_res[m]) / (float(w.sum()) + 2.0))

        feats[i, 6] = tgt_pos[i]

    return feats


def build_h1_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    oof_gain: np.ndarray,
    oof_prob: np.ndarray,
):
    tr_meta = _extract_meta(train)
    te_meta = _extract_meta(test)
    y_gain = (train["Label"].to_numpy(dtype=float) - 1.0) / 4.0
    y_worth = (train["Label"].to_numpy(dtype=int) > 1).astype(float)
    res_gain = y_gain - oof_gain
    res_worth = y_worth - oof_prob

    oof_feats = np.zeros((len(train), 7), dtype=float)
    test_feats_folds = np.zeros((5, len(test), 7), dtype=float)

    for fold in range(1, 6):
        val_mask = folds == fold
        val_titles = set(tr_meta.loc[val_mask, "title_norm"]) - {""}
        val_dois = set(tr_meta.loc[val_mask, "doi_norm"]) - {""}
        fit_mask = (
            (~val_mask)
            & (~tr_meta["title_norm"].isin(val_titles))
            & (~tr_meta["doi_norm"].isin(val_dois))
        )
        fit_idx = np.flatnonzero(fit_mask)
        fit_sub = tr_meta.iloc[fit_idx].reset_index(drop=True)
        val_sub = tr_meta.loc[val_mask].reset_index(drop=True)
        oof_feats[val_mask] = _compute_features_for_target(
            fit_sub, res_gain[fit_idx], res_worth[fit_idx], val_sub
        )
        test_feats_folds[fold - 1] = _compute_features_for_target(
            fit_sub, res_gain[fit_idx], res_worth[fit_idx], te_meta
        )

    test_feats = test_feats_folds.mean(axis=0)

    # Nested Ridge stacking inside each outer fold (predicting residual gain & worth)
    title_groups = tr_meta["title_norm"].where(tr_meta["title_norm"].ne(""), train["id"]).to_numpy()
    doi_norm = tr_meta["doi_norm"].to_numpy()
    oof_ridge_g = np.zeros(len(train), dtype=float)
    oof_ridge_w = np.zeros(len(train), dtype=float)
    test_ridge_g_folds = []
    test_ridge_w_folds = []

    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SAMPLE_SEED + fold)
        for tr_pos, va_pos in splitter.split(rows, y_worth[rows], groups=title_groups[rows]):
            va_idx = rows[va_pos]
            va_dois = set(doi_norm[va_idx]) - {""}
            tr_idx = rows[tr_pos]
            tr_idx = tr_idx[~np.isin(doi_norm[tr_idx], list(va_dois))]
            mg = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
            mw = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
            mg.fit(oof_feats[tr_idx], res_gain[tr_idx])
            mw.fit(oof_feats[tr_idx], res_worth[tr_idx])
            oof_ridge_g[va_idx] = mg.predict(oof_feats[va_idx])
            oof_ridge_w[va_idx] = mw.predict(oof_feats[va_idx])

        mg_all = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(oof_feats[rows], res_gain[rows])
        mw_all = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(oof_feats[rows], res_worth[rows])
        test_ridge_g_folds.append(mg_all.predict(test_feats))
        test_ridge_w_folds.append(mw_all.predict(test_feats))

    return (
        oof_feats,
        test_feats,
        oof_ridge_g,
        np.mean(test_ridge_g_folds, axis=0),
        oof_ridge_w,
        np.mean(test_ridge_w_folds, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof-archive",
        type=Path,
        default=ROOT / "aligned_specter_hybrid_oof_results.zip",
    )
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/h1_proceedings_probe",
    )
    parser.add_argument("--export-method", type=str, default=None)
    parser.add_argument(
        "--export-output",
        type=Path,
        default=ROOT / "submissions/candidates/specter2_hybrid_h1_top358.csv",
    )
    args = parser.parse_args()

    train_path, test_path = ROOT / "data/train.csv", ROOT / "data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)

    folds, oof_g, oof_p, test_g, test_p = load_hybrid_archive(
        args.oof_archive, train_path, test_path, train, test
    )
    oof_f, test_f, oof_rg, test_rg, oof_rw, test_rw = build_h1_predictions(
        train, test, folds, oof_g, oof_p
    )

    oof_gr, oof_pr = fold_rank(oof_g, folds), fold_rank(oof_p, folds)
    test_gr, test_pr = pct_rank(test_g), pct_rank(test_p)
    sel_ww_oof = 0.85 * oof_gr + 0.15 * oof_pr
    sel_ww_test = 0.85 * test_gr + 0.15 * test_pr

    # Direct additive adjustment (vol_shrunk_res + id_nbr_w3_res)
    direct_oof = 0.5 * oof_f[:, 0] + 0.5 * oof_f[:, 2]
    direct_test = 0.5 * test_f[:, 0] + 0.5 * test_f[:, 2]

    oof_methods = {
        "hybrid_base": (oof_g, oof_g),
        "hybrid_ww_85_15": (sel_ww_oof, oof_g),
        "h1_direct_on_base": (oof_g + direct_oof, oof_g + direct_oof),
        "h1_ridge_on_base": (oof_g + oof_rg, oof_g + oof_rg),
        "h1_direct_on_ww": (sel_ww_oof + direct_oof, oof_g + direct_oof),
        "h1_ridge_on_ww": (
            0.85 * fold_rank(oof_g + oof_rg, folds) + 0.15 * fold_rank(oof_p + oof_rw, folds),
            oof_g + oof_rg,
        ),
    }
    test_methods = {
        "hybrid_base": (test_g, test_g),
        "hybrid_ww_85_15": (sel_ww_test, test_g),
        "h1_direct_on_base": (test_g + direct_test, test_g + direct_test),
        "h1_ridge_on_base": (test_g + test_rg, test_g + test_rg),
        "h1_direct_on_ww": (sel_ww_test + direct_test, test_g + direct_test),
        "h1_ridge_on_ww": (
            0.85 * pct_rank(test_g + test_rg) + 0.15 * pct_rank(test_p + test_rw),
            test_g + test_rg,
        ),
    }

    table = evaluate_methods(train, test, folds, oof_methods, args.draws, args.seed)
    summary = summarize(table, reference="hybrid_ww_85_15")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    pd.set_option("display.width", 220)
    for scope, part in summary.groupby("scope", sort=False):
        print(f"\n== {scope} (top {TOP_K}, seed={args.seed}, ref=hybrid_ww_85_15) ==")
        print(
            part.drop(columns="scope")
            .sort_values("score", ascending=False)
            .round(5)
            .to_string(index=False)
        )
    print(f"\nSaved {args.output_dir / 'summary.csv'}")

    if args.export_method:
        if args.export_method not in test_methods:
            raise SystemExit(f"Unknown --export-method {args.export_method}; choose from {sorted(test_methods)}")
        sel, ord_ = test_methods[args.export_method]
        priority = build_priority(sel, ord_, test["id"].to_numpy(dtype=str), TOP_K)
        out_path = args.export_output if args.export_output.is_absolute() else ROOT / args.export_output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test["id"], "priority": priority}).to_csv(out_path, index=False)
        rows = validate_submission(out_path, test_path)
        print(f"EXPORTED & VALIDATED: {out_path} ({rows} rows, {int(np.count_nonzero(priority))} selected)")


if __name__ == "__main__":
    main()
