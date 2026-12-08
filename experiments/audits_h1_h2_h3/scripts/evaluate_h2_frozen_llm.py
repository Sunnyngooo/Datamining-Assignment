"""Evaluate H2 (Frozen LLM World-Knowledge: Qwen3-Embedding-4B + optional zero-shot genre logits)
on the aligned 5-fold CV and 500 paired venue-matched cohorts (CPU-only).

Strict leak control: PCA, StandardScaler, RidgeCV, and LogisticRegression are fit ONLY
on outer-train (excluding validation fold, matching normalized titles, and matching DOIs).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.audits_h1_h2_h3.scripts.audit_a1_a5 import _normalize_doi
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


def load_h2_features(npz_path: Path, train: pd.DataFrame, test: pd.DataFrame):
    data = np.load(npz_path, allow_pickle=True)
    ids = pd.Series(data["ids"].astype(str))
    id_to_pos = {paper_id: idx for idx, paper_id in enumerate(ids)}

    def _align_arr(arr: np.ndarray, target_ids: pd.Series) -> np.ndarray:
        missing = [pid for pid in target_ids if pid not in id_to_pos]
        if missing:
            raise ValueError(f"H2 feature file missing {len(missing)} IDs; examples={missing[:5]}")
        return arr[[id_to_pos[pid] for pid in target_ids]].astype(np.float32)

    qwen_emb = data["qwen_emb"]
    tr_emb = _align_arr(qwen_emb, train["id"])
    te_emb = _align_arr(qwen_emb, test["id"])

    tr_genre = te_genre = None
    genre_names: list[str] = []
    if "genre_logits" in data and data["genre_logits"].size > 0:
        tr_genre = _align_arr(data["genre_logits"], train["id"])
        te_genre = _align_arr(data["genre_logits"], test["id"])
        genre_names = [str(x) for x in data["genre_names"]] if "genre_names" in data else []
    return tr_emb, te_emb, tr_genre, te_genre, genre_names


def fit_h2_oof(
    train: pd.DataFrame,
    folds: np.ndarray,
    tr_emb: np.ndarray,
    te_emb: np.ndarray,
    tr_genre: np.ndarray | None,
    te_genre: np.ndarray | None,
    oof_sp_gain: np.ndarray,
    test_sp_gain: np.ndarray,
    pca_dim: int = 256,
):
    y_gain = (train["Label"].to_numpy(dtype=float) - 1.0) / 4.0
    y_worth = (train["Label"].to_numpy(dtype=int) > 1).astype(int)
    title_norm = normalize_title(train["title"]).to_numpy()
    doi_norm = _normalize_doi(train["doi"]).to_numpy()

    oof_emb_gain = np.zeros(len(train), dtype=float)
    oof_emb_worth = np.zeros(len(train), dtype=float)
    te_emb_gain_folds = []
    te_emb_worth_folds = []

    oof_genre_gain = np.zeros(len(train), dtype=float) if tr_genre is not None else None
    oof_genre_worth = np.zeros(len(train), dtype=float) if tr_genre is not None else None
    te_genre_gain_folds = []
    te_genre_worth_folds = []

    alphas = np.logspace(-1, 4, 21)

    for fold in range(1, 6):
        val_mask = folds == fold
        val_titles = set(title_norm[val_mask]) - {""}
        val_dois = set(doi_norm[val_mask]) - {""}
        fit_mask = (
            (~val_mask)
            & (~np.isin(title_norm, list(val_titles)))
            & (~np.isin(doi_norm, list(val_dois)))
        )
        n_comp = min(pca_dim, int(fit_mask.sum()) - 1, tr_emb.shape[1])

        pipe_g = make_pipeline(
            PCA(n_components=n_comp, random_state=SAMPLE_SEED),
            RidgeCV(alphas=alphas),
        )
        pipe_w = make_pipeline(
            PCA(n_components=n_comp, random_state=SAMPLE_SEED),
            StandardScaler(),
            LogisticRegression(C=0.25, max_iter=1000, random_state=SAMPLE_SEED),
        )
        pipe_g.fit(tr_emb[fit_mask], y_gain[fit_mask])
        pipe_w.fit(tr_emb[fit_mask], y_worth[fit_mask])
        oof_emb_gain[val_mask] = pipe_g.predict(tr_emb[val_mask])
        oof_emb_worth[val_mask] = pipe_w.predict_proba(tr_emb[val_mask])[:, 1]
        te_emb_gain_folds.append(pipe_g.predict(te_emb))
        te_emb_worth_folds.append(pipe_w.predict_proba(te_emb)[:, 1])

        if tr_genre is not None and te_genre is not None:
            X_tr_g = np.column_stack([oof_sp_gain, tr_genre])
            X_te_g = np.column_stack([test_sp_gain, te_genre])
            gm_g = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
            gm_w = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.25, max_iter=1000, random_state=SAMPLE_SEED),
            )
            gm_g.fit(X_tr_g[fit_mask], y_gain[fit_mask])
            gm_w.fit(X_tr_g[fit_mask], y_worth[fit_mask])
            oof_genre_gain[val_mask] = gm_g.predict(X_tr_g[val_mask])
            oof_genre_worth[val_mask] = gm_w.predict_proba(X_tr_g[val_mask])[:, 1]
            te_genre_gain_folds.append(gm_g.predict(X_te_g))
            te_genre_worth_folds.append(gm_w.predict_proba(X_te_g)[:, 1])

    return (
        oof_emb_gain,
        np.mean(te_emb_gain_folds, axis=0),
        oof_emb_worth,
        np.mean(te_emb_worth_folds, axis=0),
        oof_genre_gain,
        np.mean(te_genre_gain_folds, axis=0) if te_genre_gain_folds else None,
        oof_genre_worth,
        np.mean(te_genre_worth_folds, axis=0) if te_genre_worth_folds else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--h2-features",
        type=Path,
        default=ROOT / "h2_frozen_llm_features.npz",
        help="Path to h2_frozen_llm_features.npz downloaded from Kaggle.",
    )
    parser.add_argument(
        "--oof-archive",
        type=Path,
        default=ROOT / "aligned_specter_oof_results.zip",
        help="Base SPECTER2 OOF ZIP (default: clean baseline 0.66859).",
    )
    parser.add_argument("--pca-dim", type=int, default=256)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/h2_frozen_llm_eval",
    )
    parser.add_argument("--export-method", type=str, default=None)
    parser.add_argument(
        "--export-output",
        type=Path,
        default=ROOT / "submissions/candidates/specter2_h2_frozen_llm_top358.csv",
    )
    args = parser.parse_args()

    train_path, test_path = ROOT / "data/train.csv", ROOT / "data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)

    folds, sp_g, sp_p, te_sp_g, te_sp_p = load_hybrid_archive(
        args.oof_archive, train_path, test_path, train, test
    )
    tr_emb, te_emb, tr_genre, te_genre, genre_names = load_h2_features(
        args.h2_features, train, test
    )
    print(f"Loaded H2 embeddings: shape={tr_emb.shape} | genre_logits={None if tr_genre is None else tr_genre.shape}")

    (
        oof_eg, te_eg, oof_ew, te_ew,
        oof_gg, te_gg, oof_gw, te_gw,
    ) = fit_h2_oof(train, folds, tr_emb, te_emb, tr_genre, te_genre, sp_g, te_sp_g, args.pca_dim)

    # Diagnostic checks (Kill criteria)
    cl_mask = train["venue"].isin(["cav", "lics"]).to_numpy()
    y_worth = (train["Label"].to_numpy(int) > 1).astype(int)
    rho = float(spearmanr(sp_g[cl_mask], oof_eg[cl_mask]).statistic)
    auc_sp = float(roc_auc_score(y_worth[cl_mask], sp_g[cl_mask]))
    auc_emb = float(roc_auc_score(y_worth[cl_mask], oof_eg[cl_mask]))
    print(f"\n[H2 Diagnostics in CAV U LICS]")
    print(f"  Spearman(SPECTER2, H2_emb): {rho:.4f} (target < 0.97)")
    print(f"  AUC(Label > 1): SPECTER2 = {auc_sp:.4f} | H2_emb = {auc_emb:.4f}")
    if oof_gw is not None:
        auc_genre = float(roc_auc_score(y_worth[cl_mask], oof_gw[cl_mask]))
        print(f"  AUC(Label > 1): SPECTER2 + Genre = {auc_genre:.4f} (lift = {auc_genre - auc_sp:+.4f}, target >= +0.01)")
        if genre_names:
            for j, name in enumerate(genre_names):
                a_j = float(roc_auc_score(y_worth[cl_mask], tr_genre[cl_mask, j]))
                print(f"    genre[{name}]: univariate CAV U LICS AUC = {a_j:.4f}")

    sp_gr, sp_pr = fold_rank(sp_g, folds), fold_rank(sp_p, folds)
    eg_r, ew_r = fold_rank(oof_eg, folds), fold_rank(oof_ew, folds)
    te_sp_gr, te_sp_pr = pct_rank(te_sp_g), pct_rank(te_sp_p)
    te_eg_r, te_ew_r = pct_rank(te_eg), pct_rank(te_ew)

    oof_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "specter_base": (sp_g, sp_g),
        "h2_emb_standalone": (oof_eg, oof_eg),
        "blend_sp90_h2emb10": (0.90 * sp_gr + 0.10 * eg_r, 0.90 * sp_gr + 0.10 * eg_r),
        "blend_sp85_h2emb15": (0.85 * sp_gr + 0.15 * eg_r, 0.85 * sp_gr + 0.15 * eg_r),
        "blend_sp80_h2emb20": (0.80 * sp_gr + 0.20 * eg_r, 0.80 * sp_gr + 0.20 * eg_r),
        "sel_sp85_h2emb15_ord_sp": (0.85 * sp_gr + 0.15 * eg_r, sp_g),
        "sel_sp80_h2worth10_spworth10_ord_sp": (
            0.80 * sp_gr + 0.10 * sp_pr + 0.10 * ew_r,
            0.90 * sp_gr + 0.10 * eg_r,
        ),
    }
    test_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "specter_base": (te_sp_g, te_sp_g),
        "h2_emb_standalone": (te_eg, te_eg),
        "blend_sp90_h2emb10": (0.90 * te_sp_gr + 0.10 * te_eg_r, 0.90 * te_sp_gr + 0.10 * te_eg_r),
        "blend_sp85_h2emb15": (0.85 * te_sp_gr + 0.15 * te_eg_r, 0.85 * te_sp_gr + 0.15 * te_eg_r),
        "blend_sp80_h2emb20": (0.80 * te_sp_gr + 0.20 * te_eg_r, 0.80 * te_sp_gr + 0.20 * te_eg_r),
        "sel_sp85_h2emb15_ord_sp": (0.85 * te_sp_gr + 0.15 * te_eg_r, te_sp_g),
        "sel_sp80_h2worth10_spworth10_ord_sp": (
            0.80 * te_sp_gr + 0.10 * te_sp_pr + 0.10 * te_ew_r,
            0.90 * te_sp_gr + 0.10 * te_eg_r,
        ),
    }

    if oof_gg is not None and te_gg is not None and oof_gw is not None and te_gw is not None:
        gg_r, gw_r = fold_rank(oof_gg, folds), fold_rank(oof_gw, folds)
        te_gg_r, te_gw_r = pct_rank(te_gg), pct_rank(te_gw)
        oof_methods["h2_genre_stack"] = (oof_gg, oof_gg)
        test_methods["h2_genre_stack"] = (te_gg, te_gg)
        oof_methods["blend_sp85_h2emb10_genre5"] = (
            0.85 * sp_gr + 0.10 * eg_r + 0.05 * gw_r,
            0.90 * sp_gr + 0.10 * eg_r,
        )
        test_methods["blend_sp85_h2emb10_genre5"] = (
            0.85 * te_sp_gr + 0.10 * te_eg_r + 0.05 * te_gw_r,
            0.90 * te_sp_gr + 0.10 * te_eg_r,
        )

    table = evaluate_methods(train, test, folds, oof_methods, args.draws, args.seed)
    summary = summarize(table, reference="specter_base")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    pd.set_option("display.width", 220)
    for scope, part in summary.groupby("scope", sort=False):
        print(f"\n== {scope} (top {TOP_K}, seed={args.seed}, ref=specter_base) ==")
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
