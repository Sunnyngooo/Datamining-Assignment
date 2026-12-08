"""Evaluate SPECTER2 Hybrid OOF with auxiliary signals (worthwhile head, upper-tail
rerank, reliability-shrunk venue x year calibration, and optional BGE/lexical archive)
on paired venue-matched and unstratified 596-paper cohorts (graded on two 298-paper halves).

No GPU or PyTorch required. All auxiliary models are fit strictly inside nested grouped
splits (excluding matching normalized titles and DOIs) to prevent leakage.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score

SAMPLE_SEED = 42
TOP_K = 358
RERANK_WEIGHT = 0.15
VY_PRIOR_N = 30.0
VY_STEP = 0.5


def _align(frame: pd.DataFrame, ids: pd.Series | np.ndarray) -> pd.DataFrame:
    if frame["id"].duplicated().any() or set(frame["id"]) != set(ids):
        raise ValueError("Prediction IDs differ from input IDs.")
    return frame.set_index("id").loc[ids].reset_index()


def _find_member(archive: ZipFile, suffix: str) -> str:
    matches = [n for n in archive.namelist() if n == suffix or n.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 member ending with {suffix!r} in {archive.filename}; found {matches}.")
    return matches[0]


def _normalize_doi(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    )


def _verify_hash(path: Path, expected: str) -> None:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected and sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ValueError(f"Input differs from archived training run: {path}")


def load_hybrid_archive(archive_path: Path, train_path: Path, test_path: Path, train: pd.DataFrame, test: pd.DataFrame):
    with ZipFile(archive_path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        for path in (train_path, test_path):
            _verify_hash(path, manifest["data_sha256"][path.name])
        oof = _align(pd.read_csv(BytesIO(zf.read("oof_title_multiseed.csv")), dtype={"id": str}), train["id"])
        test_raw = _align(pd.read_csv(BytesIO(zf.read("test_raw_title_multiseed.csv")), dtype={"id": str}), test["id"])
    np.testing.assert_array_equal(oof["Label"].to_numpy(), train["Label"].to_numpy())
    folds = oof["fold"].to_numpy(dtype=int)
    oof_gain = oof["raw_gain"].to_numpy(dtype=float)
    oof_prob = oof["worthwhile_probability"].to_numpy(dtype=float)
    test_gain = test_raw["raw_gain"].to_numpy(dtype=float)
    test_prob = test_raw["worthwhile_probability"].to_numpy(dtype=float)
    if not all(np.isfinite(x).all() for x in (oof_gain, oof_prob, test_gain, test_prob)):
        raise ValueError("Hybrid archive contains non-finite predictions.")
    return folds, oof_gain, oof_prob, test_gain, test_prob


def load_bge_archive(bge_path: Path, train: pd.DataFrame, test: pd.DataFrame, expected_folds: np.ndarray):
    with ZipFile(bge_path) as zf:
        oof_member = _find_member(zf, "oof_predictions.csv")
        test_member = _find_member(zf, "test_raw_scores.csv")
        bge_oof = _align(pd.read_csv(BytesIO(zf.read(oof_member)), dtype={"id": str}), train["id"])
        bge_test = _align(pd.read_csv(BytesIO(zf.read(test_member)), dtype={"id": str}), test["id"])
    np.testing.assert_array_equal(bge_oof["fold"].to_numpy(dtype=int), expected_folds)
    cols = ["mean_ensemble", "worthwhile_probability", "word_ridge", "char_ridge", "bge_title_ridge"]
    missing = [c for c in cols if c not in bge_oof.columns or c not in bge_test.columns]
    if missing:
        raise ValueError(f"BGE archive missing expected columns: {missing}")
    return (
        bge_oof[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float),
        bge_test[cols].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float),
    )


def fold_rank(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    ranked = np.empty_like(values, dtype=float)
    for fold in np.unique(folds):
        mask = folds == fold
        ranked[mask] = pd.Series(values[mask]).rank(pct=True, method="average").to_numpy()
    return ranked


def pct_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(pct=True, method="average").to_numpy()


def compute_venue_year_adjustment(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    oof_gain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reliability-shrunk venue x year residual adjustment fit strictly on outer-train."""
    labels = (train["Label"].to_numpy(dtype=float) - 1.0) / 4.0
    train_title = normalize_title(train["title"]).to_numpy()
    train_doi = _normalize_doi(train["doi"]).to_numpy()
    train_venue = train["venue"].astype(str).to_numpy()
    train_year = train["year"].fillna(-1).astype(int).to_numpy()
    test_venue = test["venue"].astype(str).to_numpy()
    test_year = test["year"].fillna(-1).astype(int).to_numpy()

    def _fit_delta_map(fit_idx: np.ndarray) -> dict[tuple[str, int], float]:
        residual = labels[fit_idx] - oof_gain[fit_idx]
        df_fit = pd.DataFrame({
            "venue": train_venue[fit_idx],
            "year": train_year[fit_idx],
            "res": residual,
        })
        venue_mean = df_fit.groupby("venue")["res"].mean().to_dict()
        delta_map: dict[tuple[str, int], float] = {}
        for (v, y), grp in df_fit.groupby(["venue", "year"]):
            n = len(grp)
            if n < 2:
                continue
            d = float(grp["res"].mean() - venue_mean[v])
            s2 = float(grp["res"].var(ddof=1) / n)
            shrink_n = n / (n + VY_PRIOR_N)
            shrink_rel = (d * d) / (d * d + max(s2, 1e-8))
            delta_map[(v, int(y))] = VY_STEP * shrink_n * shrink_rel * d
        return delta_map

    oof_adj = np.zeros(len(train), dtype=float)
    test_adj_folds = np.zeros((5, len(test)), dtype=float)
    for fold in range(1, 6):
        val_mask = folds == fold
        val_titles = set(train_title[val_mask]) - {""}
        val_dois = set(train_doi[val_mask]) - {""}
        fit_mask = (~val_mask) & (~np.isin(train_title, list(val_titles))) & (~np.isin(train_doi, list(val_dois)))
        delta_map = _fit_delta_map(np.flatnonzero(fit_mask))
        for idx in np.flatnonzero(val_mask):
            oof_adj[idx] = delta_map.get((train_venue[idx], int(train_year[idx])), 0.0)
        for j in range(len(test)):
            test_adj_folds[fold - 1, j] = delta_map.get((test_venue[j], int(test_year[j])), 0.0)

    return oof_adj, test_adj_folds.mean(axis=0)


def compute_upper_tail_delta(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    oof_gain: np.ndarray,
    oof_prob: np.ndarray,
    test_gain: np.ndarray,
    test_prob: np.ndarray,
    bge_oof: np.ndarray | None,
    bge_test: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Nested-CV P(Label >= 4) delta between full feature model and gain-only baseline."""
    y_high = (train["Label"].to_numpy(dtype=int) >= 4).astype(int)
    title_groups = normalize_title(train["title"]).where(
        normalize_title(train["title"]).ne(""), train["id"].astype(str)
    ).to_numpy()
    doi_norm = _normalize_doi(train["doi"]).to_numpy()

    def _prob_logit(p: np.ndarray) -> np.ndarray:
        c = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(c / (1.0 - c))

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    venue_train = enc.fit_transform(train[["venue"]].astype(str))
    venue_test = enc.transform(test[["venue"]].astype(str))
    year_train = train["year"].fillna(train["year"].median()).to_numpy(dtype=float)[:, None]
    year_test = test["year"].fillna(train["year"].median()).to_numpy(dtype=float)[:, None]

    base_train = oof_gain[:, None]
    base_test = test_gain[:, None]
    full_parts_train = [oof_gain[:, None], _prob_logit(oof_prob)[:, None], venue_train, year_train]
    full_parts_test = [test_gain[:, None], _prob_logit(test_prob)[:, None], venue_test, year_test]
    if bge_oof is not None and bge_test is not None:
        full_parts_train.append(bge_oof)
        full_parts_test.append(bge_test)
    full_train = np.hstack(full_parts_train)
    full_test = np.hstack(full_parts_test)

    oof_delta = np.zeros(len(train), dtype=float)
    test_deltas = []

    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SAMPLE_SEED + fold)
        for tr_pos, va_pos in splitter.split(rows, y_high[rows], groups=title_groups[rows]):
            va_idx = rows[va_pos]
            va_dois = set(doi_norm[va_idx]) - {""}
            tr_idx = rows[tr_pos]
            tr_idx = tr_idx[~np.isin(doi_norm[tr_idx], list(va_dois))]
            m_base = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))
            m_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))
            m_base.fit(base_train[tr_idx], y_high[tr_idx])
            m_full.fit(full_train[tr_idx], y_high[tr_idx])
            oof_delta[va_idx] = (
                m_full.predict_proba(full_train[va_idx])[:, 1]
                - m_base.predict_proba(base_train[va_idx])[:, 1]
            )
        m_base_all = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))
        m_full_all = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))
        m_base_all.fit(base_train[rows], y_high[rows])
        m_full_all.fit(full_train[rows], y_high[rows])
        test_deltas.append(
            m_full_all.predict_proba(full_test)[:, 1] - m_base_all.predict_proba(base_test)[:, 1]
        )

    return oof_delta, np.mean(test_deltas, axis=0)


def build_priority(select_score: np.ndarray, order_score: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    selected_idx = np.lexsort((ids, -select_score))[:k]
    ordered_within = selected_idx[np.lexsort((ids[selected_idx], -order_score[selected_idx]))]
    priority = np.zeros(len(ids), dtype=int)
    priority[ordered_within] = np.arange(k, 0, -1)
    return priority


def evaluate_methods(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    methods: dict[str, tuple[np.ndarray, np.ndarray]],
    draws: int,
    seed: int,
) -> pd.DataFrame:
    y = train["Label"].to_numpy(dtype=int)
    ids = train["id"].to_numpy(dtype=str)
    venues = test["venue"].value_counts().sort_index()
    pools = {v: np.flatnonzero(train["venue"].eq(v).to_numpy()) for v in venues.index}
    eligible = np.flatnonzero(train["venue"].isin(venues.index).to_numpy())
    rng = np.random.default_rng(seed)
    k = round(TOP_K / 596 * len(test))
    records = []

    for draw in range(draws):
        matched = np.concatenate(
            [rng.choice(pools[v], size=int(c), replace=False) for v, c in venues.items()]
        )
        random_cohort = rng.choice(eligible, size=len(test), replace=False)
        for scope, cohort in (("venue_matched", matched), ("unstratified", random_cohort)):
            halves = np.array_split(rng.permutation(len(cohort)), 2)
            for name, (sel, ord_) in methods.items():
                priority = build_priority(sel[cohort], ord_[cohort], ids[cohort], k)
                for half in halves:
                    m = compute_competition_score(y[cohort][half], priority[half], ids[cohort][half])
                    records.append({"scope": scope, "draw": draw, "fold": 0, "method": name, **m})

    for fold in range(1, 6):
        cohort = np.flatnonzero((folds == fold) & train["venue"].isin(venues.index).to_numpy())
        k_fold = round(TOP_K / 596 * len(cohort))
        for name, (sel, ord_) in methods.items():
            priority = build_priority(sel[cohort], ord_[cohort], ids[cohort], k_fold)
            m = compute_competition_score(y[cohort], priority, ids[cohort])
            records.append({"scope": "outer_fold_test_venues", "draw": fold, "fold": fold, "method": name, **m})

    return pd.DataFrame(records)


def summarize(table: pd.DataFrame, reference: str = "hybrid_base") -> pd.DataFrame:
    rows = []
    for scope, part in table.groupby("scope", sort=False):
        per_unit = part.groupby(["draw", "method"])["score"].mean().unstack("method")
        extra = part.groupby("method")[["relevance", "coverage"]].mean()
        for name in per_unit:
            delta = per_unit[name] - per_unit[reference]
            rows.append({
                "scope": scope,
                "method": name,
                "score": per_unit[name].mean(),
                "delta_vs_base": delta.mean(),
                "wins": int(delta.gt(0).sum()),
                "pairs": len(delta),
                "win_fraction": float(delta.gt(0).mean()),
                "q05_delta": float(delta.quantile(0.05)),
                "q95_delta": float(delta.quantile(0.95)),
                **extra.loc[name].to_dict(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hybrid-archive",
        type=Path,
        default=ROOT / "aligned_specter_hybrid_oof_results.zip",
    )
    parser.add_argument(
        "--bge-archive",
        type=Path,
        default=None,
        help="Optional path to priority_ensemble_results.zip.",
    )
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/hybrid_aux_eval",
    )
    parser.add_argument(
        "--export-method",
        type=str,
        default=None,
        help="Optional method name to export as a 596-row submission CSV.",
    )
    parser.add_argument(
        "--export-output",
        type=Path,
        default=ROOT / "submissions/candidates/specter2_hybrid_aux_top358.csv",
    )
    args = parser.parse_args()

    train_path, test_path = ROOT / "data/train.csv", ROOT / "data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)

    folds, oof_gain, oof_prob, test_gain, test_prob = load_hybrid_archive(
        args.hybrid_archive, train_path, test_path, train, test
    )
    bge_oof = bge_test = None
    if args.bge_archive is not None:
        if not args.bge_archive.is_file():
            parser.error(f"BGE archive not found: {args.bge_archive}")
        bge_oof, bge_test = load_bge_archive(args.bge_archive, train, test, folds)
        print(f"Loaded BGE archive: {args.bge_archive}")

    vy_oof, vy_test = compute_venue_year_adjustment(train, test, folds, oof_gain)
    ut_oof, ut_test = compute_upper_tail_delta(
        train, test, folds, oof_gain, oof_prob, test_gain, test_prob, bge_oof, bge_test
    )

    oof_gain_r = fold_rank(oof_gain, folds)
    oof_prob_r = fold_rank(oof_prob, folds)
    test_gain_r = pct_rank(test_gain)
    test_prob_r = pct_rank(test_prob)

    oof_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "hybrid_base": (oof_gain, oof_gain),
        "hybrid_plus_worthwhile_85_15": (0.85 * oof_gain_r + 0.15 * oof_prob_r, oof_gain),
        "hybrid_upper_tail_rerank": (oof_gain, oof_gain + RERANK_WEIGHT * ut_oof),
        "hybrid_venue_year_shrunk": (oof_gain + vy_oof, oof_gain + vy_oof),
        "hybrid_vy_plus_rerank": (oof_gain + vy_oof, oof_gain + vy_oof + RERANK_WEIGHT * ut_oof),
    }
    test_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "hybrid_base": (test_gain, test_gain),
        "hybrid_plus_worthwhile_85_15": (0.85 * test_gain_r + 0.15 * test_prob_r, test_gain),
        "hybrid_upper_tail_rerank": (test_gain, test_gain + RERANK_WEIGHT * ut_test),
        "hybrid_venue_year_shrunk": (test_gain + vy_test, test_gain + vy_test),
        "hybrid_vy_plus_rerank": (test_gain + vy_test, test_gain + vy_test + RERANK_WEIGHT * ut_test),
    }

    if bge_oof is not None and bge_test is not None:
        bge_oof_r = fold_rank(bge_oof[:, 0], folds)
        bge_test_r = pct_rank(bge_test[:, 0])
        for w_bge in (0.05, 0.10, 0.15):
            w_h = 1.0 - w_bge
            tag = f"hybrid{int(round(w_h * 100))}_bge{int(round(w_bge * 100))}"
            oof_blend = w_h * oof_gain_r + w_bge * bge_oof_r
            test_blend = w_h * test_gain_r + w_bge * bge_test_r
            oof_methods[f"{tag}_rank"] = (oof_blend, oof_blend)
            test_methods[f"{tag}_rank"] = (test_blend, test_blend)
        oof_bge10 = 0.90 * oof_gain_r + 0.10 * bge_oof_r
        test_bge10 = 0.90 * test_gain_r + 0.10 * bge_test_r
        oof_methods["hybrid90_bge10_rerank"] = (oof_bge10, oof_gain + RERANK_WEIGHT * ut_oof)
        test_methods["hybrid90_bge10_rerank"] = (test_bge10, test_gain + RERANK_WEIGHT * ut_test)
        oof_methods["hybrid90_bge10_vy_rerank"] = (
            oof_bge10 + vy_oof,
            oof_gain + vy_oof + RERANK_WEIGHT * ut_oof,
        )
        test_methods["hybrid90_bge10_vy_rerank"] = (
            test_bge10 + vy_test,
            test_gain + vy_test + RERANK_WEIGHT * ut_test,
        )

    table = evaluate_methods(train, test, folds, oof_methods, args.draws, args.seed)
    summary = summarize(table, reference="hybrid_base")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    pd.set_option("display.width", 220)
    for scope, part in summary.groupby("scope", sort=False):
        print(f"\n== {scope} (top {TOP_K}, seed={args.seed}) ==")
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
