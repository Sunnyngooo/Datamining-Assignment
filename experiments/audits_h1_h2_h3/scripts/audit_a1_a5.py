"""Run diagnostic audits A1-A5 (and H1 sequence-structure probe) on existing OOF predictions.

Runs locally on CPU in ~10-20 seconds with zero model training.
Saves a structured report to `experiments/audits_h1_h2_h3/results/audits_a1_a5/report.json` and prints
human-readable tables with Go/Kill indicators.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.data import load_input
from src.data.text import normalize_title

DOI_PREFIX_RE = re.compile(r"10\.\d{4,9}")
TRAILING_INT_RE = re.compile(r"(\d+)$")


def _normalize_doi(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    )


def parse_doi_parts(doi_val: object) -> tuple[str, str, float]:
    """Return (publisher_prefix, volume_token, in_volume_ordinal)."""
    text = str(doi_val or "").strip().lower()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    m = DOI_PREFIX_RE.search(text)
    if not m:
        pub = "s2" if "semanticscholar" in text else "none"
        return pub, "", np.nan
    pub = m.group(0)
    suffix = text[m.end():].lstrip("/")
    if not suffix:
        return pub, "", np.nan

    # Common academic DOI patterns:
    # 10.1007/978-3-030-25543-5_23  -> vol=978-3-030-25543-5, ord=23
    # 10.24963/kr.2020/66           -> vol=kr.2020, ord=66
    # 10.1109/lics.2017.8005082     -> vol=lics.2017, ord=8005082
    # 10.1145/3373718.3394761       -> vol=3373718, ord=3394761
    for sep in ("_", "/", "."):
        if sep in suffix:
            head, tail = suffix.rsplit(sep, 1)
            tm = TRAILING_INT_RE.search(tail)
            if tm and head:
                return pub, f"{pub}/{head}", float(tm.group(1))
    return pub, f"{pub}/{suffix}", np.nan


def load_oof(archive_path: Path, train: pd.DataFrame) -> pd.DataFrame:
    with ZipFile(archive_path) as zf:
        oof = pd.read_csv(BytesIO(zf.read("oof_title_multiseed.csv")), dtype={"id": str})
    oof = oof.set_index("id").loc[train["id"]].reset_index()
    np.testing.assert_array_equal(oof["Label"].to_numpy(), train["Label"].to_numpy())
    return oof


def load_abstract_matches(bundle_candidates: list[Path]) -> pd.DataFrame | None:
    for path in bundle_candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
        with ZipFile(path) as zf:
            matches = [n for n in zf.namelist() if n.endswith("abstract_matches.csv")]
            if matches:
                return pd.read_csv(BytesIO(zf.read(matches[0])), dtype={"id": str}, keep_default_na=False)
    return None


def one_way_icc(groups: np.ndarray, values: np.ndarray) -> tuple[float, int]:
    """One-way random-effects ICC(1,1) for unbalanced groups with size >= 2."""
    df = pd.DataFrame({"g": groups, "v": values}).dropna()
    counts = df["g"].value_counts()
    valid = counts[counts >= 2].index
    df = df[df["g"].isin(valid)]
    k = len(valid)
    n_total = len(df)
    if k < 2 or n_total <= k:
        return float("nan"), 0
    grand_mean = df["v"].mean()
    grp = df.groupby("g")["v"]
    means = grp.mean()
    sizes = grp.size()
    ssb = float((sizes * (means - grand_mean) ** 2).sum())
    ssw = float(df.groupby("g")["v"].apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    msb = ssb / (k - 1)
    msw = ssw / (n_total - k)
    n0 = (n_total - float((sizes ** 2).sum()) / n_total) / (k - 1)
    denom = msb + (n0 - 1.0) * msw
    icc = (msb - msw) / denom if denom > 0 else 0.0
    return float(icc), int(k)


def audit_a1(train: pd.DataFrame, oof: pd.DataFrame, test_venues: set[str]) -> dict:
    print("\n" + "=" * 72)
    print("A1. ANATOMY OF MISSES & PAIRWISE AUCs (CAV U LICS)")
    print("=" * 72)
    tv_mask = train["venue"].isin(test_venues).to_numpy()
    tv_idx = np.flatnonzero(tv_mask)
    scores = oof["raw_gain"].to_numpy(dtype=float)
    labels = train["Label"].to_numpy(dtype=int)

    # Top-60% cutoff on all test-venue OOF rows
    k = round(358 / 596 * len(tv_idx))
    order = tv_idx[np.argsort(-scores[tv_idx])]
    selected = np.zeros(len(train), dtype=bool)
    selected[order[:k]] = True

    cl_mask = train["venue"].isin({"cav", "lics"}).to_numpy()
    cl_pos = cl_mask & (labels > 1)
    cl_missed_pos = cl_pos & (~selected)

    base_l2_share = float((labels[cl_pos] == 2).mean())
    missed_counts = pd.Series(labels[cl_missed_pos]).value_counts().sort_index()
    missed_shares = (missed_counts / max(int(cl_missed_pos.sum()), 1)).to_dict()
    missed_l2_share = float(missed_shares.get(2, 0.0))

    def pair_auc(pos_labels: set[int]) -> float:
        m = cl_mask & np.isin(labels, [1, *pos_labels])
        y = (labels[m] > 1).astype(int)
        return float(roc_auc_score(y, scores[m]))

    aucs = {
        "1_vs_2": pair_auc({2}),
        "1_vs_3": pair_auc({3}),
        "1_vs_45": pair_auc({4, 5}),
        "1_vs_all_pos": pair_auc({2, 3, 4, 5}),
    }
    print(f"CAV U LICS positives: {int(cl_pos.sum())} | Missed outside top-60%: {int(cl_missed_pos.sum())}")
    print(f"Base rate of Label 2 among CAV U LICS positives: {base_l2_share:.3f}")
    print("Missed positives breakdown by Label:", {int(lbl): f"{int(cnt)} ({missed_shares[lbl]:.1%})" for lbl, cnt in missed_counts.items()})
    print("Pairwise ROC-AUC inside CAV U LICS:")
    for name, val in aucs.items():
        print(f"  AUC({name:12s}) = {val:.4f}")
    noise_wall = missed_l2_share >= 0.55 and aucs["1_vs_45"] >= 0.85 and aucs["1_vs_2"] <= 0.62
    print(f"--> Verdict A1: {'RATER NOISE WALL at 1v2 cut (stop tuning selection)' if noise_wall else 'Not purely 1v2 noise wall (some headroom remains)'}")
    return {
        "cav_lics_positives": int(cl_pos.sum()),
        "cav_lics_missed_positives": int(cl_missed_pos.sum()),
        "base_label2_share": base_l2_share,
        "missed_label_shares": {str(int(k)): float(v) for k, v in missed_shares.items()},
        "aucs": aucs,
        "noise_wall_triggered": noise_wall,
    }


def audit_a2(train: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("A2. TEST-RETEST CONSISTENCY FROM DUPLICATES & NEAR-DUPLICATES")
    print("=" * 72)
    labels = train["Label"].to_numpy(dtype=int)
    norm_t = normalize_title(train["title"]).to_numpy()
    norm_d = _normalize_doi(train["doi"]).to_numpy()
    venues = train["venue"].astype(str).to_numpy()

    pairs: set[tuple[int, int]] = set()
    # Exact normalized title or DOI duplicates
    for arr in (norm_t, norm_d):
        by_val: dict[str, list[int]] = {}
        for i, v in enumerate(arr):
            if v:
                by_val.setdefault(v, []).append(i)
        for idxs in by_val.values():
            if len(idxs) >= 2:
                for a_i in range(len(idxs)):
                    for b_i in range(a_i + 1, len(idxs)):
                        pairs.add((min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i])))

    # Near-duplicates within same venue (TF-IDF word+char cosine >= 0.95)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    X = vec.fit_transform(train["title"].fillna("").astype(str))
    for v in np.unique(venues):
        idx = np.flatnonzero(venues == v)
        sim = (X[idx] @ X[idx].T).toarray()
        ii, jj = np.where(np.triu(sim, k=1) >= 0.95)
        for a, b in zip(ii, jj):
            pairs.add((int(idx[a]), int(idx[b])))

    pair_list = sorted(pairs)
    if not pair_list:
        print("No duplicate or near-duplicate pairs found.")
        return {"pair_count": 0}

    y1 = np.array([labels[i] for i, _ in pair_list], dtype=float)
    y2 = np.array([labels[j] for _, j in pair_list], dtype=float)
    diffs = np.abs(y1 - y2)
    share_diff1 = float((diffs >= 1).mean())
    share_diff2 = float((diffs >= 2).mean())
    # Symmetrize pairs for QWK
    qwk = float(cohen_kappa_score(np.concatenate([y1, y2]).astype(int), np.concatenate([y2, y1]).astype(int), weights="quadratic"))
    # ICC(1,1) across pairs
    grp_ids = np.repeat(np.arange(len(pair_list)), 2)
    vals = np.empty(2 * len(pair_list), dtype=float)
    vals[0::2] = y1
    vals[1::2] = y2
    icc, _ = one_way_icc(grp_ids, vals)

    print(f"Found {len(pair_list)} duplicate / near-duplicate (cos >= 0.95) pairs")
    print(f"  Share differing by >= 1 grade: {share_diff1:.1%}")
    print(f"  Share differing by >= 2 grades: {share_diff2:.1%}")
    print(f"  Quadratic Weighted Kappa (QWK): {qwk:.4f}")
    print(f"  Test-retest ICC(1,1):           {icc:.4f}")
    if len(pair_list) < 15:
        print("  (Note: small pair count -> treat ICC/QWK as directional, not exact.)")
    return {
        "pair_count": len(pair_list),
        "share_diff_ge_1": share_diff1,
        "share_diff_ge_2": share_diff2,
        "qwk": qwk,
        "icc": icc,
    }


def _lag_autocorr(groups: list[np.ndarray], lag: int) -> float:
    xs, ys = [], []
    for arr in groups:
        if len(arr) > lag:
            xs.append(arr[:-lag])
            ys.append(arr[lag:])
    if not xs:
        return float("nan")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def audit_a3(train: pd.DataFrame, oof: pd.DataFrame, shuffles: int = 1000) -> dict:
    print("\n" + "=" * 72)
    print("A3 / H1 PROBE. PROCEEDINGS SEQUENCE STRUCTURE (DOI VOLUME/ORDINAL & ID)")
    print("=" * 72)
    parsed = [parse_doi_parts(d) for d in train["doi"]]
    df = train[["id", "venue", "year", "Label"]].copy()
    df["id_num"] = pd.to_numeric(df["id"], errors="coerce")
    df["pub"] = [p[0] for p in parsed]
    df["vol"] = [p[1] for p in parsed]
    df["ord"] = [p[2] for p in parsed]
    df["residual"] = (df["Label"].to_numpy(float) - 1.0) / 4.0 - oof["raw_gain"].to_numpy(float)

    cl = df[df["venue"].isin(["cav", "lics"])].copy()
    has_ord = cl["ord"].notna()
    print(f"CAV U LICS rows: {len(cl)} | Parsed DOI volume+ordinal: {int(has_ord.sum())} ({has_ord.mean():.1%})")

    # 1. Volume residual ICC and ordinal-decile residual ICC
    cl_ord = cl[has_ord].copy()
    vol_icc, n_vols = one_way_icc(cl_ord["vol"].to_numpy(), cl_ord["residual"].to_numpy())
    cl_ord["decile"] = cl_ord.groupby("vol")["ord"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=min(10, len(s)), labels=False) if len(s) >= 4 else np.nan
    )
    dec_icc, n_dec = one_way_icc(cl_ord["decile"].to_numpy(), cl_ord["residual"].to_numpy())
    print(f"  Volume residual ICC (n_vols={n_vols}):        {vol_icc:.4f}")
    print(f"  Ordinal-decile residual ICC (n_dec={n_dec}):  {dec_icc:.4f}")

    # 2. Lag 1..5 autocorrelation within (venue, year, volume) sorted by DOI ordinal
    rng = np.random.default_rng(42)
    vol_groups = [
        g.sort_values("ord")["residual"].to_numpy()
        for _, g in cl_ord.groupby(["venue", "year", "vol"])
        if len(g) >= 2
    ]
    id_groups = [
        g.sort_values("id_num")["residual"].to_numpy()
        for _, g in cl.dropna(subset=["id_num"]).groupby(["venue", "year"])
        if len(g) >= 2
    ]

    results = {"vol_icc": vol_icc, "decile_icc": dec_icc, "doi_ord_lags": {}, "id_order_lags": {}}
    for label_name, seq_groups, store_key in (
        ("DOI ordinal within (venue, year, vol)", vol_groups, "doi_ord_lags"),
        ("Numeric ID within (venue, year)", id_groups, "id_order_lags"),
    ):
        print(f"  Lag autocorrelation — {label_name} (n_groups={len(seq_groups)}):")
        for lag in range(1, 6):
            obs = _lag_autocorr(seq_groups, lag)
            if np.isnan(obs):
                results[store_key][str(lag)] = {"r": None, "p": None}
                continue
            nulls = np.array([
                _lag_autocorr([rng.permutation(arr) for arr in seq_groups], lag)
                for _ in range(shuffles)
            ])
            p_val = float((np.abs(nulls) >= abs(obs)).mean())
            results[store_key][str(lag)] = {"r": obs, "p": p_val}
            print(f"    lag-{lag}: r = {obs:+.4f}  (perm p = {p_val:.4f})")

    max_lag13 = max(
        [
            abs(results[k][str(l)]["r"])
            for k in ("doi_ord_lags", "id_order_lags")
            for l in (1, 2, 3)
            if results[k][str(l)]["r"] is not None and results[k][str(l)]["p"] <= 0.01
        ],
        default=0.0,
    )
    h1_alive = (max_lag13 >= 0.08) or (not np.isnan(vol_icc) and vol_icc >= 0.02) or (not np.isnan(dec_icc) and dec_icc >= 0.02)
    print(f"--> Verdict A3/H1: {'SIGNAL FOUND — worth testing H1 stacking!' if h1_alive else 'KILL H1 (no meaningful sequence/volume residual structure)'}")
    results["h1_alive"] = h1_alive
    return results


def _log_odds_z(X, y: np.ndarray, alpha0: float = 10.0) -> np.ndarray:
    """Monroe et al. (2008) informative-prior log-odds z-scores."""
    bg = np.asarray(X.sum(axis=0)).ravel().astype(float)
    alpha = alpha0 * (bg / max(bg.sum(), 1.0)) + 1e-6
    pos = np.asarray(X[y == 1].sum(axis=0)).ravel().astype(float)
    neg = np.asarray(X[y == 0].sum(axis=0)).ravel().astype(float)
    n_pos, n_neg, a0 = pos.sum(), neg.sum(), alpha.sum()
    delta = np.log((pos + alpha) / (n_pos + a0 - pos - alpha)) - np.log((neg + alpha) / (n_neg + a0 - neg - alpha))
    var = 1.0 / (pos + alpha) + 1.0 / (neg + alpha)
    return delta / np.sqrt(var)


def audit_a4(train: pd.DataFrame, perms: int = 200) -> dict:
    print("\n" + "=" * 72)
    print("A4. LEXICAL RUBRIC SCAN INSIDE CAV U LICS (LOG-ODDS VS PERMUTED NULL)")
    print("=" * 72)
    cl = train[train["venue"].isin(["cav", "lics"])].copy()
    y = (cl["Label"].to_numpy(int) > 1).astype(int)
    vec = CountVectorizer(ngram_range=(1, 2), min_df=5, lowercase=True, stop_words="english")
    X = vec.fit_transform(cl["title"].fillna("").astype(str))
    terms = np.array(vec.get_feature_names_out())

    z_obs = _log_odds_z(X, y)
    n_sig_obs = int((np.abs(z_obs) > 3.0).sum())

    rng = np.random.default_rng(42)
    null_counts = np.array([int((np.abs(_log_odds_z(X, rng.permutation(y))) > 3.0).sum()) for _ in range(perms)])
    p_val = float((null_counts >= n_sig_obs).mean())

    top_pos = [(str(terms[i]), float(z_obs[i])) for i in np.argsort(-z_obs)[:10]]
    top_neg = [(str(terms[i]), float(z_obs[i])) for i in np.argsort(z_obs)[:10]]

    print(f"Vocab size (min_df=5): {len(terms)} terms")
    print(f"Terms with |z| > 3.0:  observed = {n_sig_obs} | null mean = {null_counts.mean():.2f}, q95 = {np.quantile(null_counts, 0.95):.1f} (p = {p_val:.4f})")
    print("Top positive (Label > 1):", ", ".join(f"{t} ({z:+.2f})" for t, z in top_pos))
    print("Top negative (Label = 1):", ", ".join(f"{t} ({z:+.2f})" for t, z in top_neg))
    lexical_alive = n_sig_obs > float(np.quantile(null_counts, 0.95))
    print(f"--> Verdict A4: {'REAL LEXICAL SIGNAL in CAV U LICS' if lexical_alive else 'NO LEXICAL RUBRIC above null (skip sparse lexical/genre rules)'}")
    return {
        "vocab_size": int(len(terms)),
        "sig_terms_obs": n_sig_obs,
        "sig_terms_null_mean": float(null_counts.mean()),
        "sig_terms_null_q95": float(np.quantile(null_counts, 0.95)),
        "p_val": p_val,
        "top_positive": top_pos,
        "top_negative": top_neg,
    }


def _norm_authors(val: object) -> list[str]:
    if val is None or pd.isna(val) or not str(val).strip():
        return []
    return [re.sub(r"\s+", " ", a.strip().lower()) for a in str(val).split(",") if a.strip()]


def audit_a5(train: pd.DataFrame, test: pd.DataFrame, abstract_df: pd.DataFrame | None) -> dict:
    print("\n" + "=" * 72)
    print("A5. SIDE-INFORMATION COVERAGE (ABSTRACTS, AUTHORS, DOI FOR OPENALEX)")
    print("=" * 72)
    out: dict = {}

    # 1. Author repeat coverage
    tr_author_counts: dict[str, int] = {}
    for val in train["authors"]:
        for a in set(_norm_authors(val)):
            tr_author_counts[a] = tr_author_counts.get(a, 0) + 1
    seen1 = [any(tr_author_counts.get(a, 0) >= 1 for a in _norm_authors(v)) for v in test["authors"]]
    seen2 = [any(tr_author_counts.get(a, 0) >= 2 for a in _norm_authors(v)) for v in test["authors"]]
    out["test_author_seen_ge1"] = float(np.mean(seen1))
    out["test_author_seen_ge2"] = float(np.mean(seen2))
    print(f"Test papers with >=1 author seen in train (>=1x): {out['test_author_seen_ge1']:.1%} | (>=2x): {out['test_author_seen_ge2']:.1%}")

    # 2. Real DOI coverage (for H3 OpenAlex references)
    tr_pub = pd.Series([parse_doi_parts(d)[0] for d in train["doi"]])
    te_pub = pd.Series([parse_doi_parts(d)[0] for d in test["doi"]])
    te_real_doi = float(te_pub.str.startswith("10.").mean())
    te_cl_mask = test["venue"].isin(["cav", "lics"]).to_numpy()
    te_cl_real_doi = float(te_pub[te_cl_mask].str.startswith("10.").mean())
    out["test_real_doi_rate"] = te_real_doi
    out["test_cav_lics_real_doi_rate"] = te_cl_real_doi
    print(f"Real 10.xxxx DOI rate: Test all = {te_real_doi:.1%} | Test CAV U LICS = {te_cl_real_doi:.1%}")

    # 3. Abstract missingness vs worthwhile rate
    if abstract_df is not None:
        elig = set(
            abstract_df.loc[
                abstract_df["status"].astype(str).str.casefold().eq("matched")
                & abstract_df["abstract"].astype(str).str.strip().str.len().ge(100),
                "id",
            ]
        )
        tr_has = train["id"].isin(elig)
        te_has = test["id"].isin(elig)
        print(f"Eligible abstract (>=100 chars): Train = {tr_has.mean():.1%} | Test = {te_has.mean():.1%}")
        rows = []
        for v in sorted(set(test["venue"])):
            m_tr = train["venue"].eq(v)
            m_te = test["venue"].eq(v)
            w_has = float((train.loc[m_tr & tr_has, "Label"] > 1).mean()) if (m_tr & tr_has).any() else np.nan
            w_no = float((train.loc[m_tr & ~tr_has, "Label"] > 1).mean()) if (m_tr & ~tr_has).any() else np.nan
            rows.append({
                "venue": v,
                "train_has_abs": float(tr_has[m_tr].mean()),
                "test_has_abs": float(te_has[m_te].mean()),
                "worthwhile_if_abs": w_has,
                "worthwhile_if_no_abs": w_no,
                "diff": w_has - w_no,
            })
        tbl = pd.DataFrame(rows)
        print("\nWorthwhile rate by has_abstract within each test venue:")
        print(tbl.round(3).to_string(index=False))
        out["abstract_by_venue"] = rows
    else:
        print("abstract_matches.csv not found locally; skipped has_abstract breakdown.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof-archive",
        type=Path,
        default=ROOT / "aligned_specter_hybrid_oof_results.zip",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/audits_a1_a5",
    )
    args = parser.parse_args()

    train, _ = load_input(ROOT / "data/train.csv")
    test, _ = load_input(ROOT / "data/Test.csv", known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)
    oof = load_oof(args.oof_archive, train)
    test_venues = set(test["venue"].astype(str))

    abstract_df = load_abstract_matches([
        ROOT / "data/abstract_matches.csv",
        ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.bundle",
        ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.zip",
    ])

    report = {
        "oof_archive": str(args.oof_archive),
        "A1": audit_a1(train, oof, test_venues),
        "A2": audit_a2(train),
        "A3": audit_a3(train, oof),
        "A4": audit_a4(train),
        "A5": audit_a5(train, test, abstract_df),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to {out_file}")


if __name__ == "__main__":
    main()
