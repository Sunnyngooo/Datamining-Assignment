"""Run H3: OpenAlex Bibliographic Coupling (referenced_works + related_works + topics).

Runs 100% locally on CPU + Internet:
1. Fetches OpenAlex reference lists in batched DOI queries (~45-65 calls, ~1-2 min)
   and caches them to `experiments/audits_h1_h2_h3/results/h3_openalex/openalex_works_cache.jsonl`.
2. Builds an IDF-weighted sparse paper x reference matrix (dropping refs in >2% of
   corpus or <2 papers), applies TruncatedSVD(128) strictly inside each outer fold,
   and predicts residual gain/worthwhile via cosine-weighted kernel regression on
   outer-train neighbors (excluding validation fold, matching titles, and matching DOIs).
3. Evaluates missingness-aware late fusion on top of SPECTER2 across 500 paired
   venue-matched cohorts, unstratified cohorts, and 5 outer folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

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

DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s]+)")


def extract_clean_doi(val: object) -> str:
    text = str(val or "").strip().lower()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text)
    m = DOI_RE.search(text)
    return m.group(1).rstrip(".,;)") if m else ""


def fetch_openalex_cache(
    all_df: pd.DataFrame,
    cache_path: Path,
    mailto: str = "",
    batch_size: int = 40,
) -> dict[str, dict]:
    """Fetch OpenAlex referenced_works/related_works/topics by batched DOI and cache to JSONL."""
    cached: dict[str, dict] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cached[rec["doi_key"]] = rec

    all_dois = sorted({extract_clean_doi(d) for d in all_df["doi"]} - {""})
    missing = [d for d in all_dois if d not in cached]
    print(f"Unique real DOIs: {len(all_dois)} | Already cached: {len(all_dois) - len(missing)} | To fetch: {len(missing)}")
    if not missing:
        return cached

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": f"CO3029-PaperPriority/1.0 (mailto:{mailto or 'student@example.edu'})"}
    total_batches = (len(missing) + batch_size - 1) // batch_size

    with cache_path.open("a", encoding="utf-8") as fout:
        for b_idx in range(0, len(missing), batch_size):
            batch = missing[b_idx : b_idx + batch_size]
            filter_val = "|".join(f"https://doi.org/{d}" for d in batch)
            params = {
                "filter": f"doi:{filter_val}",
                "per-page": "100",
                "select": "doi,id,referenced_works,related_works,topics",
            }
            if mailto:
                params["mailto"] = mailto
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers=headers)
            found_in_batch: dict[str, dict] = {}
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    for work in payload.get("results", []):
                        doi_key = extract_clean_doi(work.get("doi", ""))
                        if not doi_key:
                            continue
                        topics = [t.get("id", "") for t in (work.get("topics") or []) if t.get("id")]
                        found_in_batch[doi_key] = {
                            "doi_key": doi_key,
                            "openalex_id": work.get("id", ""),
                            "referenced_works": work.get("referenced_works") or [],
                            "related_works": work.get("related_works") or [],
                            "topics": topics,
                        }
                    break
                except Exception as exc:
                    if attempt == 2:
                        print(f"  [WARN] Batch {b_idx // batch_size + 1}/{total_batches} failed: {exc}")
                    else:
                        time.sleep(1.5 * (attempt + 1))

            for d in batch:
                rec = found_in_batch.get(
                    d,
                    {
                        "doi_key": d,
                        "openalex_id": "",
                        "referenced_works": [],
                        "related_works": [],
                        "topics": [],
                    },
                )
                cached[d] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if (b_idx // batch_size + 1) % 10 == 0 or b_idx + batch_size >= len(missing):
                print(f"  Fetched batch {b_idx // batch_size + 1}/{total_batches} (total cached={len(cached)})")
            time.sleep(0.15)
    return cached


def build_coupling_matrix(
    all_df: pd.DataFrame,
    oa_cache: dict[str, dict],
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Build IDF-weighted sparse paper x (referenced_works + related_works + topics) matrix."""
    n_docs = len(all_df)
    doc_tokens: list[list[str]] = []
    ref_counts = np.zeros(n_docs, dtype=int)

    for i, doi_val in enumerate(all_df["doi"]):
        d = extract_clean_doi(doi_val)
        rec = oa_cache.get(d)
        if not rec:
            doc_tokens.append([])
            continue
        refs = rec.get("referenced_works") or []
        rels = rec.get("related_works") or []
        tops = rec.get("topics") or []
        ref_counts[i] = len(refs)
        toks = [f"ref:{r}" for r in refs] + [f"rel:{r}" for r in rels] + [f"top:{t}" for t in tops]
        doc_tokens.append(list(set(toks)))

    df_counts: dict[str, int] = {}
    for toks in doc_tokens:
        for t in toks:
            df_counts[t] = df_counts.get(t, 0) + 1

    max_df = max(int(0.02 * n_docs), 10)
    vocab = {
        tok: idx
        for idx, (tok, cnt) in enumerate(
            sorted((t, c) for t, c in df_counts.items() if 2 <= c <= max_df)
        )
    }
    print(f"Bibliographic coupling vocab (2 <= df <= {max_df}): {len(vocab)} tokens")

    rows, cols, vals = [], [], []
    for i, toks in enumerate(doc_tokens):
        for t in toks:
            j = vocab.get(t)
            if j is not None:
                idf = np.log((n_docs + 1.0) / (df_counts[t] + 1.0)) + 1.0
                rows.append(i)
                cols.append(j)
                vals.append(idf)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, len(vocab)), dtype=np.float32)
    return X, ref_counts


def fit_h3_oof(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    X_all: sparse.csr_matrix,
    ref_counts: np.ndarray,
    sp_oof_gain: np.ndarray,
    svd_dim: int = 128,
    top_k_nbrs: int = 30,
    tau: float = 0.15,
):
    n_train = len(train)
    X_tr = X_all[:n_train]
    X_te = X_all[n_train:]
    tr_has = np.asarray(X_tr.getnnz(axis=1) > 0).ravel()
    te_has = np.asarray(X_te.getnnz(axis=1) > 0).ravel()

    y_gain = (train["Label"].to_numpy(dtype=float) - 1.0) / 4.0
    title_norm = normalize_title(train["title"]).to_numpy()
    doi_norm = _normalize_doi(train["doi"]).to_numpy()
    venues = train["venue"].astype(str).to_numpy()

    oof_h3_res = np.zeros(n_train, dtype=float)
    te_h3_res_folds = np.zeros((5, len(test)), dtype=float)

    def _kernel_predict(Z_fit: np.ndarray, y_fit: np.ndarray, Z_tgt: np.ndarray, tgt_has: np.ndarray) -> np.ndarray:
        out = np.zeros(len(Z_tgt), dtype=float)
        if not np.any(tgt_has) or len(Z_fit) == 0:
            return out
        sim = Z_tgt[tgt_has] @ Z_fit.T  # cosine similarity
        k_use = min(top_k_nbrs, sim.shape[1])
        part_idx = np.argpartition(-sim, kth=k_use - 1, axis=1)[:, :k_use]
        row_idx = np.arange(sim.shape[0])[:, None]
        top_sim = np.clip(sim[row_idx, part_idx], 0.0, 1.0)
        weights = np.exp(top_sim / tau) * (top_sim > 0.05)
        w_sum = weights.sum(axis=1)
        preds = (weights * y_fit[part_idx]).sum(axis=1) / (w_sum + 2.0)
        out[tgt_has] = preds
        return out

    for fold in range(1, 6):
        val_mask = folds == fold
        val_titles = set(title_norm[val_mask]) - {""}
        val_dois = set(doi_norm[val_mask]) - {""}
        fit_mask = (
            (~val_mask)
            & tr_has
            & (~np.isin(title_norm, list(val_titles)))
            & (~np.isin(doi_norm, list(val_dois)))
        )
        # Residual relative to venue mean gain in fit set (purely scientific coupling residual)
        fit_idx = np.flatnonzero(fit_mask)
        venue_means = pd.Series(y_gain[fit_idx]).groupby(venues[fit_idx]).mean().to_dict()
        y_fit_res = np.array([y_gain[i] - venue_means[venues[i]] for i in fit_idx], dtype=float)

        n_comp = min(svd_dim, X_tr.shape[1] - 1, len(fit_idx) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=SAMPLE_SEED + fold)
        Z_fit = normalize(svd.fit_transform(X_tr[fit_idx]))
        Z_val = normalize(svd.transform(X_tr[val_mask]))
        Z_te = normalize(svd.transform(X_te))

        oof_h3_res[val_mask] = _kernel_predict(Z_fit, y_fit_res, Z_val, tr_has[val_mask])
        te_h3_res_folds[fold - 1] = _kernel_predict(Z_fit, y_fit_res, Z_te, te_has)

    return oof_h3_res, te_h3_res_folds.mean(axis=0), tr_has, te_has


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof-archive",
        type=Path,
        default=ROOT / "aligned_specter_oof_results.zip",
        help="Base SPECTER2 OOF ZIP (default: clean baseline 0.66859).",
    )
    parser.add_argument("--mailto", type=str, default="", help="Optional email for OpenAlex polite pool.")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse existing JSONL cache without API calls.")
    parser.add_argument("--svd-dim", type=int, default=128)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/audits_h1_h2_h3/results/h3_openalex",
    )
    parser.add_argument("--export-method", type=str, default=None)
    parser.add_argument(
        "--export-output",
        type=Path,
        default=ROOT / "submissions/candidates/specter2_h3_openalex_top358.csv",
    )
    args = parser.parse_args()

    train_path, test_path = ROOT / "data/train.csv", ROOT / "data/Test.csv"
    train, _ = load_input(train_path)
    test, _ = load_input(test_path, known_venues=set(train["venue"]), train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)
    all_df = pd.concat([train[["id", "venue", "doi"]], test[["id", "venue", "doi"]]], ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "openalex_works_cache.jsonl"
    if args.skip_fetch:
        if not cache_path.is_file():
            raise SystemExit(f"Cache not found: {cache_path}")
        oa_cache = {}
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                oa_cache[rec["doi_key"]] = rec
    else:
        oa_cache = fetch_openalex_cache(all_df, cache_path, mailto=args.mailto)

    X_all, ref_counts = build_coupling_matrix(all_df, oa_cache)
    cl_all = all_df["venue"].isin(["cav", "lics"]).to_numpy()
    cl_ge8 = float((ref_counts[cl_all] >= 8).mean())
    tr_ge8 = float((ref_counts[: len(train)] >= 8).mean())
    te_ge8 = float((ref_counts[len(train) :] >= 8).mean())
    print(f"\n[H3 Coverage Diagnostics]")
    print(f"  >= 8 resolved refs: Train = {tr_ge8:.1%} | Test = {te_ge8:.1%} | CAV U LICS (all) = {cl_ge8:.1%} (target >= 60%)")

    folds, sp_g, sp_p, te_sp_g, te_sp_p = load_hybrid_archive(
        args.oof_archive, train_path, test_path, train, test
    )
    oof_h3, te_h3, tr_has, te_has = fit_h3_oof(
        train, test, folds, X_all, ref_counts, sp_g, svd_dim=args.svd_dim
    )

    # Partial Spearman against SPECTER2 OOF residuals in CAV U LICS
    y_gain = (train["Label"].to_numpy(dtype=float) - 1.0) / 4.0
    sp_res = y_gain - sp_g
    cl_tr = train["venue"].isin(["cav", "lics"]).to_numpy() & tr_has
    rho = float(spearmanr(oof_h3[cl_tr], sp_res[cl_tr]).statistic) if cl_tr.sum() > 10 else 0.0
    print(f"  Partial Spearman(H3_res, SPECTER2_residual) in CAV U LICS (n={int(cl_tr.sum())}): {rho:+.4f} (target >= +0.05)")

    sp_gr = fold_rank(sp_g, folds)
    te_sp_gr = pct_rank(te_sp_g)
    # Missingness-aware late fusion: only shift papers that have resolved bibliographic coupling
    h3_r = np.where(tr_has, fold_rank(oof_h3, folds), sp_gr)
    te_h3_r = np.where(te_has, pct_rank(te_h3), te_sp_gr)

    oof_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "specter_base": (sp_g, sp_g),
        "h3_add_025": (sp_g + 0.25 * oof_h3, sp_g + 0.25 * oof_h3),
        "h3_add_050": (sp_g + 0.50 * oof_h3, sp_g + 0.50 * oof_h3),
        "h3_rank_blend_95_5": (0.95 * sp_gr + 0.05 * h3_r, 0.95 * sp_gr + 0.05 * h3_r),
        "h3_rank_blend_90_10": (0.90 * sp_gr + 0.10 * h3_r, 0.90 * sp_gr + 0.10 * h3_r),
        "h3_rank_blend_85_15": (0.85 * sp_gr + 0.15 * h3_r, 0.85 * sp_gr + 0.15 * h3_r),
        "h3_sel_90_10_ord_sp": (0.90 * sp_gr + 0.10 * h3_r, sp_g),
    }
    test_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "specter_base": (te_sp_g, te_sp_g),
        "h3_add_025": (te_sp_g + 0.25 * te_h3, te_sp_g + 0.25 * te_h3),
        "h3_add_050": (te_sp_g + 0.50 * te_h3, te_sp_g + 0.50 * te_h3),
        "h3_rank_blend_95_5": (0.95 * te_sp_gr + 0.05 * te_h3_r, 0.95 * te_sp_gr + 0.05 * te_h3_r),
        "h3_rank_blend_90_10": (0.90 * te_sp_gr + 0.10 * te_h3_r, 0.90 * te_sp_gr + 0.10 * te_h3_r),
        "h3_rank_blend_85_15": (0.85 * te_sp_gr + 0.15 * te_h3_r, 0.85 * te_sp_gr + 0.15 * te_h3_r),
        "h3_sel_90_10_ord_sp": (0.90 * te_sp_gr + 0.10 * te_h3_r, te_sp_g),
    }

    table = evaluate_methods(train, test, folds, oof_methods, args.draws, args.seed)
    summary = summarize(table, reference="specter_base")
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
