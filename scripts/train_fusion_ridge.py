"""Scientific Fusion Ridge: Ridge regression on concatenated paper features.

Course approach: **Regression** (Ridge on gain = (Label - 1) / 4) plus a
least-squares **classification** head (RidgeClassifier-style, target Label > 1).

Feature blocks (all label-free, built on the 3,090 train+test papers):
  tfidf_title_word  word 1-2 gram TF-IDF of the title
  tfidf_title_char  char 2-5 gram TF-IDF of the title
  tfidf_abstract    word 1-2 gram TF-IDF of the verified abstract ('' if none)
  authors           binary bag of normalised author names (min 2 papers)
  meta              one-hot venue, year, venue x year, DOI prefix, DOI volume,
                    author-count bucket, has-abstract flag
  emb:<file>        frozen embeddings from scripts/extract_embeddings.py

Ridge on the concatenation [sqrt(w_b) * X_b] equals kernel ridge with
K = sum_b w_b X_b X_b^T, so each block's Gram matrix is computed once and the
alpha / block weights can be searched cheaply. Each block is scaled to a mean
squared row norm of 1 before weighting.

Validation (no label leaks across the outer boundary):
  * outer folds = the team's 5 reference folds (grouped by normalised title);
  * training rows sharing a DOI with the held-out rows are dropped;
  * alpha (and optionally block weights) are chosen per outer fold by inner CV
    over the remaining 4 folds only;
  * optional test-venue importance weights (test share / train share; ICLP,
    absent from test, gets --absent-venue-weight).
Test scores = mean of the 5 outer-fold models.

Example:
  python scripts/train_fusion_ridge.py --run-name fusion_v1
  python scripts/train_fusion_ridge.py --run-name tfidf_only --embeddings none
  python scripts/train_fusion_ridge.py --run-name blend --reference-oof oof.csv \
      --reference-test test.csv --reference-col raw_gain --write-submission
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.linalg
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import (  # noqa: E402
    TOP_K,
    build_priority,
    doi_prefix,
    doi_volume,
    evaluate_methods,
    load_abstracts,
    load_papers,
    load_reference_folds,
    normalize_doi,
    rank01,
    sha256_bytes,
    sha256_file,
    split_authors,
    summarize,
    venue_sample_weights,
)
from src.metrics import compute_competition_score  # noqa: E402

DEFAULT_EMB_DIR = PROJECT_ROOT / "results" / "features" / "embeddings"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "experiments" / "fusion_ridge"
TEXT_BLOCKS = ("tfidf_title_word", "tfidf_title_char", "tfidf_abstract", "authors", "meta")
OA_BLOCKS = ("oa_refs", "oa_topics")
DEFAULT_OPENALEX = PROJECT_ROOT / "results" / "features" / "openalex" / "openalex_features.csv"
INTERCEPT_SCALE = 10.0  # weakly penalised constant feature (acts as intercept)


# --------------------------------------------------------------------------- features
def _scale_rows(matrix):
    """Scale so the mean squared row norm is 1 (zero rows stay zero)."""
    if sp.issparse(matrix):
        sq = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    else:
        sq = (matrix * matrix).sum(axis=1)
    mean_sq = sq.mean()
    return matrix / np.sqrt(mean_sq) if mean_sq > 0 else matrix


def _one_hot(values: pd.Series, min_count: int = 1) -> sp.csr_matrix:
    counts = values.value_counts()
    keep = counts[counts >= min_count].index
    codes = pd.Categorical(values.where(values.isin(keep), "__rare__"))
    rows = np.arange(len(values))
    return sp.csr_matrix((np.ones(len(values)), (rows, codes.codes)), shape=(len(values), len(codes.categories)))


def build_text_blocks(papers: pd.DataFrame, abstracts: pd.Series, names: list[str]) -> dict:
    blocks = {}
    titles = papers["title"].tolist()
    if "tfidf_title_word" in names:
        blocks["tfidf_title_word"] = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"
        ).fit_transform(titles)
    if "tfidf_title_char" in names:
        blocks["tfidf_title_char"] = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True
        ).fit_transform(titles)
    if "tfidf_abstract" in names:
        blocks["tfidf_abstract"] = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True, stop_words="english"
        ).fit_transform(abstracts.tolist())
    if "authors" in names:
        matrix = CountVectorizer(analyzer=split_authors, min_df=2, binary=True).fit_transform(
            papers["authors"].tolist()
        ).astype(float)
        norms = np.sqrt(np.asarray(matrix.sum(axis=1)).ravel()).clip(min=1.0)
        blocks["authors"] = sp.diags(1.0 / norms) @ matrix
    if "meta" in names:
        doi = normalize_doi(papers["doi"])
        n_authors = papers["authors"].map(lambda a: len(split_authors(a)))
        parts = [
            _one_hot(papers["venue"]),
            _one_hot(papers["year"].astype(str)),
            _one_hot(papers["venue"] + "_" + papers["year"].astype(str), min_count=3),
            _one_hot(doi_prefix(doi), min_count=3),
            _one_hot(doi_volume(doi), min_count=3),
            _one_hot(n_authors.clip(upper=6).astype(str)),
            sp.csr_matrix(abstracts.ne("").to_numpy(dtype=float)[:, None]),
        ]
        blocks["meta"] = sp.hstack([_scale_rows(p.tocsr()) for p in parts]).tocsr()
    return blocks


def _weighted_tokens(series: pd.Series, prefix: str) -> list[dict[str, float]]:
    out = []
    for value in series.fillna("").astype(str):
        row = {}
        for token in value.split():
            key, _, score = token.partition(":")
            row[prefix + key] = float(score or 1.0)
        out.append(row)
    return out


def build_openalex_blocks(ids: pd.Series, path: Path, names: list[str]) -> dict:
    """OpenAlex blocks (zero rows for unmatched papers).

    oa_refs    binary bag of referenced works seen in >= 2 papers, row-L2
               normalised: its Gram matrix is cosine bibliographic coupling.
    oa_topics  score-weighted topics + subfields + level>=1 concepts + keywords,
               plus a matched / unmatched indicator pair.
    """
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import normalize

    table = pd.read_csv(path, dtype={"id": str}).set_index("id").reindex(ids)
    if table["route"].isna().any():
        raise RuntimeError(f"{path} does not cover every paper id.")
    blocks = {}
    if "oa_refs" in names:
        refs = CountVectorizer(analyzer=str.split, min_df=2, binary=True).fit_transform(
            table["referenced_works"].fillna("").tolist()).astype(float)
        blocks["oa_refs"] = normalize(refs)
    if "oa_topics" in names:
        parts = []
        for column, prefix in (("topics", "t_"), ("subfields", "s_"), ("concepts", "c_"), ("keywords", "k_")):
            matrix = DictVectorizer().fit_transform(_weighted_tokens(table[column], prefix))
            keep = np.asarray((matrix > 0).sum(axis=0)).ravel() >= 2
            parts.append(normalize(matrix[:, keep]))
        matched = table["route"].ne("none").to_numpy(dtype=float)
        parts.append(sp.csr_matrix(np.column_stack([matched, 1 - matched])))
        blocks["oa_topics"] = sp.hstack([_scale_rows(p.tocsr()) for p in parts]).tocsr()
    return blocks


def load_embedding_blocks(emb_dir: Path, ids: pd.Series, patterns: list[str]) -> dict:
    if patterns == ["none"]:
        return {}
    ids_path = emb_dir / "ids.csv"
    if not ids_path.exists():
        print(f"[warn] no embeddings in {emb_dir}; running text blocks only")
        return {}
    stored = pd.read_csv(ids_path, dtype={"id": str})["id"]
    if not stored.equals(ids.reset_index(drop=True)):
        raise RuntimeError(f"Paper order in {ids_path} differs from the loader order.")
    blocks = {}
    for path in sorted(emb_dir.glob("*.npy")):
        if patterns != ["all"] and not any(p in path.stem for p in patterns):
            continue
        array = np.load(path).astype(np.float64)
        if array.shape[0] != len(ids):
            raise RuntimeError(f"{path.name} has {array.shape[0]} rows, expected {len(ids)}.")
        blocks[f"emb:{path.stem}"] = array
    return blocks


def gram_matrices(blocks: dict) -> dict[str, np.ndarray]:
    grams = {}
    for name, matrix in blocks.items():
        matrix = _scale_rows(matrix)
        gram = matrix @ matrix.T
        grams[name] = (gram.toarray() if sp.issparse(gram) else np.asarray(gram)).astype(np.float32)
    return grams


def combine(grams: dict, weights: dict[str, float]) -> np.ndarray:
    total = np.full_like(next(iter(grams.values())), INTERCEPT_SCALE, dtype=np.float64)
    for name, gram in grams.items():
        w = weights.get(name, 1.0)
        if w:
            total += w * gram
    return total


# --------------------------------------------------------------------------- model
def kernel_ridge(K: np.ndarray, fit: np.ndarray, pred: np.ndarray, y: np.ndarray,
                 sw: np.ndarray, alphas: list[float]) -> np.ndarray:
    """Weighted kernel ridge; returns predictions of shape (len(alphas), len(pred))."""
    mean = np.average(y[fit], weights=sw[fit])
    target = y[fit] - mean
    K_fit = K[np.ix_(fit, fit)]
    K_pred = K[np.ix_(pred, fit)]
    out = np.empty((len(alphas), len(pred)))
    for i, alpha in enumerate(alphas):
        system = K_fit + np.diag(alpha / sw[fit])
        coef = scipy.linalg.solve(system, target, assume_a="pos")
        out[i] = K_pred @ coef + mean
    return out


def drop_shared_doi(fit: np.ndarray, held: np.ndarray, doi_norm: np.ndarray) -> np.ndarray:
    held_doi = {d for d in doi_norm[held] if d.startswith("10.")}
    return fit[~np.isin(doi_norm[fit], list(held_doi))]


def inner_metric(pred: np.ndarray, rows: np.ndarray, y_gain: np.ndarray, labels: np.ndarray,
                 ids: np.ndarray, sw: np.ndarray, test_venue_mask: np.ndarray, kind: str) -> float:
    keep = test_venue_mask[rows]
    if kind == "mse":
        return -float(np.average((pred[keep] - y_gain[rows][keep]) ** 2, weights=sw[rows][keep]))
    r = rows[keep]
    priority = build_priority(pred[keep], pred[keep], ids[r], round(0.6 * len(r)))
    return compute_competition_score(labels[r], priority, ids[r])["score"]


def select_config(grams, weights, outer_fit, folds, y, labels, ids, sw, doi_norm, tv_mask, alphas, kind):
    """Inner CV over the outer-train folds; returns (best_alpha, mean inner metric per alpha)."""
    K = combine(grams, weights)
    totals = np.zeros(len(alphas))
    for g in np.unique(folds[outer_fit]):
        held = outer_fit[folds[outer_fit] == g]
        fit = drop_shared_doi(outer_fit[folds[outer_fit] != g], held, doi_norm)
        preds = kernel_ridge(K, fit, held, y, sw, alphas)
        totals += [inner_metric(p, held, y, labels, ids, sw, tv_mask, kind) for p in preds]
    totals /= len(np.unique(folds[outer_fit]))
    return alphas[int(np.argmax(totals))], totals


def tune_block_weights(grams, outer_fit, folds, y, labels, ids, sw, doi_norm, tv_mask, alphas, kind,
                       grid=(0.0, 0.5, 1.0, 2.0, 4.0)):
    """One pass of coordinate ascent over block weights, judged by inner CV only."""
    weights = {name: 1.0 for name in grams}
    _, scores = select_config(grams, weights, outer_fit, folds, y, labels, ids, sw, doi_norm, tv_mask, alphas, kind)
    best = scores.max()
    for name in grams:
        for value in grid:
            if value == weights[name]:
                continue
            trial = {**weights, name: value}
            if not any(trial.values()):
                continue
            _, scores = select_config(grams, trial, outer_fit, folds, y, labels, ids, sw, doi_norm, tv_mask, alphas, kind)
            if scores.max() > best + 1e-6:
                best, weights = scores.max(), trial
    return weights


# --------------------------------------------------------------------------- reference blend
def fold_rank(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values))
    for f in np.unique(folds):
        idx = folds == f
        out[idx] = rank01(values[idx])
    return out


def load_reference(path: Path, column: str, ids: pd.Series) -> np.ndarray:
    frame = pd.read_csv(path, dtype={"id": str})
    if column not in frame:
        raise ValueError(f"{path} has no column {column!r}; columns={list(frame.columns)}")
    frame = frame.groupby("id")[column].mean()
    missing = set(ids) - set(frame.index)
    if missing:
        raise ValueError(f"{path} misses {len(missing)} ids, e.g. {sorted(missing)[:5]}")
    return frame.loc[ids].to_numpy(dtype=float)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default="fusion_v1")
    parser.add_argument("--blocks", nargs="+", default=list(TEXT_BLOCKS), choices=TEXT_BLOCKS + OA_BLOCKS,
                        help="text/meta blocks; add oa_refs oa_topics for OpenAlex (needs --openalex-csv)")
    parser.add_argument("--openalex-csv", type=Path, default=DEFAULT_OPENALEX)
    parser.add_argument("--embeddings", nargs="+", default=["all"],
                        help="'all', 'none', or substrings of .npy names (e.g. bge qwen3__title)")
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.3, 1, 3, 10, 30, 100])
    parser.add_argument("--select-metric", choices=("mse", "score"), default="mse")
    parser.add_argument("--tune-blocks", action="store_true", help="coordinate-ascent block weights in inner CV")
    parser.add_argument("--venue-weighting", choices=("none", "test"), default="test")
    parser.add_argument("--absent-venue-weight", type=float, default=0.35)
    parser.add_argument("--abstract-min-similarity", type=float, default=0.95)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[42, 137])
    parser.add_argument("--reference-oof", type=Path, help="CSV with id + reference score for train ids")
    parser.add_argument("--reference-test", type=Path, help="CSV with id + reference score for test ids")
    parser.add_argument("--reference-col", default="raw_gain")
    parser.add_argument("--reference-test-col", default=None, help="column in --reference-test (default: --reference-col)")
    parser.add_argument("--blend-weights", nargs="+", type=float, default=[0.2, 0.3, 0.45])
    parser.add_argument("--write-submission", action="store_true")
    parser.add_argument("--submit-method", default=None, help="method name to export (default: best venue_matched)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    started = time.time()

    train, test = load_papers()
    folds, folds_sha = load_reference_folds(train)
    papers = pd.concat([train.drop(columns="Label"), test], ignore_index=True)
    abstracts, abstract_audit = load_abstracts(papers["id"], min_similarity=args.abstract_min_similarity)
    n_train = len(train)
    tr_idx, te_idx = np.arange(n_train), np.arange(n_train, len(papers))

    blocks = build_text_blocks(papers, abstracts, args.blocks)
    oa_names = [b for b in args.blocks if b in OA_BLOCKS]
    if oa_names:
        blocks.update(build_openalex_blocks(papers["id"], args.openalex_csv, oa_names))
    blocks.update(load_embedding_blocks(args.emb_dir, papers["id"], args.embeddings))
    print("blocks:", {k: v.shape for k, v in blocks.items()})
    grams = gram_matrices(blocks)
    del blocks

    labels = train["Label"].to_numpy(dtype=int)
    gain = (labels - 1) / 4.0
    worthwhile = (labels > 1).astype(float)
    ids = train["id"].to_numpy(dtype=str)
    doi_norm = normalize_doi(papers["doi"]).to_numpy(dtype=str)
    test_venues = set(test["venue"])
    tv_mask = train["venue"].isin(test_venues).to_numpy()
    if args.venue_weighting == "test":
        sw_train = venue_sample_weights(train["venue"], test["venue"], args.absent_venue_weight)
    else:
        sw_train = np.ones(n_train)
    # Arrays indexed over all papers (train rows first) for kernel indexing.
    sw = np.concatenate([sw_train, np.ones(len(test))])
    y_gain = np.concatenate([gain, np.zeros(len(test))])
    y_ww = np.concatenate([worthwhile, np.zeros(len(test))])
    lab_all = np.concatenate([labels, np.ones(len(test), dtype=int)])
    ids_all = papers["id"].to_numpy(dtype=str)
    folds_all = np.concatenate([folds, np.zeros(len(test), dtype=int)])
    tv_all = np.concatenate([tv_mask, np.zeros(len(test), dtype=bool)])

    oof = np.zeros((n_train, 2))
    test_fold = np.zeros((5, len(test), 2))
    fold_log = []
    for fold in range(1, 6):
        held = tr_idx[folds == fold]
        outer_fit = drop_shared_doi(tr_idx[folds != fold], held, doi_norm)
        if args.tune_blocks:
            weights = tune_block_weights(grams, outer_fit, folds_all, y_gain, lab_all, ids_all, sw,
                                         doi_norm, tv_all, args.alphas, args.select_metric)
        else:
            weights = {name: 1.0 for name in grams}
        K = combine(grams, weights)
        alpha_g, inner_g = select_config(grams, weights, outer_fit, folds_all, y_gain, lab_all, ids_all,
                                         sw, doi_norm, tv_all, args.alphas, args.select_metric)
        alpha_w, _ = select_config(grams, weights, outer_fit, folds_all, y_ww, lab_all, ids_all,
                                   sw, doi_norm, tv_all, args.alphas, "mse")
        oof[held, 0] = kernel_ridge(K, outer_fit, held, y_gain, sw, [alpha_g])[0]
        oof[held, 1] = kernel_ridge(K, outer_fit, held, y_ww, sw, [alpha_w])[0]
        all_fit = tr_idx[folds != fold]  # test rows are not held out: keep DOI duplicates
        test_fold[fold - 1, :, 0] = kernel_ridge(K, all_fit, te_idx, y_gain, sw, [alpha_g])[0]
        test_fold[fold - 1, :, 1] = kernel_ridge(K, all_fit, te_idx, y_ww, sw, [alpha_w])[0]
        rmse = float(np.sqrt(np.mean((oof[held, 0] - gain[held]) ** 2)))
        fold_log.append({"fold": fold, "n_fit": len(outer_fit), "n_held": len(held), "alpha_gain": alpha_g,
                         "alpha_worthwhile": alpha_w, "rmse_gain": rmse,
                         "inner_metric_by_alpha": dict(zip(map(str, args.alphas), inner_g.round(6).tolist())),
                         "block_weights": weights})
        print(f"fold {fold}: alpha_gain={alpha_g} alpha_ww={alpha_w} rmse={rmse:.4f} "
              f"({time.time() - started:.0f}s)")
    test_pred = test_fold.mean(axis=0)

    # ---------------------------------------------------------------- methods to compare
    g_oof, w_oof = oof[:, 0], oof[:, 1]
    g_te, w_te = test_pred[:, 0], test_pred[:, 1]
    ww_oof = 0.85 * fold_rank(g_oof, folds) + 0.15 * fold_rank(w_oof, folds)
    ww_te = 0.85 * rank01(g_te) + 0.15 * rank01(w_te)
    methods = {"fusion_gain": (g_oof, g_oof), "fusion_ww8515": (ww_oof, g_oof)}
    test_methods = {"fusion_gain": (g_te, g_te), "fusion_ww8515": (ww_te, g_te)}
    reference_name = "fusion_gain"
    if args.reference_oof is not None:
        ref_oof = load_reference(args.reference_oof, args.reference_col, train["id"])
        r_oof, f_oof = fold_rank(ref_oof, folds), fold_rank(g_oof, folds)
        methods["reference"] = (ref_oof, ref_oof)
        reference_name = "reference"
        ref_te = None
        if args.reference_test is not None:
            ref_te = load_reference(args.reference_test, args.reference_test_col or args.reference_col, test["id"])
            test_methods["reference"] = (ref_te, ref_te)
        for w in args.blend_weights:
            blend = (1 - w) * r_oof + w * f_oof
            methods[f"blend_w{w:g}"] = (blend, blend)
            sel_only = blend
            methods[f"blend_sel_w{w:g}"] = (sel_only, r_oof)
            if ref_te is not None:
                b_te = (1 - w) * rank01(ref_te) + w * rank01(g_te)
                test_methods[f"blend_w{w:g}"] = (b_te, b_te)
                test_methods[f"blend_sel_w{w:g}"] = (b_te, rank01(ref_te))

    tables = []
    for seed in args.eval_seeds:
        table = evaluate_methods(train, test, folds, methods, draws=args.draws, seed=seed)
        summary = summarize(table, reference_name)
        summary.insert(0, "eval_seed", seed)
        tables.append(summary)
    summary = pd.concat(tables, ignore_index=True)

    # ---------------------------------------------------------------- outputs
    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"], "fold": folds, "venue": train["venue"], "Label": labels,
                  "gain_pred": g_oof, "worthwhile_pred": w_oof}).to_csv(run_dir / "oof.csv", index=False)
    pd.DataFrame({"id": test["id"], "venue": test["venue"], "gain_pred": g_te,
                  "worthwhile_pred": w_te}).to_csv(run_dir / "test.csv", index=False)
    pd.DataFrame([{"id": i, "fold": f + 1, "gain_pred": test_fold[f, j, 0], "worthwhile_pred": test_fold[f, j, 1]}
                  for f in range(5) for j, i in enumerate(test["id"])]).to_csv(run_dir / "test_fold.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)

    submission_info = None
    if args.write_submission:
        vm = summary[(summary.scope == "venue_matched") & summary.method.isin(test_methods)]
        name = args.submit_method or vm.groupby("method")["score"].mean().idxmax()
        if name not in test_methods:
            raise ValueError(f"No test scores for method {name!r} (provide --reference-test for blends).")
        sel, order = test_methods[name]
        priority = build_priority(sel, order, test["id"].to_numpy(dtype=str), TOP_K)
        path = PROJECT_ROOT / "submissions" / "candidates" / f"fusion_{args.run_name}_{name}_top{TOP_K}.csv"
        pd.DataFrame({"id": test["id"], "priority": priority}).to_csv(path, index=False, lineterminator="\n")
        submission_info = {"method": name, "path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
        print("wrote", submission_info)

    manifest = {
        "run_name": args.run_name,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "blocks": list(grams),
        "openalex_sha256": sha256_file(args.openalex_csv) if oa_names else None,
        "folds_sha256": folds_sha,
        "abstracts": abstract_audit,
        "data_sha256": {"train": sha256_file(PROJECT_ROOT / "data" / "train.csv"),
                        "test": sha256_file(PROJECT_ROOT / "data" / "Test.csv")},
        "venue_weights": dict(zip(train["venue"], sw_train.round(4))) if args.venue_weighting == "test" else None,
        "folds": fold_log,
        "oof_rmse_gain": float(np.sqrt(np.mean((g_oof - gain) ** 2))),
        "submission": submission_info,
        "transductive_note": "TF-IDF vocabularies/IDF are fit on train+test text (label-free).",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "seconds": round(time.time() - started, 1),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))

    view = summary[summary.scope != "outer_fold_test_venues"].groupby(["scope", "method"])[
        ["score", "delta_vs_ref", "relevance", "coverage"]].mean()
    folds_view = summary[summary.scope == "outer_fold_test_venues"].groupby("method")[["score", "wins"]].mean()
    pd.set_option("display.width", 160)
    print(view.round(5))
    print("outer folds (test venues):")
    print(folds_view.round(5))
    print(f"saved to {run_dir} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
