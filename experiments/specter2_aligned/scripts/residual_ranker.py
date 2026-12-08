"""Cross-fit conservative corrections to the submitted SPECTER2 title rank."""

from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from build_submission import (
    EMBEDDINGS_ZIP, SPECTER_ZIP, TEST_CSV, TRAIN_CSV, Policy, load_specter,
    priority_for, score_rows, train_local_kernel,
)
from evaluate import ROOT, align, read_csv
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "residual_ranker"
BASELINE_PATH = ROOT / "submissions/candidates/aligned_specter_title_gain_60_top358.csv"
INPUT_BUNDLE = ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.zip"
FRACTION = .60
FRONTMATTER = re.compile(
    r"^\s*(?:pre[- ]?face|foreword|front matter|table of contents|editorial|"
    r"title page|author index|subject index|copyright(?: page)?|prefatory note)\b",
    re.IGNORECASE,
)


def load_abstract_features(train, test, folds):
    with ZipFile(INPUT_BUNDLE) as archive:
        metadata = align(read_csv(archive, "project/data/abstract_matches.csv"), [*train.id, *test.id])
    confident = (metadata.status.str.casefold().eq("matched")
                 & metadata.abstract.fillna("").str.strip().str.len().ge(100)
                 & metadata.title_similarity.ge(.95)).to_numpy()
    with ZipFile(SPECTER_ZIP) as archive:
        oof = align(read_csv(archive, "oof_abstract_multiseed.csv"), train.id)
        test_fold = read_csv(archive, "test_fold_raw_abstract_multiseed.csv")
        ref = align(read_csv(archive, "folds.csv"), train.id)
    np.testing.assert_array_equal(oof.fold, folds)
    np.testing.assert_array_equal(oof.Label, train.Label)
    values = np.stack([align(test_fold.loc[test_fold.fold == fold], test.id).raw_gain.to_numpy()
                       for fold in range(1, 6)])
    return oof.raw_gain.to_numpy(), values, confident, ref.group.fillna(ref.id).to_numpy()


def metadata_features(papers):
    venue = pd.get_dummies(papers.venue, prefix="venue", dtype=float)
    year = papers.year.to_numpy(dtype=float, na_value=np.nan)
    features = venue.assign(
        year=np.nan_to_num((year - 2005) / 10),
        year_missing=np.isnan(year).astype(float),
        log_title_length=np.log1p(papers.title.str.len()),
        log_author_count=np.log1p(papers.authors.str.count(r"[,;]") + papers.authors.ne("")),
        frontmatter=papers.title.str.contains(FRONTMATTER).astype(float),
    )
    for col in venue:
        features[f"{col}_year"] = venue[col] * features.year
    return features


def fused_features(meta, s, abstract, reliable, kernel):
    return meta.assign(
        title_gain=s[:, 0], title_worthwhile=s[:, 1],
        has_abstract=reliable.astype(float),
        abstract_delta=(abstract - s[:, 0]) * reliable,
        kernel_gain=kernel[:, 0], kernel_worthwhile=kernel[:, 1],
    )


def fit_correction(features, residual):
    return make_pipeline(StandardScaler(), Ridge(alpha=60)).fit(features, residual)


def corrected_scores(model, features, baseline):
    return baseline + .5 * np.clip(model.predict(features), -.12, .12)


def fit_cross_fitted(train, test, folds, s_oof, s_test):
    abs_oof, abs_test, reliable, group = load_abstract_features(train, test, folds)
    k_oof, k_test = train_local_kernel(train, test, folds)
    metadata = metadata_features(pd.concat([train, test], ignore_index=True))
    n = len(train)
    labels = train.Label.to_numpy()
    raw_gain = s_oof[:, 0]
    residual = (labels - 1) / 4 - raw_gain
    features = {
        "metadata_residual": metadata.iloc[:n],
        "fused_residual": fused_features(metadata.iloc[:n], s_oof, abs_oof, reliable[:n], k_oof),
    }
    oof = {name: np.full(n, np.nan) for name in features}
    per_fold_test = {name: [] for name in features}
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)

    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        # Each OOF vector in this block was generated with the whole base fold held out.
        # Keep meta training within the block so base models cannot relay held-out labels.
        for fit, valid in split.split(features["metadata_residual"].iloc[rows], labels[rows], group[rows]):
            fit_rows, valid_rows = rows[fit], rows[valid]
            held_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[~doi.iloc[fit_rows].isin(held_doi).to_numpy()]
            for name, frame in features.items():
                model = fit_correction(frame.iloc[fit_rows], residual[fit_rows])
                oof[name][valid_rows] = corrected_scores(model, frame.iloc[valid_rows], raw_gain[valid_rows])

        test_input = {
            "metadata_residual": metadata.iloc[n:],
            "fused_residual": fused_features(metadata.iloc[n:], s_test[fold-1], abs_test[fold-1], reliable[n:], k_test[fold-1]),
        }
        for name, frame in features.items():
            model = fit_correction(frame.iloc[rows], residual[rows])
            per_fold_test[name].append(corrected_scores(model, test_input[name], s_test[fold-1, :, 0]))
    test_scores = {name: np.mean(value, axis=0) for name, value in per_fold_test.items()}
    return {"title_baseline": raw_gain, **oof}, {"title_baseline": s_test.mean(axis=0)[:, 0], **test_scores}


def matching_venue_counts(test, sample_size):
    exact = test.venue.value_counts().sort_index() * sample_size / len(test)
    counts = exact.astype(int)
    remainders = (exact-counts).sort_values(ascending=False, kind="stable")
    counts.loc[remainders.index[:sample_size-counts.sum()]] += 1
    return counts


def summary_for(train, test, folds, scores):
    methods = {name: Policy(values, values, FRACTION) for name, values in scores.items()}
    ids = train.id.to_numpy()
    labels = train.Label.to_numpy()
    eligible = np.flatnonzero(train.venue.isin(test.venue.unique()).to_numpy())
    distribution = matching_venue_counts(test, 298)
    pools = {venue: np.flatnonzero(train.venue.eq(venue).to_numpy()) for venue in distribution.index}
    rng = np.random.default_rng(1729)
    samples = {
        "venue_matched": [np.concatenate([rng.choice(pools[v], int(k), replace=False)
                        for v, k in distribution.items()]) for _ in range(500)],
        "unstratified": [rng.choice(eligible, size=298, replace=False) for _ in range(500)],
        "fold": [eligible[folds[eligible] == fold] for fold in range(1, 6)],
    }
    metrics = {}
    summary = []
    for scope, draws in samples.items():
        table = pd.DataFrame({name: [score_rows(method, labels, ids, rows)["score"] for rows in draws]
                              for name, method in methods.items()})
        metrics[scope] = table
        for name in methods:
            delta = table[name] - table.title_baseline
            summary.append({"scope": scope, "policy": name, "score": table[name].mean(),
                            "mean_delta": delta.mean(), "wins": int(delta.gt(0).sum()),
                            "draws": len(draws), "win_fraction": delta.gt(0).mean(),
                            "p05_delta": delta.quantile(.05), "p95_delta": delta.quantile(.95)})
    return pd.DataFrame(summary), metrics


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, s_oof, s_test = load_specter(train, test)
    oof, test_scores = fit_cross_fitted(train, test, folds, s_oof, s_test)
    if not all(np.isfinite(values).all() for values in [*oof.values(), *test_scores.values()]):
        raise ValueError("Incomplete or nonfinite predictions")
    summary, metrics = summary_for(train, test, folds, oof)
    ids = test.id.to_numpy()
    previous = align(pd.read_csv(BASELINE_PATH, dtype={"id": str}), ids).priority.to_numpy()
    baseline = Policy(test_scores["title_baseline"], test_scores["title_baseline"], FRACTION)
    np.testing.assert_array_equal(priority_for(baseline, ids), previous)
    OUTPUT.mkdir(exist_ok=True)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    for scope, table in metrics.items():
        table.to_csv(OUTPUT / f"{scope}_scores.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, **oof}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, **test_scores}).to_csv(OUTPUT / "test_scores.csv", index=False)

    # Require agreement across test-venue mixtures and at least four held-out folds.
    qualified = []
    for name in ("metadata_residual", "fused_residual"):
        support = summary.loc[summary.policy == name].set_index("scope")
        draws = support.loc[["venue_matched", "unstratified"]]
        if (draws.mean_delta.ge(.005) & draws.win_fraction.ge(.70)).all() and support.loc["fold", "wins"] >= 4:
            qualified.append(name)
    winner = max(qualified, key=lambda name: metrics["venue_matched"][name].mean(), default=None)
    candidate = None
    if winner:
        policy = Policy(test_scores[winner], test_scores[winner], FRACTION)
        priorities = priority_for(policy, ids)
        if np.array_equal(priorities, previous):
            raise RuntimeError("Candidate is identical to the current submission")
        assert np.count_nonzero(priorities) == 358
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{winner}_top358.csv"
        frame = pd.DataFrame({"id": ids, "priority": priorities})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), frame)
        else:
            frame.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    (OUTPUT / "decision.json").write_text(json.dumps({
        "baseline": str(BASELINE_PATH), "candidate": str(candidate) if candidate else None,
        "qualified": qualified, "selection_count": 358,
        "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in (SPECTER_ZIP, EMBEDDINGS_ZIP, INPUT_BUNDLE, BASELINE_PATH)},
        "candidate_sha256": sha256(candidate.read_bytes()).hexdigest() if candidate else None,
        "criteria": "+0.005 and >=70% paired wins in both sample mixes, >=4/5 fold wins",
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print("Candidate:", candidate)


if __name__ == "__main__":
    main()
