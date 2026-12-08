"""Evaluate predeclared blends and cross-fit a stack within each base fold."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.lexical_and_stacking.scripts.train_oof_meta_stack import _top_fraction_priorities
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score

OUTPUT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"
BGE_PREFIX = "results/experiments/bge_lexical_nested_v2/"
TOP_K = 333
PREDICTION_COLUMNS = ["raw_gain", "worthwhile_probability"]
FEATURE_COLUMNS = ["title_gain", "title_probability", "abstract_gain", "abstract_probability", "bge_gain"]


def read_csv(archive, member):
    return pd.read_csv(io.BytesIO(archive.read(member)), dtype={"id": str})


def align(frame, ids):
    if frame.id.duplicated().any() or set(frame.id) != set(ids):
        raise ValueError("ID set differs from the original data")
    return frame.set_index("id").loc[ids].reset_index()


def base_features(title, abstract, bge_gain):
    return pd.DataFrame(dict(zip(FEATURE_COLUMNS, [
        *[title[col].to_numpy() for col in PREDICTION_COLUMNS],
        *[abstract[col].to_numpy() for col in PREDICTION_COLUMNS],
        bge_gain.to_numpy(),
    ])))


def rank_scores(features):
    ranked = features.rank(pct=True)
    return {
        "title_rank": ranked.title_gain.to_numpy(),
        "title80_abstract20": (0.8 * ranked.title_gain + 0.2 * ranked.abstract_gain).to_numpy(),
        "title85_bge15": (0.85 * ranked.title_gain + 0.15 * ranked.bge_gain).to_numpy(),
    }


def validate_signals(features):
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite scores cannot be used in the ensemble")


def fit_stack(train_features, train_labels):
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    return model.fit(train_features, (train_labels - 1) / 4)


def evaluate(labels, scores, ids, rows, fraction):
    priorities = _top_fraction_priorities(scores[rows], ids[rows], fraction)
    return compute_competition_score(labels[rows], priorities, ids[rows])["score"]


def main():
    train, _ = load_input(ROOT / "data/train.csv", train_flag=True)
    test, _ = load_input(ROOT / "data/Test.csv", known_venues=set(train.venue.dropna()), train_flag=False)
    train_ids, test_ids = train.id.astype(str).to_numpy(), test.id.astype(str).to_numpy()
    labels = train.Label.to_numpy(dtype=int)
    fraction = TOP_K / len(test)

    with ZipFile(DOWNLOADS / "aligned_specter_oof_results.zip") as specter, ZipFile(
        DOWNLOADS / "priority_ensemble_results.zip"
    ) as bge:
        title = align(read_csv(specter, "oof_title_multiseed.csv"), train_ids)
        abstract = align(read_csv(specter, "oof_abstract_multiseed.csv"), train_ids)
        bge_oof = align(read_csv(bge, BGE_PREFIX + "oof_predictions.csv"), train_ids)
        bge_test = align(read_csv(bge, BGE_PREFIX + "test_raw_scores.csv"), test_ids)
        title_test = align(read_csv(specter, "test_raw_title_multiseed.csv"), test_ids)
        title_folds = read_csv(specter, "test_fold_raw_title_multiseed.csv")
        abstract_folds = read_csv(specter, "test_fold_raw_abstract_multiseed.csv")
        fold_map = align(read_csv(specter, "folds.csv"), train_ids)

    folds = fold_map.fold.to_numpy(dtype=int)
    groups = fold_map.group.fillna(fold_map.id).to_numpy()
    for df in (title, abstract, bge_oof):
        np.testing.assert_array_equal(df.Label, labels)
        np.testing.assert_array_equal(df.fold, folds)
    if pd.DataFrame({"group": groups, "fold": folds}).groupby("group").fold.nunique().gt(1).any():
        raise ValueError("A title group is split across multiple base folds")
    np.testing.assert_array_equal(np.unique(folds), np.arange(1, 6))
    features = base_features(title, abstract, bge_oof.mean_ensemble)
    validate_signals(features)
    oof = {name: np.full(len(train), np.nan) for name in (
        "title_rank", "title80_abstract20", "title85_bge15", "ridge_stack"
    )}
    test_by_fold = {name: [] for name in oof}

    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        block = features.iloc[rows].reset_index(drop=True)
        for method, scores in rank_scores(block).items():
            oof[method][rows] = scores

        # All features in this block come from base models that excluded this fold.
        # Training the stack on features from other folds could reintroduce labels
        # through those base models. Split title groups inside this fold instead.
        ranked = block.rank(pct=True)
        splitter = StratifiedGroupKFold(4, shuffle=True, random_state=42 + int(fold))
        for train_rows, val_rows in splitter.split(ranked, labels[rows], groups[rows]):
            model = fit_stack(ranked.iloc[train_rows], labels[rows[train_rows]])
            oof["ridge_stack"][rows[val_rows]] = model.predict(ranked.iloc[val_rows])

        fold_title = align(title_folds.loc[title_folds.fold == fold], test_ids)
        fold_abstract = align(abstract_folds.loc[abstract_folds.fold == fold], test_ids)
        # BGE has one archive test prediction per ID, rather than fold test outputs.
        test_block = base_features(fold_title, fold_abstract, bge_test.mean_ensemble)
        validate_signals(test_block)
        for method, scores in rank_scores(test_block).items():
            test_by_fold[method].append(scores)
        final_model = fit_stack(ranked, labels[rows])
        test_by_fold["ridge_stack"].append(final_model.predict(test_block.rank(pct=True)))

    oof["title_raw"] = title.raw_gain.to_numpy()
    test_scores = {method: np.mean(values, axis=0) for method, values in test_by_fold.items()}
    test_scores["title_raw"] = title_test.raw_gain.to_numpy()
    validate_signals(pd.DataFrame(oof))
    validate_signals(pd.DataFrame(test_scores))

    eligible = np.flatnonzero(train.venue.isin(test.venue.unique()).to_numpy())
    fold_scores = pd.DataFrame({
        method: [evaluate(labels, scores, train_ids, eligible[folds[eligible] == fold], fraction)
                 for fold in range(1, 6)]
        for method, scores in oof.items()
    }, index=pd.Index(range(1, 6), name="fold"))
    rng = np.random.default_rng(42)
    sample_scores = pd.DataFrame([
        {method: evaluate(labels, scores, train_ids, rows, fraction) for method, scores in oof.items()}
        for rows in (rng.choice(eligible, size=298, replace=False) for _ in range(500))
    ])
    delta = sample_scores.sub(sample_scores.title_raw, axis=0)
    delta_rank = sample_scores.sub(sample_scores.title_rank, axis=0)
    summary = pd.DataFrame({
        "mean_score": sample_scores.mean(),
        "sample_sd": sample_scores.std(),
        "mean_delta_vs_title_raw": delta.mean(),
        "mean_delta_vs_title_rank": delta_rank.mean(),
        "wins_vs_title_raw": delta.gt(0).mean(),
        "wins_vs_title_rank": delta_rank.gt(0).mean(),
        "fold_wins_vs_title_raw": fold_scores.gt(fold_scores.title_raw, axis=0).sum(),
        "fold_wins_vs_title_rank": fold_scores.gt(fold_scores.title_rank, axis=0).sum(),
        "pooled": {method: evaluate(labels, scores, train_ids, eligible, fraction)
                   for method, scores in oof.items()},
    }).sort_values("mean_score", ascending=False)

    # A candidate must beat both title baselines by practical margins. These
    # overlapping draws describe stability, not independent significance tests.
    contenders = summary.loc[["title80_abstract20", "title85_bge15", "ridge_stack"]]
    passing = contenders.loc[
        (contenders.mean_delta_vs_title_raw >= .005)
        & (contenders.mean_delta_vs_title_rank >= .005)
        & (contenders.wins_vs_title_raw >= .70)
        & (contenders.wins_vs_title_rank >= .70)
        & (contenders.fold_wins_vs_title_raw >= 4)
        & (contenders.fold_wins_vs_title_rank >= 4)
    ].sort_values("mean_score", ascending=False)
    candidate = None
    if not passing.empty:
        winner = passing.index[0]
        order = np.lexsort((test_ids, -test_scores[winner]))
        priority = np.zeros(len(test), dtype=int)
        priority[order[:TOP_K]] = np.arange(TOP_K, 0, -1)
        candidate = ROOT / "submissions" / "candidates" / f"aligned_specter_{winner}_top333.csv"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": test_ids, "priority": priority}).to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, ROOT / "data/Test.csv")

    fold_scores.to_csv(OUTPUT / "fold_scores.csv")
    summary.to_csv(OUTPUT / "summary.csv")
    sample_scores.to_csv(OUTPUT / "paired_scores.csv", index_label="draw")
    pd.DataFrame({"id": test_ids, **test_scores}).to_csv(OUTPUT / "test_scores.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps({
        "selection": f"Fixed top {TOP_K}/{len(test)} using the repository baseline fraction",
        "rule": "+0.005 mean, >=70% paired draws, >=4/5 folds against both title baselines",
        "test_venue_oof_rows": len(eligible), "sample_size": 298, "paired_draws": 500,
        "bge_test": "Single archived test score broadcast across the five fold-specific feature sets",
        "candidate": str(candidate) if candidate else None,
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string())
    print("Candidate:", candidate)


if __name__ == "__main__":
    main()
