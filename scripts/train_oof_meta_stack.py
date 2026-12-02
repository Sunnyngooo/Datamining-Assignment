"""Fit and evaluate a two-head meta-stack from archived out-of-fold predictions."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import compute_competition_score

FEATURES = [
    "bge_word_ridge",
    "bge_char_ridge",
    "bge_hybrid_ridge",
    "bge_lexical_classifier",
    "bge_title_ridge",
    "bge_title_classifier",
    "bge_mean_ensemble",
    "bge_worthwhile_probability",
    "bge_nested_priority",
]
BASE_FRACTION = 333 / 596
SEED = 42


def _read_csv_from_zip(archive: Path, member: str) -> pd.DataFrame:
    with ZipFile(archive) as zip_file:
        return pd.read_csv(io.BytesIO(zip_file.read(member)), dtype={"id": "string"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    values = result.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Meta-model features contain missing or non-finite values.")
    return result


def _rank_by_fold(frame: pd.DataFrame, fold_ids: np.ndarray) -> pd.DataFrame:
    ranked = pd.DataFrame(index=frame.index, columns=FEATURES, dtype=float)
    for fold in np.unique(fold_ids):
        mask = fold_ids == fold
        ranked.loc[mask, FEATURES] = frame.loc[mask, FEATURES].rank(
            method="average", pct=True
        )
    return ranked


def _top_fraction_priorities(
    scores: np.ndarray,
    ids: list[str] | np.ndarray,
    fraction: float,
) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    paper_ids = np.asarray(ids).astype(str)
    if values.ndim != 1 or len(values) != len(paper_ids):
        raise ValueError("Scores and IDs must be one-dimensional and aligned.")
    if not np.isfinite(values).all() or not 0 < fraction <= 1:
        raise ValueError("Scores must be finite and fraction must be in (0, 1].")
    count = min(len(values), max(1, math.ceil(fraction * len(values))))
    order = np.lexsort((paper_ids, -values))
    priorities = np.zeros(len(values), dtype=float)
    priorities[order[:count]] = np.arange(count, 0, -1, dtype=float)
    return priorities


def _fit_two_heads(
    features: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[object, object]:
    worthwhile = labels > 1
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.2, max_iter=2000, random_state=SEED),
    )
    conditional_gain = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    classifier.fit(features, worthwhile.astype(int))
    conditional_gain.fit(
        features.loc[worthwhile],
        (labels[worthwhile] - 1.0) / 4.0,
    )
    return classifier, conditional_gain


def _predict_two_heads(
    models: tuple[object, object],
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    classifier, conditional_gain = models
    worthwhile_probability = classifier.predict_proba(features)[:, 1]
    conditional = np.clip(conditional_gain.predict(features), 0.25, 1.0)
    expected_gain = worthwhile_probability * conditional
    return worthwhile_probability, conditional, expected_gain


def run_experiment(
    bge_archive: Path,
    abstract_archive: Path | None,
    output: Path,
    top_k: int,
    resamples: int,
) -> Path:
    from src.data.data import load_input
    from src.data.text import normalize_title
    from scripts.validate_submission import validate_submission

    train, _ = load_input(ROOT / "data" / "train.csv", train_flag=True)
    known_venues = set(train["venue"].dropna().astype(str).str.strip()) - {""}
    test, _ = load_input(
        ROOT / "data" / "Test.csv",
        known_venues=known_venues,
        train_flag=False,
    )
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)
    labels = train["Label"].to_numpy(dtype=int)

    bge_oof = _read_csv_from_zip(
        bge_archive,
        "results/experiments/bge_lexical_nested_v2/oof_predictions.csv",
    )
    bge_test = _read_csv_from_zip(
        bge_archive,
        "results/experiments/bge_lexical_nested_v2/test_raw_scores.csv",
    )
    bge_submission = pd.read_csv(
        ROOT / "submissions" / "submitted" / "bge_lexical_nested_v2.csv",
        dtype={"id": "string"},
    )

    train_ids = train["id"].tolist()
    test_ids = test["id"].tolist()
    expected_train_ids = set(train_ids)
    expected_test_ids = set(test_ids)
    for name, frame in [
        ("BGE OOF", bge_oof),
    ]:
        if frame["id"].duplicated().any() or set(frame["id"]) != expected_train_ids:
            raise ValueError(f"{name} IDs do not match training data exactly.")
        if not np.array_equal(
            frame.set_index("id").loc[train_ids, "Label"].to_numpy(dtype=int),
            labels,
        ):
            raise ValueError(f"{name} labels differ from current training data.")
    for name, frame in [
        ("BGE test predictions", bge_test),
        ("BGE submission", bge_submission),
    ]:
        if frame["id"].duplicated().any() or set(frame["id"]) != expected_test_ids:
            raise ValueError(f"{name} IDs do not match test data exactly.")

    bge_oof = bge_oof.set_index("id").loc[train_ids].reset_index()
    bge_test = bge_test.set_index("id").loc[test_ids].reset_index()
    bge_submission = bge_submission.set_index("id").loc[test_ids].reset_index()
    fold_ids = bge_oof["fold"].to_numpy(dtype=int)

    oof_features = pd.DataFrame(
        {
            "bge_word_ridge": bge_oof["word_ridge"],
            "bge_char_ridge": bge_oof["char_ridge"],
            "bge_hybrid_ridge": bge_oof["hybrid_ridge"],
            "bge_lexical_classifier": bge_oof["lexical_classifier"],
            "bge_title_ridge": bge_oof["bge_title_ridge"],
            "bge_title_classifier": bge_oof["bge_title_classifier"],
            "bge_mean_ensemble": bge_oof["mean_ensemble"],
            "bge_worthwhile_probability": bge_oof["worthwhile_probability"],
            "bge_nested_priority": bge_oof["nested_priority"],
        }
    )
    test_features = pd.DataFrame(
        {
            "bge_word_ridge": bge_test["word_ridge"],
            "bge_char_ridge": bge_test["char_ridge"],
            "bge_hybrid_ridge": bge_test["hybrid_ridge"],
            "bge_lexical_classifier": bge_test["lexical_classifier"],
            "bge_title_ridge": bge_test["bge_title_ridge"],
            "bge_title_classifier": bge_test["bge_title_classifier"],
            "bge_mean_ensemble": bge_test["mean_ensemble"],
            "bge_worthwhile_probability": bge_test["worthwhile_probability"],
            "bge_nested_priority": bge_submission["priority"],
        }
    )
    oof_features = _numeric_features(oof_features)
    test_features = _numeric_features(test_features)
    ranked_oof = _rank_by_fold(oof_features, fold_ids)
    ranked_test = test_features.rank(method="average", pct=True)

    groups = normalize_title(train["title"]).astype(str)
    empty_groups = groups.eq("")
    groups.loc[empty_groups] = "blank-id-" + train.loc[empty_groups, "id"]
    group_values = groups.to_numpy()
    fold_group_counts = pd.DataFrame(
        {"group": group_values, "fold": fold_ids}
    ).groupby("group")["fold"].nunique()
    if fold_group_counts.gt(1).any():
        raise ValueError("A normalized-title group crosses the archived OOF folds.")

    meta_oof_probability = np.full(len(train), np.nan)
    meta_oof_conditional = np.full(len(train), np.nan)
    meta_oof_gain = np.full(len(train), np.nan)
    plain_gain_oof = np.full(len(train), np.nan)
    for fold in sorted(np.unique(fold_ids)):
        fold_rows = np.flatnonzero(fold_ids == fold)
        splitter = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED + int(fold),
        )
        fold_frame = train.iloc[fold_rows].reset_index(drop=True)
        fold_groups = group_values[fold_rows]
        for meta_train, meta_valid in splitter.split(
            fold_frame,
            labels[fold_rows],
            groups=fold_groups,
        ):
            train_rows = fold_rows[meta_train]
            valid_rows = fold_rows[meta_valid]
            models = _fit_two_heads(
                ranked_oof.iloc[train_rows].reset_index(drop=True),
                labels[train_rows],
            )
            probability, conditional, gain = _predict_two_heads(
                models,
                ranked_oof.iloc[valid_rows].reset_index(drop=True),
            )
            meta_oof_probability[valid_rows] = probability
            meta_oof_conditional[valid_rows] = conditional
            meta_oof_gain[valid_rows] = gain

            plain_gain = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            plain_gain.fit(
                ranked_oof.iloc[train_rows],
                (labels[train_rows] - 1.0) / 4.0,
            )
            plain_gain_oof[valid_rows] = np.clip(
                plain_gain.predict(ranked_oof.iloc[valid_rows]), 0.0, 1.0
            )

    if not all(
        np.isfinite(values).all()
        for values in (
            meta_oof_probability,
            meta_oof_conditional,
            meta_oof_gain,
            plain_gain_oof,
        )
    ):
        raise RuntimeError("Meta-level cross-fit predictions are incomplete.")

    oof_predictions = train[["id", "venue", "Label"]].copy()
    oof_predictions["base_fold"] = fold_ids
    oof_predictions["meta_worthwhile_probability"] = meta_oof_probability
    oof_predictions["meta_conditional_gain"] = meta_oof_conditional
    oof_predictions["meta_expected_gain"] = meta_oof_gain
    oof_predictions["ridge_gain"] = plain_gain_oof
    oof_predictions["bge_mean_ensemble"] = oof_features["bge_mean_ensemble"]
    oof_predictions["bge_nested_priority"] = oof_features["bge_nested_priority"]

    test_venues = set(test["venue"].dropna().astype(str).str.strip())
    eligible = oof_predictions["venue"].astype(str).isin(test_venues).to_numpy()
    eligible_rows = np.flatnonzero(eligible)
    sample_size = 298
    if len(eligible_rows) < sample_size:
        raise ValueError("Not enough test-venue OOF rows for 298-paper resampling.")

    methods = {
        "two_head_meta": meta_oof_gain,
        "one_head_ridge": plain_gain_oof,
        "bge_rank": oof_features["bge_mean_ensemble"].to_numpy(dtype=float),
        "bge_nested_native": oof_features["bge_nested_priority"].to_numpy(
            dtype=float
        ),
    }
    metric_rows: list[dict[str, float | int | str]] = []
    for fold in sorted(np.unique(fold_ids)):
        rows = np.flatnonzero((fold_ids == fold) & eligible)
        for method, scores in methods.items():
            if method == "bge_nested_native":
                priority = scores[rows]
            else:
                priority = _top_fraction_priorities(
                    scores[rows], train.iloc[rows]["id"].to_numpy(), BASE_FRACTION
                )
            metric_rows.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "scope": "test_venues",
                    **compute_competition_score(
                        labels[rows], priority, train.iloc[rows]["id"].to_numpy()
                    ),
                    "selected_fraction": float((priority > 0).mean()),
                }
            )

    rng = np.random.default_rng(SEED)
    sample_rows: list[dict[str, float | int | str]] = []

    for draw in range(resamples):
        sample_positions = rng.choice(
            len(eligible_rows), size=sample_size, replace=False
        )
        rows = eligible_rows[sample_positions]
        sample_ids = train.iloc[rows]["id"].to_numpy()
        for method, scores in methods.items():
            if method == "bge_nested_native":
                priority = scores[rows]
            else:
                priority = _top_fraction_priorities(
                    scores[rows], sample_ids, BASE_FRACTION
                )
            sample_rows.append(
                {
                    "draw": draw,
                    "method": method,
                    **compute_competition_score(
                        labels[rows], priority, sample_ids
                    ),
                }
            )
    resampled = pd.DataFrame(sample_rows)
    resampled_summary = (
        resampled.groupby("method")[["score", "relevance", "coverage"]]
        .agg(["mean", "std", "min", "max"])
    )
    paired_rows = []
    sample_pivot = resampled.pivot(index="draw", columns="method", values="score")
    for baseline in ["bge_rank", "bge_nested_native"]:
        delta = sample_pivot["two_head_meta"] - sample_pivot[baseline]
        paired_rows.append(
            {
                "comparison": f"two_head_meta - {baseline}",
                "mean_delta": float(delta.mean()),
                "median_delta": float(delta.median()),
                "q05_delta": float(delta.quantile(0.05)),
                "q95_delta": float(delta.quantile(0.95)),
                "win_fraction": float((delta > 0).mean()),
            }
        )
    paired_summary = pd.DataFrame(paired_rows)
    fold_metrics = pd.DataFrame(metric_rows)

    final_models = _fit_two_heads(ranked_oof, labels)
    test_probability, test_conditional, test_gain = _predict_two_heads(
        final_models, ranked_test
    )
    if not 1 <= top_k <= len(test):
        raise ValueError(f"top-k must be between 1 and {len(test)}.")
    priorities = _top_fraction_priorities(
        test_gain, test["id"].to_numpy(), top_k / len(test)
    )
    submission = pd.DataFrame({"id": test["id"], "priority": priorities})

    experiment_dir = ROOT / "results" / "experiments" / "two_head_meta_stack"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, float_format="%.12g")
    row_count = validate_submission(output, ROOT / "data" / "Test.csv")
    oof_predictions.to_csv(
        experiment_dir / "oof_meta_predictions.csv", index=False, float_format="%.9g"
    )
    fold_metrics.to_csv(experiment_dir / "oof_fold_metrics.csv", index=False)
    resampled.to_csv(experiment_dir / "paired_298_resamples.csv", index=False)
    paired_summary.to_csv(experiment_dir / "paired_delta_summary.csv", index=False)
    resampled_summary.to_csv(experiment_dir / "resample_summary.csv")
    test_scores = pd.DataFrame(
        {
            "id": test["id"],
            "worthwhile_probability": test_probability,
            "conditional_gain": test_conditional,
            "expected_gain": test_gain,
            "priority": priorities,
        }
    )
    test_scores.to_csv(
        experiment_dir / "test_meta_scores.csv", index=False, float_format="%.9g"
    )

    abstract_audit: dict[str, object] = {
        "included_in_meta_model": False,
        "reason": "Abstract OOF folds differ from BGE folds; no nested base predictions are retained to align them leak-safely.",
    }
    if abstract_archive is not None and abstract_archive.exists():
        abstract_oof = _read_csv_from_zip(
            abstract_archive,
            "runs/abstract_specter_v3/1f77492bf263/oof_abstract_multiseed.csv",
        )
        abstract_matches = _read_csv_from_zip(
            abstract_archive,
            "runs/abstract_specter_v3/abstract_matches.csv",
        )
        abstract_oof = abstract_oof.set_index("id").loc[train_ids].reset_index()
        matching_folds = int(
            np.sum(abstract_oof["fold"].to_numpy() == fold_ids)
        )
        abstract_audit.update(
            {
                "oof_rows": int(len(abstract_oof)),
                "matching_outer_fold_rows": matching_folds,
                "matching_outer_fold_fraction": float(
                    matching_folds / len(abstract_oof)
                ),
                "matched_abstract_count": int(
                    abstract_matches["abstract"].fillna("").str.len().ge(100).sum()
                ),
                "abstract_row_count": int(len(abstract_matches)),
                "matched_abstract_fraction": float(
                    abstract_matches["abstract"].fillna("").str.len().ge(100).mean()
                ),
                "abstract_oof_archive": str(abstract_archive),
            }
        )

    manifest = {
        "method": "two-head logistic worthwhile probability times conditional-gain ridge",
        "feature_families": ["BGE lexical/title OOF base-model predictions"],
        "feature_count": len(FEATURES),
        "base_fold_count": int(len(np.unique(fold_ids))),
        "meta_validation": (
            "Four grouped meta folds are generated separately inside each base OOF fold. "
            "Every base prediction in one base fold was produced without any labels from that fold."
        ),
        "excluded_branches": {
            "SPECTER2": "Its saved OOF epoch and threshold were selected using the corresponding validation labels.",
            "abstract SPECTER2": "Its OOF folds differ from BGE folds; aligned nested base predictions were not retained.",
        },
        "selection_fraction": float(top_k / len(test)),
        "selection_count": int((priorities > 0).sum()),
        "test_count": int(row_count),
        "sample_size": sample_size,
        "resamples": int(resamples),
        "resampling_is_descriptive_not_a_hidden-test_confidence_interval": True,
        "abstract_audit": abstract_audit,
        "source_sha256": {
            "train.csv": _sha256(ROOT / "data" / "train.csv"),
            "Test.csv": _sha256(ROOT / "data" / "Test.csv"),
            "bge_archive": _sha256(bge_archive),
        },
        "candidate": str(output),
    }
    (experiment_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nRepeated paired 298-paper OOF samples (descriptive):")
    print(resampled_summary.round(5).to_string())
    print("\nPaired deltas against individual base branches:")
    print(paired_summary.round(5).to_string(index=False))
    print(
        f"\nVALID: {row_count} test IDs; selected {int((priorities > 0).sum())}; "
        f"candidate={output}"
    )
    if abstract_audit.get("matching_outer_fold_fraction") is not None:
        print(
            "Abstract diagnostics:",
            json.dumps(abstract_audit, ensure_ascii=False),
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    downloads = Path.home() / "Downloads"
    parser.add_argument(
        "--bge-archive",
        type=Path,
        default=downloads / "priority_ensemble_results.zip",
    )
    parser.add_argument(
        "--abstract-archive",
        type=Path,
        default=downloads / "abstract_specter_v3_results.zip",
    )
    parser.add_argument("--top-k", type=int, default=333)
    parser.add_argument("--resamples", type=int, default=500)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "submissions"
        / "candidates"
        / "two_head_meta_stack_top333.csv",
    )
    args = parser.parse_args()
    if not args.bge_archive.is_file():
        parser.error(f"BGE result archive not found: {args.bge_archive}")
    abstract_archive = (
        args.abstract_archive if args.abstract_archive.is_file() else None
    )
    run_experiment(
        args.bge_archive,
        abstract_archive,
        args.output,
        args.top_k,
        args.resamples,
    )


if __name__ == "__main__":
    main()
