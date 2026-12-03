"""Evaluate a grouped LambdaRank stack on aligned neural base-model outputs."""

from hashlib import sha256
import json
from pathlib import Path

from lightgbm import LGBMRanker
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import SPECTER_ZIP, TEST_CSV, TRAIN_CSV, Policy, load_specter, priority_for
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, FRACTION, metadata_features, summary_for
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title

OUTPUT = Path(__file__).resolve().parent / "lambda_rank"


def ranks(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def fit_ranker(frame, labels):
    model = LGBMRanker(
        objective="lambdarank", label_gain=[0, 1, 2, 3, 4], lambdarank_truncation_level=150,
        learning_rate=.035, n_estimators=90, num_leaves=7, max_depth=3,
        min_child_samples=28, reg_lambda=8., n_jobs=2,
        random_state=42, deterministic=True, force_col_wise=True, verbosity=-1,
    )
    return model.fit(frame, labels - 1, group=[len(frame)])


def features(meta, title, probability, ordinal):
    return meta.assign(title_gain=title, title_worthwhile=probability, ordinal_gain=ordinal)


def crossfit(train, test, folds, specter_oof, specter_test, ordinal_oof):
    n = len(train)
    meta = metadata_features(pd.concat([train, test], ignore_index=True))
    meta.columns = [f"metadata_{i}" for i in range(meta.shape[1])]
    train_features = features(meta.iloc[:n], specter_oof[:, 0], specter_oof[:, 1], ordinal_oof)
    title_groups = normalize_title(train.title)
    title_groups = title_groups.where(title_groups.ne(""), train.id).to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    labels = train.Label.to_numpy()
    cv_score = np.full(n, np.nan)
    title_rank = np.full(n, np.nan)
    test_rank, test_title_rank = [], []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        title_rank[rows] = ranks(specter_oof[rows, 0])
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        held_scores = np.full(len(rows), np.nan)
        # All stacked features for this block come from base models excluding the
        # same fold. Do not mix their training rows with features from other folds.
        for fit, held in splitter.split(train_features.iloc[rows], labels[rows], title_groups[rows]):
            outer_fit, outer_held = rows[fit], rows[held]
            excluded_doi = set(doi.iloc[outer_held]) - {""}
            outer_fit = outer_fit[~doi.iloc[outer_fit].isin(excluded_doi).to_numpy()]
            model = fit_ranker(train_features.iloc[outer_fit], labels[outer_fit])
            fit_scores = np.sort(model.predict(train_features.iloc[outer_fit]))
            held_predictions = model.predict(train_features.iloc[outer_held])
            # Each split gets its own score scale. Map to its fit CDF; ranking
            # scores from different fits directly would make offsets consequential.
            held_scores[held] = np.searchsorted(fit_scores, held_predictions, side="right") / len(fit_scores)
        cv_score[rows] = ranks(held_scores)
        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["test_ids"], test.id)
            np.testing.assert_array_equal(stored["valid_ids"], train.id.iloc[rows])
            np.testing.assert_allclose(stored["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            ordinal_test = stored["test"]
        test_features = features(meta.iloc[n:], specter_test[fold - 1, :, 0],
                                 specter_test[fold - 1, :, 1], ordinal_test)
        model = fit_ranker(train_features.iloc[rows], labels[rows])
        test_rank.append(ranks(model.predict(test_features)))
        test_title_rank.append(ranks(specter_test[fold - 1, :, 0]))
        print(f"LambdaRank fold {fold}/5 complete", flush=True)
    return cv_score, np.mean(test_rank, axis=0), title_rank, np.mean(test_title_rank, axis=0)


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, s_oof, s_test = load_specter(train, test)
    title_oof, title_test = s_oof[:, 0], s_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, title_oof, title_test)
    rank_oof, rank_test, title_rank, test_title_rank = crossfit(train, test, folds, s_oof, s_test, ordinal_oof)
    scores = {
        "title_baseline": title_oof,
        "title_percentile_baseline": title_rank,
        "ordinal_blend_reference": .8*title_oof + .2*ordinal_oof,
        "lambda_rank": rank_oof,
        "title75_lambda25": .75*title_rank + .25*rank_oof,
    }
    test_scores = .75*test_title_rank + .25*rank_test
    if not all(np.isfinite(values).all() for values in (*scores.values(), test_scores)):
        raise ValueError("Nonfinite ranking scores")
    summary, metrics = summary_for(train, test, folds, scores)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    for scope, frame in metrics.items():
        frame.to_csv(OUTPUT / f"{scope}_scores.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, **scores}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, "title_gain": title_test, "title_percentile": test_title_rank,
                  "lambda_rank": rank_test, "title75_lambda25": test_scores}).to_csv(OUTPUT / "test_scores.csv", index=False)
    evidence = summary.loc[summary.policy.eq("title75_lambda25")].set_index("scope")
    draws = evidence.loc[["venue_matched", "unstratified"]]
    delta_controls = {scope: (data.title75_lambda25 - data.title_percentile_baseline).mean()
                      for scope, data in metrics.items()}
    qualified = (draws.mean_delta.ge(.005) & draws.win_fraction.ge(.70)).all() and evidence.loc["fold", "wins"] >= 4
    qualified = bool(qualified and min(delta_controls.values()) > 0)
    ids = test.id.to_numpy(dtype=str)
    previous = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(previous.id, ids)
    np.testing.assert_array_equal(previous.priority, priority_for(Policy(title_test, title_test, FRACTION), ids))
    candidate = None
    if qualified:
        priority = priority_for(Policy(test_scores, test_scores, FRACTION), ids)
        assert np.count_nonzero(priority) == 358 and not np.array_equal(priority, previous.priority)
        candidate = ROOT / "submissions/candidates/aligned_specter75_lambda25_top358.csv"
        propose = pd.DataFrame({"id": ids, "priority": priority})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), propose)
        else:
            propose.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    (OUTPUT / "decision.json").write_text(json.dumps({
        "candidate": str(candidate) if candidate else None, "qualified": qualified,
        "base_archive_sha256": sha256(SPECTER_ZIP.read_bytes()).hexdigest(),
        "mean_deltas_vs_percentile_control": delta_controls,
        "selection_count": 358, "source_of_labels": "fold-contained grouped meta CV",
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print("Mean delta versus percentile control:", delta_controls)
    print("Candidate:", candidate)


if __name__ == "__main__":
    main()
