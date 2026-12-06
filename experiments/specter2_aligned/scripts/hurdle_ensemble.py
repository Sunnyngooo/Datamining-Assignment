"""Learn separate reading-coverage and conditional-relevance predictions from the encoder ensemble."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate_grade_distribution import GAIN, assess_policies, read_distributions
from shortlist_verifier import fit_verifier
from src.data.data import load_input

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "hurdle_ensemble"
MODELS = ("hard_pairs_local_output", "scibert_local_output", "grade_distribution_kaggle_output")
MODES = ("hurdle_native", "hurdle35", "hurdle35_with_coverage")
COVERAGE_WEIGHT = .50


def design(title, distribution, venue):
    prob = 1 - distribution[..., 0]
    conditional = (distribution @ GAIN) / prob.clip(1e-6)
    return np.column_stack((title, prob, conditional, distribution[..., 3:].sum(axis=-1), venue))


def fit_hurdle(features, labels):
    worthwhile = labels > 1
    gate = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=1000))
    gain = make_pipeline(StandardScaler(), Ridge(alpha=30))
    gate.fit(features, worthwhile)
    gain.fit(features[worthwhile], (labels[worthwhile] - 1) / 4)
    return gate, gain


def predict_hurdle(model, features):
    gate, gain = model
    probability = gate.predict_proba(features)[:, 1]
    conditional = gain.predict(features).clip(.25, 1)
    return np.column_stack((probability * conditional, probability))


def predict_folds(train, test, folds, held_blocks, title_oof, title_test, model_runs):
    columns = pd.get_dummies(pd.concat([train.venue, test.venue], ignore_index=True), dtype=float).to_numpy()
    dist_oof = np.stack([run[0] for run in model_runs], axis=1)
    dist_test = np.stack([run[1] for run in model_runs], axis=2)
    labels = train.Label.to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    features = design(title_oof, dist_oof, columns[:len(train)])
    oof = np.full((len(train), 2), np.nan)
    test_scores = []
    for fold in range(1, 6):
        held = folds == fold
        for source, valid in held_blocks:
            if source != fold:
                continue
            fit = held.copy()
            fit[valid] = False
            fit &= ~doi.isin(set(doi.iloc[valid]) - {""}).to_numpy()
            oof[valid] = predict_hurdle(fit_hurdle(features[fit], labels[fit]), features[valid])
        deploy = fit_hurdle(features[held], labels[held])
        test_input = design(title_test[fold - 1], dist_test[fold - 1], columns[len(train):])
        test_scores.append(predict_hurdle(deploy, test_input))
    if not np.isfinite(oof).all():
        raise ValueError("Nested calibration did not cover every training ID")
    return oof, np.mean(test_scores, axis=0)


def policies(title, ordinal, upper, expected):
    raw, worthwhile = title.T
    pred_gain, pred_worthwhile = expected.T
    rank = raw + .2 * upper
    ordinal_mix = .8 * raw + .2 * ordinal
    gain_blend = .65 * raw + .35 * pred_gain
    rank_blend = .65 * rank + .35 * pred_gain
    adjusted_gate = gain_blend + .35 * COVERAGE_WEIGHT * (pred_worthwhile - worthwhile)
    return {
        "title_baseline": (raw, raw),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (raw, rank),
        "static_combination": (ordinal_mix, rank),
        "hurdle_native": (pred_gain + COVERAGE_WEIGHT * pred_worthwhile, pred_gain),
        "hurdle35": (gain_blend, rank_blend),
        "hurdle35_with_coverage": (adjusted_gate, rank_blend),
    }


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    model_runs = [read_distributions(HERE / run / "graded_results", train, test, folds, [42]) for run in MODELS]
    stack_oof, stack_test = predict_folds(train, test, folds, held, title_oof, title_test, model_runs)
    oof = policies(title_oof, ordinal_oof, upper_oof[:, 1], stack_oof)
    deployed = policies(title_test.mean(axis=0), ordinal_test, upper_test[:, 1], stack_test)
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "encoder_hurdle", MODES)
    matched = train.venue.isin(test.venue.unique()).to_numpy()
    labels = train.Label.to_numpy()[matched] > 1
    decision.update(configs=[run[2] for run in model_runs], worthwhile_auc=roc_auc_score(labels, stack_oof[matched, 1]))
    pd.DataFrame({"id": train.id, "fold": folds, "gain": stack_oof[:, 0], "p_worthwhile": stack_oof[:, 1]}).to_csv(
        OUTPUT / "oof_predictions.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
