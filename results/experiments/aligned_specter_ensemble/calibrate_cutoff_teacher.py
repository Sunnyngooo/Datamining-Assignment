"""Learn a grouped, cutoff-weighted correction from paired title and teacher scores."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from build_submission import load_specter
from evaluate_grade_distribution import GAIN, validate_probabilities
from fetch_openalex_metadata import doi_keys
from train_privileged_abstract import OUTPUT, remove_duplicates
from src.data.text import normalize_title


def paired_view(path, train, test, folds, name, fields):
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], train.id)
        np.testing.assert_array_equal(data["test_ids"], test.id)
        np.testing.assert_array_equal(data["folds"], folds)
        oof, test_folds = (data[field] for field in fields)
    validate_probabilities(oof, len(train))
    if test_folds.shape != (5, len(test), 5):
        raise ValueError(f"Missing per-fold test probabilities for {name}")
    for predictions in test_folds:
        validate_probabilities(predictions, len(test))
    return oof, test_folds


def extra_features(control, kernel, similarity):
    def delta_features(scores):
        delta = scores - control
        return np.stack((delta @ GAIN, -delta[..., 0]), axis=-1)

    return np.concatenate((delta_features(kernel), delta_features(similarity)), axis=-1)


def fit_delta(base, signals, fit, labels, query_base, query_signals):
    gain = base[fit, 0]
    cutoff = np.quantile(gain, .40)
    scale = max(.08, .5 * np.std(gain))
    weights = .5 + 1.5 * np.exp(-.5 * ((gain - cutoff) / scale) ** 2)
    target = labels[fit]

    def predict(x, query):
        scaler = StandardScaler().fit(x, sample_weight=weights)
        x = scaler.transform(x)
        query = scaler.transform(query)
        worthwhile = LogisticRegression(C=.06, max_iter=200).fit(x, target > 1, sample_weight=weights)
        utility = Ridge(alpha=30.).fit(x, (target - 1) / 4., sample_weight=weights)
        return np.column_stack((utility.predict(query), worthwhile.predict_proba(query)[:, 1]))

    control = predict(base[fit], query_base)
    enhanced = predict(np.column_stack((base[fit], signals[fit])), np.column_stack((query_base, query_signals)))
    return enhanced - control


def calibrate(train, test, folds, held):
    saved = OUTPUT / "aligned_predictions.npz"
    control, control_test = paired_view(saved, train, test, folds, "semantic control",
                                        ("oof_semantic_control", "test_folds_semantic_control"))
    similarity, similarity_test = paired_view(saved, train, test, folds, "abstract similarity",
                                              ("oof_abstract_similarity", "test_folds_abstract_similarity"))
    kernel, kernel_test = paired_view(OUTPUT / "kernel_grade_predictions.npz", train, test, folds,
                                      "kernel teacher", ("oof", "test_folds"))
    oof_features = extra_features(control, kernel, similarity)
    test_features = extra_features(control_test, kernel_test, similarity_test)
    _, raw_oof, raw_test = load_specter(train, test)
    frame = pd.concat((train, test), ignore_index=True)
    meta = pd.get_dummies(frame.venue, dtype=float).to_numpy()
    base = np.column_stack((raw_oof, raw_oof[:, 0] ** 2, meta[:len(train)]))
    test_base = [np.column_stack((values, values[:, 0] ** 2, meta[len(train):])) for values in raw_test]
    labels = train.Label.to_numpy(dtype=int)
    titles = normalize_title(train.title)
    dois = doi_keys(train)
    oof_delta = np.full((len(train), 2), np.nan)
    test_delta = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        for validation_fold, validation in held:
            if validation_fold != fold:
                continue
            fit = remove_duplicates(np.setdiff1d(rows, validation), validation, titles, dois)
            oof_delta[validation] = fit_delta(base, oof_features, fit, labels, base[validation], oof_features[validation])
        test_delta.append(fit_delta(base, oof_features, rows, labels, test_base[fold - 1], test_features[fold - 1]))
    if not np.isfinite(oof_delta).all():
        raise ValueError("Calibration must cover every grouped OOF row")
    return oof_delta, np.stack(test_delta).mean(0)


def calibrated_policies(champion, delta):
    gate, order = champion
    quality, worth = delta.T
    coverage_adjustment = .35 * np.clip(worth, -.12, .12)
    mixed_adjustment = .35 * np.clip(quality + .35 * worth, -.12, .12)
    return {
        "champion_calibrated_worthwhile": (gate + coverage_adjustment, order),
        "champion_calibrated_gain": (gate + mixed_adjustment, order),
        "champion_calibrated_gain_and_order": (gate + mixed_adjustment, order + .35 * np.clip(quality, -.12, .12)),
    }
