"""Fit venue-year gain adjustments on training folds and apply them to title scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate_grade_distribution import assess_policies
from shortlist_verifier import fit_verifier
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "venue_year_calibration"
SHRINKAGE = 30
KEYS = ["venue", "year"]
MODES = ("half_calibration", "full_calibration")


def year_contrasts(papers, values):
    block = papers[KEYS].assign(gain=values)
    venue_mean = block.groupby("venue").gain.mean()
    stats = block.groupby(KEYS).gain.agg(["mean", "size", "var"])
    stats["contrast"] = stats["mean"] - stats.index.get_level_values("venue").map(venue_mean)
    return stats


def fit_adjustments(train, test, fold_ids, title_oof, title_test, *, target=None, reliability=False):
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    gain = (train.Label.to_numpy() - 1) / 4 if target is None else target
    oof, test_adjustments, tables = np.zeros(len(train)), [], []
    for fold in range(1, 6):
        held = fold_ids == fold
        fit = ~held & ~doi.isin(set(doi[held]) - {""}).to_numpy()
        # Estimate the year effect already present in the model using predictions only.
        query = pd.concat((train.loc[held, KEYS], test[KEYS]), ignore_index=True)
        raw = np.concatenate((title_oof[held], title_test[fold - 1]))
        truth = year_contrasts(train.loc[fit], gain[fit])
        predicted = year_contrasts(query, raw)
        stats = truth.join(predicted[["contrast", "size", "var"]], how="inner", rsuffix="_predicted")
        residual = stats.contrast - stats.contrast_predicted
        shrinkage = stats["size"] / (stats["size"] + SHRINKAGE)
        if reliability:
            error_variance = stats["var"] / stats["size"] + stats.var_predicted / stats.size_predicted
            squared = residual.pow(2)
            shrinkage *= (squared / (squared + error_variance)).fillna(0)
        stats["adjustment"] = shrinkage * residual
        adjust = stats.adjustment.reindex(pd.MultiIndex.from_frame(query)).fillna(0).to_numpy()
        oof[held] = adjust[:held.sum()]
        test_adjustments.append(adjust[held.sum():])
        tables.append(stats.reset_index().assign(fold=fold))
    return oof, np.mean(test_adjustments, axis=0), pd.concat(tables, ignore_index=True)


def policies(raw, ordinal, upper, adjustment):
    rank = raw + .2 * upper
    ordinal_mix = .8 * raw + .2 * ordinal
    return {
        "title_baseline": (raw, raw),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (raw, rank),
        "static_combination": (ordinal_mix, rank),
        "half_calibration": (raw + .5 * adjustment, rank + .5 * adjustment),
        "full_calibration": (raw + adjustment, rank + adjustment),
    }


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test[:, :, 0].mean(axis=0)
    adjustment_oof, adjustment_test, stats = fit_adjustments(train, test, folds, raw_oof, title_test[:, :, 0])
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], adjustment_oof)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], adjustment_test)
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "venue_year", MODES)
    decision["shrinkage_pseudo_count"] = SHRINKAGE
    stats.to_csv(OUTPUT / "fold_adjustments.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
