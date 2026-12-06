"""Use venue-year label frequencies to adjust complete predicted grade distributions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_submission import load_specter
from compact_abstract_delta import prepare_policies
from evaluate_grade_distribution import GAIN, assess_policies, confirm_candidate, read_distributions

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "venue_year_grade_priors"
MODES = ("grade_prior_title", "grade_prior_ensemble", "grade_prior_select_only")
ABSTRACT = "abstract_utility_reliable_year"


def group_means(papers, values, columns):
    table = papers[columns].reset_index(drop=True).join(pd.DataFrame(values))
    group = table.groupby(columns, sort=False, dropna=False)
    return group[list(range(5))].mean(), group.size()


def adjusted_distribution(fit, truth, query, scores):
    features = ["venue", "year"]
    venue_prior, _ = group_means(fit, truth, ["venue"])
    venue_model, _ = group_means(query, scores, ["venue"])
    cohort_prior, cohort_count = group_means(fit, truth, features)
    cohort_model, query_count = group_means(query, scores, features)
    key = cohort_model.index
    venue = key.get_level_values("venue")
    raw_fit = cohort_prior.reindex(key).fillna(0).to_numpy()
    n_fit = cohort_count.reindex(key, fill_value=0).to_numpy()[:, None]
    model_n = query_count.to_numpy()[:, None]
    global_prior = truth.mean(axis=0)
    venue_fit = venue_prior.reindex(venue).fillna(dict(enumerate(global_prior))).to_numpy()
    venue_fit = .95 * venue_fit + .05 * global_prior
    venue_prediction = venue_model.reindex(venue).to_numpy()
    # Shrink observed proportions and model proportions toward their own venue means.
    target = (n_fit * raw_fit + 30 * venue_fit) / (n_fit + 30)
    predicted = (model_n * cohort_model.to_numpy() + 10 * venue_prediction) / (model_n + 10)
    relative = np.log((target + .01) / (venue_fit + .01)) - np.log((predicted + .01) / (venue_prediction + .01))
    offsets = np.where(n_fit > 0, .5 * np.clip(relative, -.8, .8), 0)
    adjustment = pd.DataFrame(offsets, index=key).loc[pd.MultiIndex.from_frame(query[features])].to_numpy()
    weighted = scores * np.exp(adjustment)
    return weighted / weighted.sum(axis=1, keepdims=True)


def fit_adjustment(train, test, folds, oof, test_by_fold):
    label = np.eye(5)[train.Label.to_numpy() - 1]
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    original = np.zeros_like(oof)
    output = []
    for fold in range(1, 6):
        held = folds == fold
        fit = ~held & ~doi.isin(set(doi[held]) - {""}).to_numpy()
        query = pd.concat((train.loc[held], test), ignore_index=True)
        scores = np.concatenate((oof[held], test_by_fold[fold - 1]))
        shifted = adjusted_distribution(train.loc[fit], label[fit], query, scores) - scores
        original[held] = shifted[:held.sum()]
        output.append(shifted[held.sum():])
    test_delta = np.mean(output, axis=0)
    if not np.isfinite(original).all() or not np.isfinite(test_delta).all():
        raise ValueError("Grade-prior corrections are incomplete")
    return original, test_delta


def adjust(policies, shift):
    gain = shift @ GAIN
    coverage = -shift[:, 0]
    select = .55 * (gain + .35 * coverage)
    rank = .55 * gain
    title_gate, title_order = policies["static_combination"]
    gate, order = policies[ABSTRACT]
    return dict(policies, grade_prior_title=(title_gate + select, title_order + rank),
                grade_prior_ensemble=(gate + select, order + rank), grade_prior_select_only=(gate + select, order))


def prepare_grade_prior_policies():
    train, test, oof, deployed, held, _ = prepare_policies()
    folds, _, _ = load_specter(train, test)
    hard, hard_test, _ = read_distributions(HERE / "hard_pairs_local_output/graded_results", train, test, folds, [42, 123])
    compact, compact_test, _ = read_distributions(HERE / "compact_abstract_output/graded_results", train, test, folds, [42])
    correction, correction_test = fit_adjustment(train, test, folds, .6 * hard + .4 * compact,
                                                  .6 * hard_test + .4 * compact_test)
    return train, test, folds, adjust(oof, correction), adjust(deployed, correction_test), held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="Evaluate the fixed winner on additional OOF partitions")
    args = parser.parse_args()
    train, test, _, oof, deployed, held = prepare_grade_prior_policies()
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "specter_grade_prior", MODES)
    if args.confirm:
        candidate = "grade_prior_ensemble"
        evidence = confirm_candidate(train, test, oof, held, candidate,
                                     ("upper_tail_reference", ABSTRACT), (104729, 130363, 174001))
        evidence.to_csv(OUTPUT / "confirmation.csv", index=False)
        print(evidence.round(5).to_string(index=False))
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
