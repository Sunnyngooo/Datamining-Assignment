"""Isolate the value of seeing a verified abstract sentence in the same trained model."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error

from build_submission import TEST_CSV, TRAIN_CSV, load_specter
from confirm_calibrated_candidate import METHOD, make_policies
from evaluate_grade_distribution import GAIN, assess_policies, read_distributions
from fetch_openalex_metadata import previous_matches
from src.data.data import load_input
from venue_year_calibration import fit_adjustments
from venue_year_reliability import revised

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "compact_abstract_delta"
TRAINED = HERE / "compact_abstract_output/graded_results"
MODES = ("compact_title_native", "compact_abstract_native", "compact_mixed20", "abstract_delta_selection",
         "abstract_delta_both", "abstract_delta_reliable_year")
UTILITY_MODES = ("abstract_utility_selection", "abstract_utility_reliable_year")


def augment(policies, title, abstract, worthwhile_delta):
    gate, rank = policies[METHOD]
    reliable_gate, reliable_rank = policies["reliable_year_selection_and_ordering"]
    delta = .25 * np.clip(abstract - title, -.12, .12)
    utility = .25 * np.clip(abstract - title + .5 * worthwhile_delta, -.12, .12)
    mixed = .60 * title + .40 * abstract
    return dict(policies, compact_title_native=(title, title), compact_abstract_native=(abstract, abstract),
                compact_mixed20=(.8 * gate + .2 * mixed, .8 * rank + .2 * mixed),
                abstract_delta_selection=(gate + delta, rank), abstract_delta_both=(gate + delta, rank + delta),
                abstract_delta_reliable_year=(reliable_gate + delta, reliable_rank + delta),
                abstract_utility_selection=(gate + utility, rank + delta),
                abstract_utility_reliable_year=(reliable_gate + utility, reliable_rank + delta))


def prepare_policies():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_model_oof, title_model_test = load_specter(train, test)
    title_oof, title_test, config = read_distributions(TRAINED, train, test, folds, [42], "title")
    abstract_oof, abstract_test, other = read_distributions(TRAINED, train, test, folds, [42], "abstract")
    if config != other:
        raise ValueError("The two views must come from the same model")
    worthwhile_oof = title_oof[:, 0] - abstract_oof[:, 0]
    worthwhile_test = (title_test[:, :, 0] - abstract_test[:, :, 0]).mean(axis=0)
    title_oof, abstract_oof = title_oof @ GAIN, abstract_oof @ GAIN
    title_test, abstract_test = title_test.mean(axis=0) @ GAIN, abstract_test.mean(axis=0) @ GAIN
    match = previous_matches().set_index("id")
    eligible = match.status.eq("matched") & match.title_similarity.ge(.95) & match.abstract.fillna("").str.len().ge(100)
    use_train, use_test = (eligible.loc[data.id].to_numpy() for data in (train, test))
    np.testing.assert_array_equal(title_oof[~use_train], abstract_oof[~use_train])
    np.testing.assert_array_equal(title_test[~use_test], abstract_test[~use_test])

    oof, deployed, held, _ = make_policies(train, test)
    original_oof, original_test, _ = fit_adjustments(train, test, folds, title_model_oof[:, 0], title_model_test[:, :, 0])
    robust_oof, robust_test, _ = fit_adjustments(train, test, folds, title_model_oof[:, 0], title_model_test[:, :, 0],
                                                reliability=True)
    oof = revised(oof, original_oof, robust_oof)
    deployed = revised(deployed, original_test, robust_test)
    oof = augment(oof, title_oof, abstract_oof, worthwhile_oof)
    deployed = augment(deployed, title_test, abstract_test, worthwhile_test)
    mask = use_train & train.venue.isin(test.venue.unique()).to_numpy()
    truth = (train.Label.to_numpy()[mask] - 1) / 4
    metadata = dict(config=config, matched_train=int(use_train.sum()), matched_test=int(use_test.sum()),
                    matched_gain_rmse={"title": mean_squared_error(truth, title_oof[mask]) ** .5,
                                       "compact_abstract": mean_squared_error(truth, abstract_oof[mask]) ** .5})
    return train, test, oof, deployed, held, metadata


def main():
    train, test, oof, deployed, held, metadata = prepare_policies()
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "specter_compact_abstract", (*MODES, *UTILITY_MODES))
    decision.update(metadata)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
