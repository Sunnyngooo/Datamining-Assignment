"""Learn complementary gain from scientific encoders within each original model fold."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_submission import load_specter
from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import (
    ABSTRACT, HERE, REFERENCES, UPPER, author_policies, compare_scores, finish_evaluation, priority_order,
)
from evaluate_grade_distribution import GAIN, read_distributions, write_candidate
from shortlist_verifier import make_priority

OUTPUT = HERE.parent / "results" / "diverse_model_residuals"
BRANCHES = (("hard_pairs_local_output", (42, 123)), ("scibert_local_output", (42,)),
            ("listwise_local_output", (42,)), ("grade_distribution_kaggle_output", (42,)))
SENSITIVITY_SEED = 66553
ENCODER_TRIAL = "encoder_residual_abstract"
AUTHOR_TRIAL = "author_delta20_abstract"
BLEND = "encoder_residual_author_blend"


def feature_views(base, branches):
    average_gain = branches.mean(axis=1) @ GAIN
    # Contrast each auxiliary model against the same fold's title model.
    gain = branches @ GAIN - base[:, :1]
    worth = 1 - branches[:, :, 0] - base[:, 1:]
    top = branches[:, :, 3:].sum(axis=2)
    expanded = np.column_stack((base, gain, worth, top))
    return base, expanded, average_gain


def predict_increment(fit, query, gain, worthwhile):
    base_fit, extra_fit, _ = fit
    base_query, extra_query, _ = query
    targets = np.column_stack((gain, worthwhile))
    control = make_pipeline(StandardScaler(), Ridge(alpha=60)).fit(base_fit, targets)
    # The base model is an offset. Auxiliary branches predict held-out errors rather than replace it.
    residual = targets - control.predict(base_fit)
    correction = make_pipeline(StandardScaler(), Ridge(alpha=60)).fit(extra_fit, residual)
    return correction.predict(extra_query)


def fit_corrections(train, test, folds, held):
    checked, title_train, title_test = load_specter(train, test)
    np.testing.assert_array_equal(checked, folds)
    train_views, test_views, signatures = [], [], {}
    for branch, seeds in BRANCHES:
        oof, deployed, config = read_distributions(HERE / branch / "graded_results", train, test, folds, seeds)
        train_views.append(oof)
        test_views.append(deployed)
        signatures[branch] = config
    original = feature_views(title_train, np.stack(train_views, axis=1))
    query = [feature_views(title_test[i], np.stack([a[i] for a in test_views], axis=1)) for i in range(5)]
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    gain = (train.Label.to_numpy() - 1) / 4
    corrections = np.full((len(train), 2), np.nan)
    rows = np.arange(len(train))
    for fold, valid in held:
        fit = np.flatnonzero((folds == fold) & ~np.isin(rows, valid)
                             & ~doi.isin(set(doi.iloc[valid]) - {""}).to_numpy())
        corrections[valid] = predict_increment(tuple(x[fit] for x in original), tuple(x[valid] for x in original),
                                               gain[fit], gain[fit] > 0)
    test_corrections = []
    for i, view in enumerate(query):
        fit = folds == i + 1
        test_corrections.append(predict_increment(tuple(x[fit] for x in original), view, gain[fit], gain[fit] > 0))
    if not np.isfinite(corrections).all():
        raise ValueError("Some validation rows have no model residual prediction")
    return corrections, np.mean(test_corrections, axis=0), original[2], np.mean([v[2] for v in query], axis=0), signatures


def residual_policies(policies, delta, ensemble):
    gate, order = policies[UPPER]
    abs_gate, abs_order = policies[ABSTRACT]
    gain, coverage = delta.T
    # Preserve most of the original score. The blend and offsets are fixed before scoring.
    risk_adjusted = .5 * np.clip(gain + .3 * coverage, -.10, .10)
    gain_adjusted = .5 * np.clip(gain, -.10, .10)
    return {
        "four_encoder_mean": (ensemble, ensemble),
        "four_encoder_mean20_abstract": (.8 * abs_gate + .2 * ensemble, .8 * abs_order + .2 * ensemble),
        "encoder_residual_upper": (gate + risk_adjusted, order + gain_adjusted),
        "encoder_residual_abstract": (abs_gate + risk_adjusted, abs_order + gain_adjusted),
        "encoder_residual_select": (abs_gate + risk_adjusted, abs_order),
    }


def cutoff_sensitivity(train, test, oof, held, method):
    fixed = {name: oof[name] for name in ("title_baseline", UPPER, ABSTRACT, method)}
    results = []
    for count in (333, 358, 387):
        def priority(_, ids, gate, order):
            return make_priority(ids, gate, order, fraction=count / len(test))

        scores = compare_scores(train, test, fixed, held, (method,), seeds=(SENSITIVITY_SEED,),
                                references=(UPPER, ABSTRACT), priority_builder=priority)
        results.append(scores.loc[scores.method.eq(method)].assign(count=count))
    return pd.concat(results, ignore_index=True)


def compare_author_blend(train, test, folds, oof, deployed, held, author_source):
    full, full_test, config = read_distributions(author_source, train, test, folds, [42])
    masked, masked_test, other = read_distributions(author_source, train, test, folds, [42], "authorless")
    if config != other or config.get("author_dropout") != .5:
        raise ValueError("Both views must come from the same author-dropout models")
    for policies, a, b in ((oof, full, masked), (deployed, full_test.mean(axis=0), masked_test.mean(axis=0))):
        policies[AUTHOR_TRIAL] = author_policies(policies, a, b)[AUTHOR_TRIAL]
        policies[BLEND] = tuple((x + y) / 2 for x, y in zip(policies[ENCODER_TRIAL], policies[AUTHOR_TRIAL], strict=True))

    report = OUTPUT / "author_blend"
    report.mkdir(parents=True, exist_ok=True)
    refs = (UPPER, ABSTRACT, ENCODER_TRIAL, AUTHOR_TRIAL)
    fixed = {name: oof[name] for name in ("title_baseline", *refs, BLEND)}
    seeds = (67957, 69899)
    pairs = compare_scores(train, test, fixed, held, (BLEND,), seeds=seeds, references=refs)
    pairs.to_csv(report / "paired_comparisons.csv", index=False)
    against_components = pairs.loc[pairs.method.eq(BLEND) & pairs.reference.isin((ENCODER_TRIAL, AUTHOR_TRIAL))]
    matched = against_components.loc[against_components.scope.isin(("venue_matched", "venue_year_matched"))]
    strict = against_components.loc[against_components.scope.eq("strict_fold")]
    passes = matched.delta.ge(.0005).all() and matched.wins.gt(.5 * matched.pairs).all() and strict.wins.ge(3).all()
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *deployed[name]) for name in (*REFERENCES, ENCODER_TRIAL, AUTHOR_TRIAL, BLEND)}
    orders = {name: priority_order(p, ids) for name, p in priorities.items()}
    matches = [key for key in orders if key != BLEND and orders[key] == orders[BLEND]]
    candidate = write_candidate(ids, priorities, BLEND, "specter") if passes and not matches else None
    pd.DataFrame({"id": ids, **priorities}).to_csv(report / "test_priorities.csv", index=False)
    decision = dict(seeds=seeds, qualified=bool(passes), duplicate=matches,
                    candidate=candidate.name if candidate else None,
                    replaced_vs_upper=len(set(orders[UPPER]) - set(orders[BLEND])))
    (report / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(pairs.loc[pairs.reference.eq(UPPER)].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-source", type=Path, help="Compare a fixed blend with the trained author-dropout trial")
    args = parser.parse_args()
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    oof = {key: original_oof[key] for key in REFERENCES}
    deployed = {key: original_test[key] for key in REFERENCES}
    residual, test_residual, mean, test_mean, configs = fit_corrections(train, test, folds, held)
    oof.update(residual_policies(oof, residual, mean))
    deployed.update(residual_policies(deployed, test_residual, test_mean))
    if args.author_source:
        compare_author_blend(train, test, folds, oof, deployed, held, args.author_source)
        return
    modes = tuple(name for name in oof if name not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, OUTPUT, modes)
    if decision["candidate"]:
        evidence = cutoff_sensitivity(train, test, oof, held, decision["candidate_method"])
        evidence.to_csv(OUTPUT / "cutoff_sensitivity.csv", index=False)
    decision["source_configs"] = configs
    decision["evaluation_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print({key: decision[key] for key in ("candidate", "qualified")})


if __name__ == "__main__":
    main()
