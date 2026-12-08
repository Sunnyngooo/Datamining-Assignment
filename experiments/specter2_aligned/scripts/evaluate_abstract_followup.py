"""Measure fixed follow-up policies against the submitted abstract champion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate_grade_priors import prepare_grade_prior_policies
from calibrate_cutoff_teacher import calibrate, calibrated_policies
from evaluate_consensus_and_authors import ABSTRACT, UPPER, priority_order
from evaluate_daily_shortlist import AUTHOR, CANDIDATES, SCOPES, evaluate_train, load_policies, signed_agreement
from evaluate_grade_distribution import GAIN, validate_probabilities
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from train_privileged_abstract import MODES, OUTPUT


CHAMPION = "with_abstract_teacher_abstract"
RPS = "ranked_probability_abstract"
SEEDS = ((33029, 46589), (61343, 71263))


def correction(control, other):
    change = other.astype(float) - control
    gain = change @ GAIN
    return .5 * np.clip(gain - .30 * change[:, 0], -.12, .12), .5 * np.clip(gain, -.12, .12)


def apply_increment(anchor, increment):
    return tuple(base + delta for base, delta in zip(anchor, increment))


def followup_policies(base, probabilities):
    champion = base[CHAMPION]
    control = probabilities["semantic_control"].astype(float)
    corrections = {name: correction(control, grades) for name, grades in probabilities.items() if name != "semantic_control"}
    result = {}
    for name, increment in corrections.items():
        result[f"champion_{name}"] = apply_increment(champion, increment)
        result[f"champion_{name}_selection"] = apply_increment(champion, (increment[0], 0.))
    grade = corrections.get("kernel_grade_teacher", corrections["soft_grade_teacher"])
    similarity = corrections["abstract_similarity"]
    result["champion_teacher_agreement"] = apply_increment(champion, tuple(signed_agreement(a, b) for a, b in zip(grade, similarity)))
    author_increment = tuple(a - b for a, b in zip(base[AUTHOR], base[ABSTRACT]))
    rps_increment = tuple(a - b for a, b in zip(base[RPS], base[ABSTRACT]))
    result["champion_author"] = apply_increment(champion, author_increment)
    result["champion_rps"] = apply_increment(champion, rps_increment)
    result["champion_author_rps_agreement"] = apply_increment(champion, tuple(signed_agreement(a, b) for a, b in zip(author_increment, rps_increment)))
    for name, grades in probabilities.items():
        gain = grades @ GAIN
        result[f"student_{name}"] = (gain, gain)
    for reference in (UPPER, ABSTRACT, CHAMPION, AUTHOR, RPS):
        result[reference] = base[reference]
    return result


def load_aligned(train, test, folds, path, methods, keys):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], train.id)
        np.testing.assert_array_equal(archive["test_ids"], test.id)
        np.testing.assert_array_equal(archive["folds"], folds)
        oof, deployed = {}, {}
        for method in methods:
            oof_key, test_key = keys(method)
            oof[method], deployed[method] = archive[oof_key], archive[test_key]
            validate_probabilities(oof[method], len(train))
            validate_probabilities(deployed[method], len(test))
    return oof, deployed


def shortlist(summary):
    trials = summary.loc[summary.method.str.startswith("champion_")]
    wide = trials.pivot(index="method", columns=["evaluation", "scope"], values="delta")
    primary = wide.loc[:, (slice(None), list(SCOPES))]
    wins = trials.loc[trials.scope.isin(SCOPES[:2])].groupby("method").win_fraction.min().rename("min_resample_wins")
    ranking = pd.DataFrame(dict(worst_delta=primary.min(axis=1), mean_delta=primary.mean(axis=1),
                                positive_scopes=primary.gt(0).sum(axis=1))).join(wins)
    ranking["all_positive"] = ranking.positive_scopes.eq(primary.shape[1])
    return ranking.sort_values(["all_positive", "worst_delta", "mean_delta"], ascending=False)


def publish_local(deployed, test, ranking, *, preview):
    ids = test.id.to_numpy(dtype=str)
    baseline = make_priority(ids, *deployed[CHAMPION])
    path = CANDIDATES / f"aligned_specter_{CHAMPION}_top358_trial.csv"
    frame = pd.read_csv(path, dtype={"id": str})
    np.testing.assert_array_equal(frame.id, ids)
    np.testing.assert_array_equal(frame.priority, baseline)
    audit = json.loads((OUTPUT / "kaggle_submission_audit.json").read_text(encoding="utf-8"))
    submitted = {row["ranking_sha256"] for row in audit}
    assert sha256("\n".join(priority_order(baseline, ids)).encode()).hexdigest() in submitted
    details = []
    for method, row in ranking.iterrows():
        priority = make_priority(ids, *deployed[method])
        order = priority_order(priority, ids)
        digest = sha256("\n".join(order).encode()).hexdigest()
        details.append(dict(method=method, duplicate=digest in submitted,
                            swaps=int(((priority > 0) & (baseline == 0)).sum()),
                            changed=int((priority != baseline).sum()), **row.to_dict()))
    scores = pd.DataFrame(details)
    eligible = scores.loc[scores.all_positive & ~scores.duplicate & scores.min_resample_wins.ge(.52)]
    selected = None
    if not preview and not eligible.empty:
        winner = eligible.iloc[0]
        method = winner.method.removeprefix("champion_")
        path = CANDIDATES / f"aligned_specter_abstract_teacher_plus_{method}_top358_trial.csv"
        priority = make_priority(ids, *deployed[winner.method])
        assert sorted(priority[priority > 0]) == list(range(1, 359))
        frame = pd.DataFrame(dict(id=ids, priority=priority))
        if path.exists():
            pd.testing.assert_frame_equal(frame, pd.read_csv(path, dtype={"id": str}))
        else:
            frame.to_csv(path, index=False, mode="x")
        validate_submission(path, TEST_CSV)
        selected = dict(**winner.to_dict(), file=path.relative_to(CANDIDATES.parents[1]).as_posix(),
                        sha256=sha256(path.read_bytes()).hexdigest())
    return scores, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Score the first three fits without exporting a candidate")
    args = parser.parse_args()
    train, test, folds, oof, deployed, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof, deployed, OUTPUT.parent / "shortlist_20261207", probability_available=True)
    new_oof, new_deployed = load_aligned(train, test, folds, OUTPUT / "aligned_predictions.npz", MODES,
                                        lambda mode: (f"oof_{mode}", f"test_{mode}"))
    if not args.preview:
        kernel_oof, kernel_test = load_aligned(train, test, folds, OUTPUT / "kernel_grade_predictions.npz",
                                              ("kernel_grade_teacher",), lambda _: ("oof", "test"))
        new_oof.update(kernel_oof)
        new_deployed.update(kernel_test)
    policies = followup_policies(oof, new_oof)
    test_policies = followup_policies(deployed, new_deployed)
    if not args.preview:
        calibrated_oof, calibrated_test = calibrate(train, test, folds, held)
        policies.update(calibrated_policies(oof[CHAMPION], calibrated_oof))
        test_policies.update(calibrated_policies(deployed[CHAMPION], calibrated_test))
    details, summaries = [], []
    for label, seeds in zip(("primary", "repeat"), SEEDS):
        splits, report = evaluate_train(train, held, policies, seeds=seeds, reference=CHAMPION)
        details.append(splits.assign(evaluation=label))
        summaries.append(report.assign(evaluation=label))
    report = pd.concat(summaries, ignore_index=True)
    ranking = shortlist(report)
    candidates, selected = publish_local(test_policies, test, ranking, preview=args.preview)
    label = "preview_" if args.preview else ""
    pd.concat(details, ignore_index=True).to_csv(OUTPUT / f"{label}paired_scores.csv", index=False)
    report.to_csv(OUTPUT / f"{label}summary.csv", index=False)
    candidates.to_csv(OUTPUT / f"{label}ranking.csv", index=False)
    (OUTPUT / f"{label}decision.json").write_text(json.dumps(dict(selected=selected, seeds=SEEDS,
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()), indent=2) + "\n", encoding="utf-8")
    print(candidates.round(5).to_string(index=False))
    print(selected)


if __name__ == "__main__":
    main()
