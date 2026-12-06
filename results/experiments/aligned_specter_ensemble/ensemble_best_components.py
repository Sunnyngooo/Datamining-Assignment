"""Compare the strongest selection and ordering components on identical OOF cohorts."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate import ROOT
from residual_ranker import BASELINE_PATH
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "ensemble_best_components"
CANDIDATES = ROOT / "submissions/candidates"
REFERENCES = {
    "title_baseline": BASELINE_PATH,
    "ordinal_reference": CANDIDATES / "aligned_specter80_ordinal20_top358_trial.csv",
    "upper_tail_reference": CANDIDATES / "aligned_specter_upper_tail_rerank_top358_trial.csv",
}
ENSEMBLES = ("ordinal_gate_upper_order", "title_gate_ensemble_order", "ordinal_gate_ensemble_order")
SEEDS = (42, 137)


def policy_scores(title, ordinal, verifier):
    ordinal_mix = .8 * title + .2 * ordinal
    correction = .2 * verifier[:, 1]
    upper_order = title + correction
    mixed_order = ordinal_mix + correction
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (title, upper_order),
        "ordinal_gate_upper_order": (ordinal_mix, upper_order),
        "title_gate_ensemble_order": (title, mixed_order),
        "ordinal_gate_ensemble_order": (ordinal_mix, mixed_order),
    }


def paired_comparisons(details):
    rows = []
    for (seed, scope), block in details.groupby(["seed", "scope"], sort=False):
        pair_axis = "fold" if scope == "strict_fold" else "draw"
        scores = block.groupby([pair_axis, "method"]).score.mean().unstack()
        for name in ENSEMBLES:
            for ref in REFERENCES:
                delta = scores[name] - scores[ref]
                rows.append({"seed": seed, "scope": scope, "method": name, "reference": ref,
                             "mean": scores[name].mean(), "ref_mean": scores[ref].mean(),
                             "delta": delta.mean(), "wins": int(delta.gt(0).sum()), "pairs": len(delta),
                             "win_fraction": delta.gt(0).mean(), "p05_delta": delta.quantile(.05),
                             "p95_delta": delta.quantile(.95)})
    return pd.DataFrame(rows)


def choose_trial(pairs):
    qualified = []
    for name in ENSEMBLES:
        section = pairs.loc[pairs.method.eq(name)]
        venue = section.loc[section.scope.eq("venue_matched") & section.reference.ne("title_baseline")]
        ordinary = section.loc[section.scope.eq("unstratified") & section.reference.ne("title_baseline")]
        strict = section.loc[section.scope.eq("strict_fold") & section.reference.eq("upper_tail_reference")]
        # A submitted trial should offer additive value over each component in
        # venue-matched draws, and avoid a reversal in the other validation views.
        if (venue.delta.gt(0).all() and venue.win_fraction.ge(.50).all() and ordinary.delta.ge(0).all()
                and strict.wins.ge(3).all()):
            qualified.append(name)
    primary = pairs.loc[pairs.scope.eq("venue_matched") & pairs.reference.eq("upper_tail_reference")]
    deltas = primary.groupby("method").delta.mean()
    return max(qualified, key=deltas.get, default=None), qualified


def require_reference_matches(priorities, ids):
    for name, path in REFERENCES.items():
        baseline = pd.read_csv(path, dtype={"id": str})
        np.testing.assert_array_equal(baseline.id, ids)
        np.testing.assert_array_equal(baseline.priority, priorities[name])


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    oof_verifier, test_verifier, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernel_oof, kernel_test)
    oof = policy_scores(raw_oof, ordinal_oof, oof_verifier)
    test_score = policy_scores(raw_test, ordinal_test, test_verifier)
    if not all(np.isfinite(values).all() for policy in (*oof.values(), *test_score.values()) for values in policy):
        raise ValueError("A score vector is missing or nonfinite")
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *policy) for name, policy in test_score.items()}
    require_reference_matches(priorities, ids)

    resamples = []
    summaries = []
    for seed in SEEDS:
        summary, details = compare(train, test, oof, held, seed=seed)
        summaries.append(summary.assign(seed=seed))
        resamples.append(details.assign(seed=seed))
    summary = pd.concat(summaries, ignore_index=True)
    details = pd.concat(resamples, ignore_index=True)
    pairs = paired_comparisons(details)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)

    winner, qualified = choose_trial(pairs)
    candidate = None
    if winner:
        priority = priorities[winner]
        if np.count_nonzero(priority) != 358 or any(np.array_equal(priority, priorities[ref]) for ref in REFERENCES):
            raise ValueError("Trial must contain 358 positive priorities and differ from each available reference")
        candidate = CANDIDATES / f"aligned_specter_{winner}_top358_trial.csv"
        result = pd.DataFrame({"id": ids, "priority": priority})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
        else:
            result.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)

    decision = {
        "candidate": str(candidate) if candidate else None, "qualified": qualified,
        "reference_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in REFERENCES.items()},
        "candidate_sha256": sha256(candidate.read_bytes()).hexdigest() if candidate else None,
        "draw_seeds": list(SEEDS), "test_shortlist_size": 358,
        "trial_criterion": "beats both individual components in two venue-matched and two unstratified samples, "
                           "with at least 50% paired venue-matched wins and three strict fold wins versus upper tail",
    }
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    columns = ["seed", "scope", "method", "reference", "mean", "delta", "wins", "pairs"]
    print(pairs.loc[pairs.reference.ne("title_baseline"), columns].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
