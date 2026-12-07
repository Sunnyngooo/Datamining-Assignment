"""Compare robust policy ensembles and author-masked SPECTER2 on paired OOF lists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from calibrate_grade_priors import prepare_grade_prior_policies
from ensemble_best_components import require_reference_matches
from evaluate import ROOT
from evaluate_grade_distribution import GAIN, confirm_candidate, read_distributions, venue_year_details, write_candidate
from shortlist_verifier import compare, make_priority

HERE = Path(__file__).resolve().parent
UPPER = "upper_tail_reference"
ABSTRACT = "abstract_utility_reliable_year"
PRIOR = "grade_prior_ensemble"
REFERENCES = ("title_baseline", "ordinal_reference", UPPER, "static_combination", ABSTRACT, PRIOR)
SCORED_REFERENCES = (UPPER, ABSTRACT, PRIOR)
SAVED_REFERENCES = {
    ABSTRACT: "aligned_specter_compact_abstract_abstract_utility_reliable_year_top358_trial.csv",
    PRIOR: "aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv",
}
SEEDS = (8191, 15013)
CONFIRM_SEEDS = (25793, 40177)
MATCHED = ("venue_matched", "venue_year_matched")


def consensus(policies):
    gate, order = policies[UPPER]
    stack = np.asarray([policies[name] for name in (UPPER, "static_combination", ABSTRACT, PRIOR)])
    median_gate, median_order = np.median(stack, axis=0)
    return {
        "mean_without_prior": tuple(stack[:3].mean(axis=0)),
        "median_consensus": (median_gate, median_order),
        "median_selection": (median_gate, order),
        "half_median_consensus": ((gate + median_gate) / 2, (order + median_order) / 2),
    }


def author_policies(policies, full, masked):
    gain_full = full @ GAIN
    gain_masked = masked @ GAIN
    mixed = (gain_full + gain_masked) / 2
    correction = .2 * np.clip(gain_masked - gain_full, -.12, .12)
    gate, order = policies[UPPER]
    abstract_gate, abstract_order = policies[ABSTRACT]
    return {
        "author_full": (gain_full, gain_full),
        "author_masked": (gain_masked, gain_masked),
        "author_view_mean": (mixed, mixed),
        "author_view_mean20_upper": (.8 * gate + .2 * mixed, .8 * order + .2 * mixed),
        "author_view_mean20_abstract": (.8 * abstract_gate + .2 * mixed, .8 * abstract_order + .2 * mixed),
        "author_delta20_abstract": (abstract_gate + correction, abstract_order + correction),
    }


def compare_scores(train, test, oof, held, modes, *, seeds=SEEDS, references=SCORED_REFERENCES, priority_builder=None):
    details = []
    for seed in seeds:
        details.append(compare(train, test, oof, held, seed=seed, priority_builder=priority_builder)[1].assign(seed=seed))
        details.append(venue_year_details(train, test, oof, seed, priority_builder=priority_builder))
    records = []
    for (seed, scope), items in pd.concat(details, ignore_index=True).groupby(["seed", "scope"]):
        index = "fold" if scope == "strict_fold" else "draw"
        table = items.groupby([index, "method"]).score.mean().unstack()
        for method in (*references, *modes):
            for ref in references:
                delta = table[method] - table[ref]
                records.append(dict(seed=seed, scope=scope, method=method, reference=ref, score=table[method].mean(),
                                    delta=delta.mean(), wins=int(delta.gt(0).sum()), pairs=len(delta)))
    return pd.DataFrame(records)


def qualify(table, modes):
    passed = []
    for method in modes:
        evidence = table.loc[table.method.eq(method)]
        primary = evidence.loc[evidence.scope.eq("venue_matched") & evidence.reference.eq(UPPER)]
        secondary = evidence.loc[evidence.scope.isin(MATCHED) & evidence.reference.eq(ABSTRACT)]
        broader = evidence.loc[evidence.scope.isin(("venue_year_matched", "unstratified")) & evidence.reference.eq(UPPER)]
        folds = evidence.loc[evidence.scope.eq("strict_fold") & evidence.reference.eq(UPPER)]
        if (len(primary) == len(folds) == len(SEEDS) and len(secondary) == len(broader) == 2 * len(SEEDS)
                and primary.delta.ge(.002).all() and primary.wins.ge(.60 * primary.pairs).all()
                and secondary.delta.gt(0).all() and broader.delta.gt(0).all()
                and folds.delta.gt(0).all() and folds.wins.ge(3).all()):
            passed.append(method)
    return passed


def priority_order(priorities, ids):
    selected = np.flatnonzero(priorities > 0)
    return tuple(ids[selected[np.lexsort((ids[selected], -priorities[selected]))]])


def finish_evaluation(train, test, oof, deployed, held, report, modes):
    report.mkdir(parents=True, exist_ok=True)
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *policy) for name, policy in deployed.items()}
    require_reference_matches(priorities, ids)
    for name, filename in SAVED_REFERENCES.items():
        saved = pd.read_csv(ROOT / "submissions/candidates" / filename, dtype={"id": str})
        np.testing.assert_array_equal(saved.id, ids)
        np.testing.assert_array_equal(saved.priority, priorities[name])
    baseline = priority_order(priorities[UPPER], ids)
    orders = {method: priority_order(priority, ids) for method, priority in priorities.items()}
    known = {}
    for path in sorted((ROOT / "submissions").glob("*/*.csv")):
        frame = pd.read_csv(path, dtype={"id": str}).set_index("id")
        if frame.index.is_unique and set(frame.index) == set(ids) and "priority" in frame:
            known.setdefault(priority_order(frame.loc[ids, "priority"].to_numpy(), ids), path.name)
    changes = pd.DataFrame([dict(method=name, replaced=len(set(baseline) - set(order)),
                                 moved=sum(left != right for left, right in zip(baseline, order)),
                                 same_as=known.get(order, "")) for name, order in orders.items()])
    changes.to_csv(report / "test_changes.csv", index=False)
    pairs = compare_scores(train, test, oof, held, modes)
    pairs.to_csv(report / "paired_comparisons.csv", index=False)
    qualified = qualify(pairs, modes)
    already_saved = changes.set_index("method").same_as
    ranking = pairs.loc[pairs.scope.eq("venue_matched") & pairs.reference.eq(UPPER)].groupby("method").delta.mean()
    eligible = [name for name in qualified if not already_saved[name]
                or already_saved[name] == f"aligned_specter_{name}_top358_trial.csv"]
    eligible.sort(key=ranking.get, reverse=True)
    candidate = None
    candidate_method = None
    confirmed = []
    for name in eligible:
        evidence = confirm_candidate(train, test, oof, held, name, SCORED_REFERENCES, CONFIRM_SEEDS)
        confirmed.append(evidence.assign(method=name))
        sample = evidence.loc[evidence.scope.isin(MATCHED) & evidence.reference.isin((UPPER, ABSTRACT))]
        if sample.delta.gt(0).all():
            candidate = write_candidate(ids, priorities, name, "specter")
            candidate_method = name
            break
    if confirmed:
        pd.concat(confirmed, ignore_index=True).to_csv(report / "confirmation.csv", index=False)
    decision = dict(candidate=candidate.relative_to(ROOT).as_posix() if candidate else None, qualified=qualified,
                    comparison_seeds=SEEDS, resampling_confirmation_seeds=CONFIRM_SEEDS,
                    baseline_sha256=sha256((ROOT / "submissions/candidates/aligned_specter_upper_tail_rerank_top358_trial.csv").read_bytes()).hexdigest())
    if candidate:
        decision["candidate_method"] = candidate_method
        decision["candidate_sha256"] = sha256(candidate.read_bytes()).hexdigest()
    print(pairs.loc[pairs.reference.eq(UPPER)].round(5).to_string(index=False))
    print(changes.to_string(index=False))
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--author-source", type=Path, help="Directory containing author-dropout grade NPZ files")
    args = parser.parse_args()
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    oof = {key: original_oof[key] for key in REFERENCES}
    deployed = {key: original_test[key] for key in REFERENCES}
    oof.update(consensus(oof))
    deployed.update(consensus(deployed))
    config = None
    diagnostics = []
    if args.author_source:
        full, full_test, config = read_distributions(args.author_source, train, test, folds, [42])
        masked, masked_test, other = read_distributions(args.author_source, train, test, folds, [42], "authorless")
        if config != other or config.get("author_dropout") != .5:
            raise ValueError("Both views must come from the same author-dropout models")
        oof.update(author_policies(oof, full, masked))
        deployed.update(author_policies(deployed, full_test.mean(axis=0), masked_test.mean(axis=0)))
        labels = train.Label.to_numpy()
        for venue in sorted(test.venue.unique()):
            rows = train.venue.eq(venue).to_numpy()
            target = labels[rows]
            for name, scores in (("full", full), ("masked", masked), ("view_mean", (full + masked) / 2)):
                values = scores[rows]
                error = np.sqrt(np.mean(np.square(values @ GAIN - (target - 1) / 4)))
                diagnostics.append(dict(venue=venue, view=name, rows=int(rows.sum()), rmse_gain=error,
                                        auc_worthwhile=roc_auc_score(target > 1, 1 - values[:, 0])))
    modes = tuple(key for key in oof if key not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, args.report, modes)
    decision["author_config"] = config
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(args.report / "author_diagnostics.csv", index=False)
    (args.report / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
