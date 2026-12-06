"""Compare Hybrid training ablations and Qwen retrieval on the same OOF samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate import ROOT
from evaluate_grade_distribution import GAIN, assess_policies, confirm_candidate, validate_probabilities, write_candidate
from experiments.audits_h1_h2_h3.scripts.evaluate_hybrid_aux import fold_rank, pct_rank
from shortlist_verifier import make_priority
from src.metrics import compute_competition_score

HERE = Path(__file__).resolve().parent
PRIOR = "grade_prior_ensemble"
UPPER = "upper_tail_reference"
REFERENCE = ("title_baseline", "ordinal_reference", UPPER, "static_combination", "abstract_utility_reliable_year", PRIOR)
H_MODES = ("control", "within_venue", "within_venue_iclp35")
Q_MODES = ("knn", "qwen_title", "qwen_neighbors")


def read_predictions(folder, modes, train, test, folds, columns):
    train_scores = {}
    test_scores = {}
    signatures = set()
    for mode in modes:
        train_scores[mode] = np.full((len(train), columns), np.nan)
        fold_scores = []
        for fold in range(1, 6):
            held = folds == fold
            with np.load(folder / f"{mode}_fold{fold}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["valid_ids"], train.id[held])
                np.testing.assert_array_equal(data["test_ids"], test.id)
                signatures.add(data["signature"].item())
                for scores, count in ((data["valid"], int(held.sum())), (data["test"], len(test))):
                    if columns == 5:
                        validate_probabilities(scores, count)
                    elif scores.shape != (count, 2) or not np.isfinite(scores).all() or not np.all((0 <= scores[:, 1]) & (scores[:, 1] <= 1)):
                        raise ValueError(f"Malformed two-head predictions in {mode}/{fold}")
                train_scores[mode][held] = data["valid"]
                fold_scores.append(data["test"])
        test_scores[mode] = np.mean(fold_scores, axis=0, dtype=np.float64)
    if len(signatures) != 1:
        raise ValueError("Paired fits must share one data and trainer signature")
    return train_scores, test_scores, json.loads(signatures.pop())


def hybrid_policies(policies, scores, rank):
    for mode, (gain, worthwhile) in ((key, value.T) for key, value in scores.items()):
        policies[mode + "_gain"] = (gain, gain)
        policies[mode + "_ww8515"] = (.85 * rank(gain) + .15 * rank(worthwhile), gain)
    return policies


def qwen_policies(policies, scores):
    gate, order = policies[UPPER]
    prior_gate, prior_order = policies[PRIOR]
    for mode, distribution in scores.items():
        gain = distribution @ GAIN
        policies[mode + "_native"] = (gain, gain)
        policies[mode + "_20"] = (.8 * gate + .2 * gain, .8 * order + .2 * gain)
        if mode != "knn":
            policies[mode + "_prior20"] = (.8 * prior_gate + .2 * gain, .8 * prior_order + .2 * gain)
    return policies


def qwen_pilot(train, test, folds, oof, source):
    scores = []
    for fold in range(1, 6):
        paths = {mode: source / f"{mode}_fold{fold}.npz" for mode in Q_MODES}
        if not all(path.is_file() for path in paths.values()):
            continue
        held = np.flatnonzero(folds == fold)
        venue_mask = train.venue.iloc[held].isin(test.venue).to_numpy()
        rows = held[venue_mask]
        reference = {key: tuple(x[rows] for x in oof[key]) for key in (UPPER, PRIOR)}
        distributions, signatures = {}, set()
        for mode, path in paths.items():
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["valid_ids"], train.id.iloc[held])
                np.testing.assert_array_equal(data["test_ids"], test.id)
                validate_probabilities(data["valid"], len(held))
                distributions[mode] = data["valid"][venue_mask]
                signatures.add(data["signature"].item())
        if len(signatures) != 1:
            raise ValueError(f"The pilot methods do not share the same configuration for fold {fold}")
        labels = train.Label.iloc[rows].to_numpy()
        ids = train.id.iloc[rows].to_numpy(dtype=str)
        auc = {mode + "_native": roc_auc_score(labels > 1, 1-values[:, 0]) for mode, values in distributions.items()}
        for name, (gate, rank) in qwen_policies(reference, distributions).items():
            metrics = compute_competition_score(labels, make_priority(ids, gate, rank), ids)
            scores.append(dict(fold=fold, papers=len(rows), method=name, auc=auc.get(name), **metrics))
    if not scores:
        raise FileNotFoundError(f"No fold has all three pilot predictions in {source}")
    return pd.DataFrame(scores)


def ablations(detail, modes, experiment):
    pairs = [(name, PRIOR) for name in modes]
    if experiment == "hybrid":
        for suffix in ("_gain", "_ww8515"):
            pairs.extend((left + suffix, right + suffix) for left, right in (
                ("within_venue", "control"), ("within_venue_iclp35", "within_venue")))
        pairs.extend((mode + "_ww8515", mode + "_gain") for mode in H_MODES)
    if experiment == "qwen":
        for suffix in ("_native", "_20"):
            pairs.extend(("qwen_neighbors" + suffix, right + suffix) for right in ("qwen_title", "knn"))
    result = []
    for (seed, scope), items in detail.groupby(["seed", "scope"]):
        index = "fold" if scope == "strict_fold" else "draw"
        table = items.groupby([index, "method"]).score.mean().unstack()
        for candidate, baseline in pairs:
            diff = table[candidate] - table[baseline]
            result.append(dict(seed=seed, scope=scope, method=candidate, baseline=baseline,
                               delta=diff.mean(), wins=int(diff.gt(0).sum()), draws=len(diff)))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("hybrid", "qwen", "knn"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Report available paired Qwen folds without selecting a CSV")
    args = parser.parse_args()
    if args.pilot and args.experiment != "qwen":
        parser.error("--pilot requires the qwen experiment")
    train, test, folds, baseline_oof, baseline_test, held = prepare_grade_prior_policies()
    ids = test.id.to_numpy(dtype=str)
    saved = pd.read_csv(ROOT / "submissions/candidates/aligned_specter_grade_prior_grade_prior_ensemble_top358_trial.csv",
                        dtype={"id": str})
    np.testing.assert_array_equal(saved.id, ids)
    np.testing.assert_array_equal(saved.priority, make_priority(ids, *baseline_test[PRIOR]))
    if args.pilot:
        metrics = qwen_pilot(train, test, folds, baseline_oof, args.source)
        args.report.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(args.report / "fold_diagnostics.csv", index=False)
        print(metrics.round(5).to_string(index=False))
        return
    oof = {key: baseline_oof[key] for key in REFERENCE}
    deployed = {key: baseline_test[key] for key in REFERENCE}
    hybrid = args.experiment == "hybrid"
    modes = H_MODES if hybrid else Q_MODES if args.experiment == "qwen" else ("knn",)
    train_scores, test_scores, config = read_predictions(args.source, modes, train, test, folds, 2 if hybrid else 5)
    if hybrid:
        oof = hybrid_policies(oof, train_scores, lambda x: fold_rank(x, folds))
        deployed = hybrid_policies(deployed, test_scores, pct_rank)
    else:
        oof = qwen_policies(oof, train_scores)
        deployed = qwen_policies(deployed, test_scores)
    tested = tuple(key for key in oof if key not in REFERENCE)
    decision = assess_policies(train, test, oof, deployed, held, args.report, args.experiment, tested, export_candidate=False)
    pair_table = ablations(pd.read_csv(args.report / "paired_scores.csv"), tested, args.experiment)
    pair_table.to_csv(args.report / "ablations.csv", index=False)
    strong = pair_table.query("scope in ['venue_matched', 'venue_year_matched'] and baseline == @PRIOR")
    candidates = [name for name in decision["qualified"] if strong.loc[strong.method.eq(name), "delta"].gt(0).all()]
    ranking = strong.groupby("method").delta.mean()
    winner = max(candidates, key=ranking.get, default=None)
    if winner:
        check = confirm_candidate(train, test, oof, held, winner, (UPPER, PRIOR), (104729, 130363, 174001))
        check.to_csv(args.report / "confirmation.csv", index=False)
        if check.loc[check.scope.ne("strict_fold"), "delta"].gt(0).all():
            priority = {key: make_priority(ids, *value) for key, value in deployed.items()}
            if any(np.array_equal(priority[winner], priority[key]) for key in REFERENCE):
                raise ValueError("Proposed ranking duplicates a reference file")
            decision["candidate"] = str(write_candidate(ids, priority, winner, args.experiment))
    labels = train.Label.to_numpy()
    mask = train.venue.isin(test.venue).to_numpy()
    decision["diagnostics"] = {}
    for mode, values in train_scores.items():
        gain, probability = values.T if hybrid else (values @ GAIN, 1 - values[:, 0])
        decision["diagnostics"][mode] = {"gain_rmse": mean_squared_error((labels[mask]-1)/4, gain[mask])**.5,
                                         "worthwhile_auc": roc_auc_score(labels[mask] > 1, probability[mask])}
    decision.update(config=config, confirmation_policy=winner)
    (args.report / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
