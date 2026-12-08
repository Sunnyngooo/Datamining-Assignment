"""Evaluate the SPECTER2 coverage classifier as a shortlist selector."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from cav_lics_margin import assess, policies, rank_fraction, summarize
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from shortlist_verifier import fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "coverage_kaggle_output"
SEEDS = (42, 137)
TRIALS = ("focused_rank_mix", "focused_guarded", "coverage_rank_mix")


def read_results(folder, train, test, folds):
    files = {f"coverage_fold{i}.npz" for i in range(1, 6)}
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["files"]) != files or manifest["target"] != "Label > 1":
        raise ValueError("Coverage manifest does not match the expected model and folds")
    values = np.full(len(train), np.nan)
    by_fold = []
    for fold in range(1, 6):
        held = folds == fold
        path = folder / f"coverage_fold{fold}.npz"
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["valid_ids"], train.id[held])
            np.testing.assert_array_equal(data["test_ids"], test.id)
            for key, size in (("valid", int(held.sum())), ("test", len(test))):
                scores = data[key]
                if scores.shape != (size,) or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
                    raise ValueError(f"Invalid probability array in {path.name}")
            values[held] = data["valid"]
            by_fold.append(data["test"])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete OOF predictions")
    return values, np.mean(by_fold, axis=0)


def additional(ids, raw, rank, binary, original_probability, _ordinal):
    return {
        "coverage_only": make_priority(ids, binary, rank),
        "coverage_rank_mix": make_priority(ids, .80 * rank_fraction(raw) + .20 * rank_fraction(binary), rank),
        "original_probability_mix": make_priority(
            ids, .80 * rank_fraction(raw) + .20 * rank_fraction(original_probability), rank
        ),
    }


def probability_quality(train, folds, raw, baseline, specialist):
    high_priority_band = np.zeros(len(train), dtype=bool)
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        order = rows[np.lexsort((train.id.iloc[rows].to_numpy(dtype=str), -raw[rows]))]
        cutoff, window = round(len(rows) * 358 / 596), round(len(rows) * .10)
        high_priority_band[order[cutoff-window:cutoff+window]] = True
    subsets = {
        "all_test_venues": train.venue.isin(["cav", "lics", "kr", "lpnmr"]).to_numpy(),
        "cav_lics": train.venue.isin(["cav", "lics"]).to_numpy(),
        "cav_lics_cutoff_band": high_priority_band & train.venue.isin(["cav", "lics"]).to_numpy(),
    }
    labels = train.Label.to_numpy() > 1
    return pd.DataFrame([
        {"scope": name, "method": method, "rows": int(mask.sum()),
         "auc": roc_auc_score(labels[mask], score[mask]), "brier": brier_score_loss(labels[mask], score[mask])}
        for name, mask in subsets.items()
        for method, score in (("original_worthwhile_head", baseline), ("specialist", specialist))
    ])


def choose_trial(report):
    eligible = []
    for name in TRIALS:
        row = report.loc[report.method.eq(name)]
        matched = row.loc[row.scope.eq("venue_matched")]
        ordinary = row.loc[row.scope.eq("unstratified")]
        strict = row.loc[row.scope.eq("strict_fold")]
        if (matched.delta.gt(0).all() and ordinary.delta.ge(0).all() and matched.coverage.gt(
            report.loc[(report.method == "upper_tail_reference") & report.scope.eq("venue_matched"), "coverage"].to_numpy()
        ).all() and matched.wins_when_changed.ge(.55).all() and strict.nonlosses.ge(3).all() and strict.wins.ge(1).all()):
            eligible.append(name)
    ranks = report.loc[report.scope.eq("venue_matched")].groupby("method").delta.mean()
    return max(eligible, key=ranks.get, default=None), eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUT / "coverage_results")
    args = parser.parse_args()
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    binary_oof, binary_test = read_results(args.outputs, train, test, folds)
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    verifier_oof, verifier_test, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernel_oof, kernel_test)
    oof_signals = (raw_oof, raw_oof + .20 * verifier_oof[:, 1], binary_oof, title_oof[:, 1], ordinal_oof)
    test_signals = (raw_test, raw_test + .20 * verifier_test[:, 1], binary_test, title_test.mean(axis=0)[:, 1], ordinal_test)
    ids = test.id.to_numpy(dtype=str)
    priorities = policies(ids, test.venue.to_numpy(), *test_signals)
    priorities.update(additional(ids, *test_signals))
    require_reference_matches(priorities, ids)
    details = pd.concat([assess(train, test, oof_signals, held, seed, additional=additional) for seed in SEEDS],
                        ignore_index=True)
    report = summarize(details)
    quality = probability_quality(train, folds, raw_oof, title_oof[:, 1], binary_oof)
    OUTPUT.mkdir(exist_ok=True)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    report.to_csv(OUTPUT / "summary.csv", index=False)
    quality.to_csv(OUTPUT / "probability_quality.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)
    chosen, eligible = choose_trial(report)
    baseline = priorities["upper_tail_reference"]
    candidate = None
    if chosen and all(not np.array_equal(priorities[chosen], priorities[ref]) for ref in REFERENCES):
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_binary_{chosen}_top358_trial.csv"
        proposal = pd.DataFrame({"id": ids, "priority": priorities[chosen]})
        assert proposal.priority.gt(0).sum() == 358
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposal)
        else:
            proposal.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    swaps = {name: int(np.count_nonzero((priority > 0) & (baseline == 0))) for name, priority in priorities.items()}
    decision = {"candidate": str(candidate) if candidate else None, "eligible": eligible, "test_swaps": swaps,
                "baseline_sha256": sha256(REFERENCES["upper_tail_reference"].read_bytes()).hexdigest()}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(quality.round(5).to_string(index=False))
    cols = ["seed", "scope", "method", "score", "delta", "coverage", "wins", "changed_pairs", "net_target_worthwhile"]
    print(report.loc[report.method.isin([*TRIALS, "upper_tail_reference", "original_probability_mix", "coverage_only"]),
                     cols].round(5).to_string(index=False))
    print(decision)


if __name__ == "__main__":
    main()
