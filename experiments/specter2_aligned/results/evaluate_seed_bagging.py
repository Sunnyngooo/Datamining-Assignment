"""Evaluate the seed-bagged abstract-teacher champion against the submitted 0.67191 CSV.

No weight, cutoff or coefficient is tuned here: the champion formula from
``abstract_distillation.policies`` is reused verbatim and only the number of MLP
training seeds behind ``title_control`` / ``with_abstract_teacher`` changes.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import abstract_distillation as distill
from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate import ROOT
from evaluate_consensus_and_authors import ABSTRACT, HERE, UPPER, priority_order
from evaluate_daily_shortlist import evaluate_train
from shortlist_verifier import TEST_CSV, make_priority, validate_submission

OUTPUT = HERE / "seed_bagging_20261208"
CANDIDATES = ROOT / "submissions/candidates"
CHAMPION_CSV = CANDIDATES / "aligned_specter_with_abstract_teacher_abstract_top358_trial.csv"
CHAMPION_SHA = None  # filled from file, checked against Kaggle audit below
MODES = ("title_control", "with_abstract_teacher")
EVAL_SEEDS = ((90001, 90011), (90019, 90023), (90031, 90037), (90053, 90059))


def champion(existing, grades):
    """Same arithmetic as abstract_distillation.policies for mode with_abstract_teacher on ABSTRACT."""
    change = grades["with_abstract_teacher"] - grades["title_control"]
    change_gain = change @ distill.GAIN
    gate, order = existing[ABSTRACT]
    return (gate + .5 * np.clip(change_gain - .3 * change[:, 0], -.12, .12),
            order + .5 * np.clip(change_gain, -.12, .12))


def load_bag(paths, train, test, folds):
    seeds, oof, tst = [], {m: [] for m in MODES}, {m: [] for m in MODES}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["train_ids"], train.id.to_numpy(dtype=str))
            np.testing.assert_array_equal(data["test_ids"], test.id.to_numpy(dtype=str))
            np.testing.assert_array_equal(data["folds"], folds)
            seeds.extend(data["seeds"].tolist())
            for m in MODES:
                oof[m].append(data[f"oof_{m}"].astype(np.float64))
                tst[m].append(data[f"test_{m}"].astype(np.float64))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seeds across bags")
    oof = {m: np.concatenate(v) for m, v in oof.items()}          # (S, n, 5)
    tst = {m: np.concatenate(v) for m, v in tst.items()}          # (S, 5 folds, n_test, 5)
    return np.array(seeds), oof, tst


def subset_grades(oof, tst, index):
    return ({m: oof[m][index].mean(0) for m in MODES}, {m: tst[m][index].mean((0, 1)) for m in MODES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags", nargs="+", required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    train, test, folds, oof, deployed, held = prepare_grade_prior_policies()
    ids = test.id.to_numpy(dtype=str)

    # 1. Rebuild the submitted champion from the cached two-seed grades and check it byte-for-byte.
    with np.load(HERE / "shortlist_20261207/distillation_grades.npz", allow_pickle=False) as data:
        cached_oof = {m: data[f"oof_{m}"] for m in distill.MODES}
        cached_test = {m: data[f"test_{m}"] for m in distill.MODES}
    base_oof = {ABSTRACT: oof[ABSTRACT], UPPER: oof[UPPER]}
    base_test = {ABSTRACT: deployed[ABSTRACT], UPPER: deployed[UPPER]}
    champ_oof, champ_test = champion(base_oof, cached_oof), champion(base_test, cached_test)
    champ_priority = make_priority(ids, *champ_test)
    submitted = pd.read_csv(CHAMPION_CSV, dtype={"id": str})
    np.testing.assert_array_equal(submitted.id, ids)
    np.testing.assert_array_equal(submitted.priority, champ_priority)
    print("Champion 0.67191 reproduced exactly from cached grades")

    seeds, bag_oof, bag_test = load_bag([OUTPUT / f"seeds_{b}.npz" for b in args.bags], train, test, folds)
    S = len(seeds)
    print(f"Bag has {S} training seeds")
    orig = [i for i, s in enumerate(seeds) if s in (42, 123)]
    if len(orig) == 2:
        g_oof, g_test = subset_grades(bag_oof, bag_test, orig)
        diff = max(np.abs(g_oof[m] - cached_oof[m]).max() for m in MODES)
        p = make_priority(ids, *champion(base_test, g_test))
        print(f"Re-run seeds 42/123: max |grade diff| vs cache {diff:.2e}, test swaps vs champion "
              f"{int(((p > 0) & (champ_priority == 0)).sum())}")

    # 2. Stability on test: how much does the 358 shortlist move between random 2-seed fits?
    full_oof, full_test = subset_grades(bag_oof, bag_test, np.arange(S))
    full_policy_test = champion(base_test, full_test)
    full_priority = make_priority(ids, *full_policy_test)
    rng = np.random.default_rng(20261208)
    pair_swaps, pair_vs_champ = [], []
    for _ in range(300):
        pick = rng.choice(S, size=2, replace=False)
        _, t = subset_grades(bag_oof, bag_test, pick)
        p = make_priority(ids, *champion(base_test, t))
        pair_swaps.append(int(((p > 0) & (full_priority == 0)).sum()))
    half_swaps = []
    for _ in range(100):
        pick = rng.permutation(S)
        a, b = pick[:S // 2], pick[S // 2:]
        pa = make_priority(ids, *champion(base_test, subset_grades(bag_oof, bag_test, a)[1]))
        pb = make_priority(ids, *champion(base_test, subset_grades(bag_oof, bag_test, b)[1]))
        half_swaps.append(int(((pa > 0) & (pb == 0)).sum()))
    abstract_priority = make_priority(ids, *deployed[ABSTRACT])
    stability = dict(
        seeds=S,
        champion_vs_full_bag_swaps=int(((champ_priority > 0) & (full_priority == 0)).sum()),
        champion_vs_full_bag_priority_changed=int((champ_priority != full_priority).sum()),
        two_seed_vs_full_bag_swaps_mean=float(np.mean(pair_swaps)),
        two_seed_vs_full_bag_swaps_p90=float(np.quantile(pair_swaps, .9)),
        half_bag_vs_half_bag_swaps_mean=float(np.mean(half_swaps)),
        full_bag_vs_compact_abstract_swaps=int(((full_priority > 0) & (abstract_priority == 0)).sum()),
        champion_vs_compact_abstract_swaps=int(((champ_priority > 0) & (abstract_priority == 0)).sum()),
    )
    print(json.dumps(stability, indent=2))

    # 3. OOF comparison on labelled rows only, champion as the reference.
    policies = {"champion_0.67191": champ_oof, "seed_bag_full": champion(base_oof, full_oof),
                "compact_abstract_0.66851": oof[ABSTRACT], "upper_tail_0.66879": oof[UPPER]}
    reports = []
    for label, eval_seeds in zip(("A", "B", "C", "D"), EVAL_SEEDS):
        _, report = evaluate_train(train, held, policies, seeds=eval_seeds, reference="champion_0.67191")
        reports.append(report.assign(evaluation=label))
    report = pd.concat(reports, ignore_index=True)
    OUTPUT.mkdir(exist_ok=True)
    report.to_csv(OUTPUT / "summary.csv", index=False)
    wide = report.pivot_table(index="method", columns="scope", values="delta", aggfunc="mean")
    wins = report.pivot_table(index="method", columns="scope", values="win_fraction", aggfunc="mean")
    print("Mean delta vs champion (4 evaluation seed pairs):\n", wide.round(5).to_string())
    print("Mean win fraction:\n", wins.round(3).to_string())
    per_eval = report.loc[report.method.eq("seed_bag_full")].pivot(index="evaluation", columns="scope", values="delta")
    print("seed_bag_full delta per evaluation:\n", per_eval.round(5).to_string())

    decision = dict(stability=stability, bags=args.bags, training_seeds=seeds.tolist(),
                    mean_delta=wide.loc["seed_bag_full"].to_dict(), mean_win=wins.loc["seed_bag_full"].to_dict(),
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if args.export:
        path = CANDIDATES / f"aligned_specter_abstract_teacher_seedbag{S}_top358_trial.csv"
        frame = pd.DataFrame(dict(id=ids, priority=full_priority))
        assert sorted(frame.priority[frame.priority > 0]) == list(range(1, 359))
        frame.to_csv(path, index=False)
        validate_submission(path, TEST_CSV)
        decision.update(file=path.relative_to(ROOT).as_posix(), sha256=sha256(path.read_bytes()).hexdigest(),
                        ranking_sha256=sha256("\n".join(priority_order(full_priority, ids)).encode()).hexdigest())
        print("Exported", path)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
