"""Strictly anti-overfit evaluation of Colab multi-backbone clean models vs 0.67191 champion.

Pre-registered, zero-tuning blend rules and 6 strict anti-overfit gates:
  1. Within-(venue, year) pairwise accuracy on test-venues beats champion.
  2. Within-(venue, year) pairwise accuracy on CAV+LICS beats champion.
  3. Within-(venue, year) Label>1 AUC on test-venues beats champion.
  4. Positive mean delta across ALL 4 OOF scopes (all_train, balanced_train_venues,
     grouped_folds, year_segments_oof) over 4 independent eval seed pairs, with
     min_resample_wins >= 0.55.
  5. Positive forward-year (2022-2026) OOF delta vs champion.
  6. Unique ranking SHA-256 vs all previously submitted Kaggle CSVs + valid format.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, UPPER, priority_order
from evaluate_daily_shortlist import OUTPUT as SL_OUT, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN, validate_probabilities
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

OUTPUT = HERE / "multibackbone_clean_20261208"
CANDIDATES = ROOT / "submissions/candidates"
CHAMPION = "with_abstract_teacher_abstract"
CHAMPION_CSV = CANDIDATES / f"aligned_specter_{CHAMPION}_top358_trial.csv"
AUDIT_JSON = HERE / "abstract_followup_20261207/kaggle_submission_audit.json"
BACKBONES = ("specter2", "scincl", "scibert")
EVAL_SEEDS = ((92003, 92009), (92033, 92041), (92051, 92077), (92083, 92107))


def load_colab_results(source: Path, train: pd.DataFrame, test: pd.DataFrame, folds: np.ndarray):
    oof, tst = {}, {}
    extract_dir = OUTPUT / "colab_extracted"
    if source.is_file() and source.suffix == ".zip":
        extract_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(source) as zf:
            zf.extractall(extract_dir)
        folder = extract_dir
    else:
        folder = source

    tr_ids = train.id.to_numpy(dtype=str)
    te_ids = test.id.to_numpy(dtype=str)
    for bb in BACKBONES:
        path = folder / f"{bb}_predictions.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["train_ids"].astype(str), tr_ids)
            np.testing.assert_array_equal(data["test_ids"].astype(str), te_ids)
            np.testing.assert_array_equal(data["folds"].astype(int), folds.astype(int))
            oof_p = data["oof_mean"].astype(np.float64)
            tst_p = data["test_mean"].astype(np.float64)
            validate_probabilities(oof_p, len(train))
            validate_probabilities(tst_p, len(test))
            oof[bb] = oof_p
            tst[bb] = tst_p
    return oof, tst


def within_vy_pairwise(df: pd.DataFrame, score: np.ndarray) -> float:
    y = df.Label.to_numpy()
    correct = total = 0.0
    for (_, _), idx in df.groupby(["venue", "year"]).indices.items():
        if len(idx) < 2:
            continue
        yi, si = y[idx], score[idx]
        mask = (yi[:, None] - yi[None, :]) > 0
        if not mask.any():
            continue
        diff_s = si[:, None] - si[None, :]
        correct += float((diff_s[mask] > 0).sum()) + 0.5 * float((diff_s[mask] == 0).sum())
        total += float(mask.sum())
    return correct / total


def within_vy_worth_auc(df: pd.DataFrame, score: np.ndarray) -> float:
    y = (df.Label.to_numpy() > 1).astype(int)
    correct = total = 0.0
    for (_, _), idx in df.groupby(["venue", "year"]).indices.items():
        yi, si = y[idx], score[idx]
        if yi.min() == yi.max():
            continue
        mask = (yi[:, None] - yi[None, :]) > 0
        diff_s = si[:, None] - si[None, :]
        correct += float((diff_s[mask] > 0).sum()) + 0.5 * float((diff_s[mask] == 0).sum())
        total += float(mask.sum())
    return correct / total


def z_align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8) * ref.std() + ref.mean()


def build_policies(champ_pair, bb_probs):
    gate_c, ord_c = champ_pair
    out = {CHAMPION: champ_pair}
    gains = {bb: p @ GAIN for bb, p in bb_probs.items()}
    worths = {bb: 1.0 - p[:, 0] for bb, p in bb_probs.items()}

    for bb in BACKBONES:
        out[f"clean_{bb}"] = (gains[bb], gains[bb])

    eq_prob = sum(bb_probs[bb] for bb in BACKBONES) / len(BACKBONES)
    eq_gain = eq_prob @ GAIN
    eq_worth = 1.0 - eq_prob[:, 0]
    eq_sel = 0.85 * eq_gain + 0.15 * eq_worth
    out["clean_3bb_equal"] = (eq_gain, eq_gain)
    out["clean_3bb_worth15"] = (eq_sel, eq_gain)

    # Pre-registered conservative fixed blends into champion (zero OOF fitting)
    for w_pct in (15, 25, 35, 50):
        w = w_pct / 100.0
        g_aligned = z_align(eq_gain, gate_c)
        o_aligned = z_align(eq_gain, ord_c)
        s_aligned = z_align(eq_sel, gate_c)
        out[f"champ_clean3bb_{w_pct}"] = ((1 - w) * gate_c + w * g_aligned, (1 - w) * ord_c + w * o_aligned)
        out[f"champ_clean3bb_w15_{w_pct}"] = ((1 - w) * gate_c + w * s_aligned, (1 - w) * ord_c + w * o_aligned)

    # Also test adding only non-SPECTER2 diverse backbones (SciNCL + SciBERT)
    div_prob = 0.5 * bb_probs["scincl"] + 0.5 * bb_probs["scibert"]
    div_gain = div_prob @ GAIN
    div_sel = 0.85 * div_gain + 0.15 * (1.0 - div_prob[:, 0])
    for w_pct in (15, 25, 35):
        w = w_pct / 100.0
        out[f"champ_div2bb_{w_pct}"] = (
            (1 - w) * gate_c + w * z_align(div_gain, gate_c),
            (1 - w) * ord_c + w * z_align(div_gain, ord_c),
        )
        out[f"champ_div2bb_w15_{w_pct}"] = (
            (1 - w) * gate_c + w * z_align(div_sel, gate_c),
            (1 - w) * ord_c + w * z_align(div_gain, ord_c),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Path to co3029_multibackbone_clean_results.zip or folder")
    parser.add_argument("--export", action="store_true", help="Export best submission passing all 6 anti-overfit gates")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    # Verify champion reproduction byte-for-byte
    te_ids = test.id.to_numpy(dtype=str)
    champ_priority = make_priority(te_ids, *deployed_base[CHAMPION])
    saved_champ = pd.read_csv(CHAMPION_CSV, dtype={"id": str})
    np.testing.assert_array_equal(saved_champ.id, te_ids)
    np.testing.assert_array_equal(saved_champ.priority, champ_priority)

    bb_oof, bb_test = load_colab_results(args.results, train, test, folds)
    pol_oof = build_policies(oof_base[CHAMPION], bb_oof)
    pol_test = build_policies(deployed_base[CHAMPION], bb_test)

    # Compute anti-overfit structural metrics
    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    fwd = train.year.ge(2022).to_numpy()
    y_tv = train.Label.to_numpy()[tv]
    tr_ids = train.id.to_numpy(dtype=str)
    y_all = train.Label.to_numpy()

    def fwd_score(pair):
        p = make_priority(tr_ids[fwd], pair[0][fwd], pair[1][fwd])
        return compute_competition_score(y_all[fwd], p, tr_ids[fwd])["score"]

    champ_vy_tv = within_vy_pairwise(train.loc[tv], pol_oof[CHAMPION][0][tv])
    champ_vy_cl = within_vy_pairwise(train.loc[cl], pol_oof[CHAMPION][0][cl])
    champ_vy_w1 = within_vy_worth_auc(train.loc[tv], pol_oof[CHAMPION][0][tv])
    champ_fwd = fwd_score(pol_oof[CHAMPION])

    # Run 4 independent OOF evaluation seed pairs
    reps = []
    for label, seeds in zip(("A", "B", "C", "D"), EVAL_SEEDS):
        _, rep = evaluate_train(train, held, pol_oof, seeds=seeds, reference=CHAMPION)
        reps.append(rep.assign(evaluation=label))
    full_rep = pd.concat(reps, ignore_index=True)
    full_rep.to_csv(OUTPUT / "oof_scopes_summary.csv", index=False)

    mean_delta = full_rep.pivot_table(index="method", columns="scope", values="delta", aggfunc="mean")
    min_wins = full_rep.loc[full_rep.scope.isin(["all_train", "balanced_train_venues"])].groupby("method").win_fraction.min()

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    submitted_hashes = {row["ranking_sha256"] for row in audit}

    rows = []
    for name, pair in pol_oof.items():
        vy_tv = within_vy_pairwise(train.loc[tv], pair[0][tv])
        vy_cl = within_vy_pairwise(train.loc[cl], pair[0][cl])
        vy_w1 = within_vy_worth_auc(train.loc[tv], pair[0][tv])
        auc_tv = roc_auc_score(y_tv > 1, pair[0][tv])
        d_fwd = fwd_score(pair) - champ_fwd

        d_all = float(mean_delta.loc[name, "all_train"])
        d_bal = float(mean_delta.loc[name, "balanced_train_venues"])
        d_fld = float(mean_delta.loc[name, "grouped_folds"])
        d_yr = float(mean_delta.loc[name, "year_segments_oof"])
        mw = float(min_wins.loc[name])

        t_prio = make_priority(te_ids, *pol_test[name])
        order = priority_order(t_prio, te_ids)
        r_hash = sha256("\n".join(order).encode()).hexdigest()
        swaps = int(((t_prio > 0) & (champ_priority == 0)).sum())

        g1 = vy_tv > champ_vy_tv
        g2 = vy_cl > champ_vy_cl
        g3 = vy_w1 > champ_vy_w1
        g4 = (d_all > 0) and (d_bal > 0) and (d_fld > 0) and (d_yr > 0) and (mw >= 0.55)
        g5 = d_fwd > 0
        g6 = r_hash not in submitted_hashes
        passed = bool(g1 and g2 and g3 and g4 and g5 and g6)

        rows.append(dict(
            method=name,
            passed_all_6_gates=passed,
            auc_tv=auc_tv,
            d_vy_tv=vy_tv - champ_vy_tv,
            d_vy_cl=vy_cl - champ_vy_cl,
            d_vy_w1=vy_w1 - champ_vy_w1,
            d_all=d_all,
            d_bal=d_bal,
            d_fld=d_fld,
            d_yr=d_yr,
            d_fwd=d_fwd,
            min_win=mw,
            worst_scope=min(d_all, d_bal, d_fld, d_yr),
            mean_scope=np.mean([d_all, d_bal, d_fld, d_yr]),
            swaps=swaps,
            duplicate=not g6,
            ranking_sha256=r_hash,
        ))

    board = pd.DataFrame(rows).sort_values(["passed_all_6_gates", "worst_scope", "mean_scope"], ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    cols = ["method", "passed_all_6_gates", "d_vy_tv", "d_vy_cl", "d_vy_w1", "d_all", "d_bal", "d_fld", "d_yr", "d_fwd", "min_win", "swaps"]
    print(board[cols].round(5).to_string(index=False))

    selected = None
    eligible = board.loc[board.passed_all_6_gates]
    if args.export and not eligible.empty:
        winner = eligible.iloc[0]
        method = winner.method
        out_csv = CANDIDATES / f"aligned_specter_{method}_top358_trial.csv"
        prio = make_priority(te_ids, *pol_test[method])
        assert sorted(prio[prio > 0]) == list(range(1, 359))
        pd.DataFrame({"id": te_ids, "priority": prio}).to_csv(out_csv, index=False)
        validate_submission(out_csv, TEST_CSV)
        selected = dict(
            **winner.to_dict(),
            file=out_csv.relative_to(ROOT).as_posix(),
            sha256=sha256(out_csv.read_bytes()).hexdigest(),
        )
        print("\nEXPORTED VERIFIED ANTI-OVERFIT SUBMISSION:", out_csv)
    elif args.export:
        print("\nNO CANDIDATE PASSED ALL 6 ANTI-OVERFIT GATES — keeping 0.67191 champion.")

    (OUTPUT / "decision.json").write_text(json.dumps(dict(selected=selected, eval_seeds=EVAL_SEEDS), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
