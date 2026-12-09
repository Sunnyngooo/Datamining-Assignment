"""Evaluate BGE-Large (335M) Dual-View Full-Abstract model on 7 strict anti-overfit gates vs 0.67191 & 0.67213."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"d:\HK261\Data\Datamining-Assignment")
SCRIPTS_EXP = ROOT / "experiments/specter2_aligned/scripts"
RESULTS_EXP = ROOT / "experiments/specter2_aligned/results"
OLD_EXP = ROOT / "results/experiments/aligned_specter_ensemble"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS_EXP))
sys.path.insert(0, str(RESULTS_EXP))

import author_history as ah
import calibrate_grade_priors as cgp
import compact_abstract_delta as cad
import confirm_calibrated_candidate as ccc
import ensemble_calibrated_rank as ecr
import evaluate_consensus_and_authors as eca
import evaluate_daily_shortlist as eds
import shortlist_verifier as sv

cad.HERE = OLD_EXP
cad.TRAINED = OLD_EXP / "compact_abstract_output/graded_results"
cgp.HERE = OLD_EXP
eca.HERE = OLD_EXP
ecr.HERE = OLD_EXP
ccc.HERE = OLD_EXP
ccc.LOCAL_GPU_OUTPUT = OLD_EXP / "venue_weighted_local_gpu"
sv.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
ah.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
SL_OUT = RESULTS_EXP / "shortlist_20261207" if (RESULTS_EXP / "shortlist_20261207/distillation_grades.npz").exists() else OLD_EXP / "shortlist_20261207"
eds.OUTPUT = SL_OUT
eds.HERE = RESULTS_EXP if (RESULTS_EXP / "author_dropout/graded_results").exists() else OLD_EXP

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, priority_order
from evaluate_daily_shortlist import AUTHOR, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN, validate_probabilities
from evaluate_multibackbone_clean import CHAMPION, EVAL_SEEDS, load_colab_results, within_vy_pairwise, within_vy_worth_auc, z_align
from fetch_openalex_metadata import previous_matches
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

OUTPUT = RESULTS_EXP / "bge_large_20261209"
HISTORY_DIR = ROOT / "submissions/history"
GPU_ZIP = OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip"


def zero_shift(delta, mask):
    out = np.zeros_like(delta)
    out[mask] = np.clip(delta[mask] - delta[mask].mean(), -0.15, 0.15)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge", type=Path, default=ROOT / "bge_large_dual.npz")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)
    bb_oof, bb_test = load_colab_results(GPU_ZIP, train, test, folds)

    with np.load(args.bge, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["train_ids"].astype(str), train.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(d["test_ids"].astype(str), test.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(d["folds"].astype(int), folds.astype(int))
        bge_oof_t = d["oof_title"].astype(np.float64)
        bge_oof_a = d["oof_abs"].astype(np.float64)
        bge_te_t = d["test_title"].astype(np.float64)
        bge_te_a = d["test_abs"].astype(np.float64)
        tr_has = d["train_has_abs"].astype(bool)
        te_has = d["test_has_abs"].astype(bool)
        validate_probabilities(bge_oof_t, len(train))
        validate_probabilities(bge_oof_a, len(train))
        validate_probabilities(bge_te_t, len(test))
        validate_probabilities(bge_te_a, len(test))

    m_dir = ROOT / "results/model"
    e345_oof = sum(pd.read_csv(m_dir / f"oof_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4", "e5")) / 3.0
    e345_test = sum(pd.read_csv(m_dir / f"test_raw_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4", "e5")) / 3.0

    with ZipFile(Path.home() / "Downloads/aligned_specter_oof_results.zip") as zf:
        t3_oof = pd.read_csv(zf.open("oof_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_oof = pd.read_csv(zf.open("oof_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        t3_te = pd.read_csv(zf.open("test_raw_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_te = pd.read_csv(zf.open("test_raw_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)

    sp_zabs_oof = zero_shift(a3_oof - t3_oof, tr_has)
    sp_zabs_te = zero_shift(a3_te - t3_te, te_has)

    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    y_tv = train.Label.to_numpy()[tv]

    bt_g = bge_oof_t @ GAIN
    ba_g = bge_oof_a @ GAIN
    bge_dg_oof = zero_shift(ba_g - bt_g, tr_has)
    bge_dg_te = zero_shift((bge_te_a - bge_te_t) @ GAIN, te_has)

    corr_sp = np.corrcoef(bt_g[tv], oof_base[CHAMPION][0][tv])[0, 1]
    print(f"=== BGE-LARGE (335M) STANDALONE DIAGNOSTICS (corr with 0.67191 = {corr_sp:.4f}) ===")
    for nm, sc in [
        ("bge_large_title", bt_g),
        ("bge_large_abs", ba_g),
        ("bge_large_zshift_dual", bt_g + 0.5 * bge_dg_oof),
    ]:
        print(
            f"  {nm:24s}: AUC(TV)={roc_auc_score(y_tv > 1, sc[tv]):.5f} | "
            f"VY-Pair={within_vy_pairwise(train.loc[tv], sc[tv]):.5f} | "
            f"VY-CL={within_vy_pairwise(train.loc[cl], sc[cl]):.5f} | "
            f"VY-W1={within_vy_worth_auc(train.loc[tv], sc[tv]):.5f}"
        )

    def build_cands(pol, bb_p, e345, bt, bdg, sp_zabs):
        champ_g, champ_o = pol[CHAMPION]
        d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]
        g3 = ((bb_p["specter2"] + bb_p["scincl"] + bb_p["scibert"]) / 3.0) @ GAIN
        bge_g = bt @ GAIN
        bge_dual = bge_g + 0.5 * bdg

        ord_067213 = 0.65 * champ_o + 0.35 * z_align(g3, champ_o) + 0.5 * d_auth_o
        return {
            CHAMPION: (champ_g, champ_o),
            "ref_067213": (champ_g, ord_067213),
            # 1. Zero-swap ordering upgrades with BGE-Large 335M
            "ord_bge20_gpu25_auth50": (champ_g, 0.55 * champ_o + 0.25 * z_align(g3, champ_o) + 0.20 * z_align(bge_g, champ_o) + 0.5 * d_auth_o),
            "ord_bge25_gpu25_auth50": (champ_g, 0.50 * champ_o + 0.25 * z_align(g3, champ_o) + 0.25 * z_align(bge_g, champ_o) + 0.5 * d_auth_o),
            "ord_bge20_gpu20_e345_15_zabs20": (champ_g, 0.45 * champ_o + 0.20 * z_align(g3, champ_o) + 0.20 * z_align(bge_dual, champ_o) + 0.15 * z_align(e345, champ_o) + 0.5 * d_auth_o + 0.20 * sp_zabs),
            # 2. Full selection + ordering upgrades with BGE-Large 335M (huge backbone diversity!)
            "both_champ_bge15": (
                0.85 * champ_g + 0.15 * z_align(bge_g, champ_g),
                0.55 * champ_o + 0.25 * z_align(g3, champ_o) + 0.20 * z_align(bge_g, champ_o) + 0.5 * d_auth_o,
            ),
            "both_champ_bge25": (
                0.75 * champ_g + 0.25 * z_align(bge_g, champ_g),
                0.50 * champ_o + 0.25 * z_align(g3, champ_o) + 0.25 * z_align(bge_g, champ_o) + 0.5 * d_auth_o,
            ),
            "both_champ_bge15_gpu15": (
                0.70 * champ_g + 0.15 * z_align(bge_g, champ_g) + 0.15 * z_align(g3, champ_g),
                0.50 * champ_o + 0.25 * z_align(g3, champ_o) + 0.25 * z_align(bge_g, champ_o) + 0.5 * d_auth_o,
            ),
            "both_mega_bge20_gpu15_e345_15_zabs20": (
                0.50 * champ_g + 0.20 * z_align(bge_dual, champ_g) + 0.15 * z_align(g3, champ_g) + 0.15 * z_align(e345, champ_g) + 0.20 * sp_zabs,
                0.45 * champ_o + 0.20 * z_align(bge_dual, champ_o) + 0.20 * z_align(g3, champ_o) + 0.15 * z_align(e345, champ_o) + 0.20 * sp_zabs + 0.5 * d_auth_o,
            ),
            "both_clean_bge25_gpu25_e345_25": (
                0.25 * champ_g + 0.25 * z_align(bge_dual, champ_g) + 0.25 * z_align(g3, champ_g) + 0.25 * z_align(e345, champ_g),
                0.25 * champ_o + 0.25 * z_align(bge_dual, champ_o) + 0.25 * z_align(g3, champ_o) + 0.25 * z_align(e345, champ_o),
            ),
        }

    pol_oof = build_cands(oof_base, bb_oof, e345_oof, bge_oof_t, bge_dg_oof, sp_zabs_oof)
    pol_test = build_cands(deployed_base, bb_test, e345_test, bge_te_t, bge_dg_te, sp_zabs_te)

    fwd = train.year.ge(2022).to_numpy()
    tr_ids, y_all = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    te_ids = test.id.to_numpy(dtype=str)
    c_prio = make_priority(te_ids, *pol_test[CHAMPION])

    def fwd_s(p):
        pr = make_priority(tr_ids[fwd], p[0][fwd], p[1][fwd])
        return compute_competition_score(y_all[fwd], pr, tr_ids[fwd])["score"]

    c_auc = roc_auc_score(y_tv > 1, pol_oof[CHAMPION][0][tv])
    c_vy_tv = within_vy_pairwise(train.loc[tv], pol_oof[CHAMPION][0][tv])
    c_vy_cl = within_vy_pairwise(train.loc[cl], pol_oof[CHAMPION][0][cl])
    c_vy_w1 = within_vy_worth_auc(train.loc[tv], pol_oof[CHAMPION][0][tv])
    c_fwd = fwd_s(pol_oof[CHAMPION])

    reps = []
    for label, seeds in zip(("A", "B", "C", "D"), EVAL_SEEDS):
        _, rep = evaluate_train(train, held, pol_oof, seeds=seeds, reference=CHAMPION)
        reps.append(rep.assign(evaluation=label))
    full = pd.concat(reps, ignore_index=True)
    delta = full.pivot_table(index="method", columns="scope", values="delta", aggfunc="mean")
    wins = full.loc[full.scope.isin(["all_train", "balanced_train_venues"])].groupby("method").win_fraction.min()

    rows = []
    for name, pair in pol_oof.items():
        t_prio = make_priority(te_ids, *pol_test[name])
        d_auc = roc_auc_score(y_tv > 1, pair[0][tv]) - c_auc
        d_vy_tv = within_vy_pairwise(train.loc[tv], pair[0][tv]) - c_vy_tv
        d_vy_cl = within_vy_pairwise(train.loc[cl], pair[0][cl]) - c_vy_cl
        d_vy_w1 = within_vy_worth_auc(train.loc[tv], pair[0][tv]) - c_vy_w1
        d_all = float(delta.loc[name, "all_train"])
        d_bal = float(delta.loc[name, "balanced_train_venues"])
        d_fld = float(delta.loc[name, "grouped_folds"])
        d_yr = float(delta.loc[name, "year_segments_oof"])
        d_fwd = fwd_s(pair) - c_fwd
        mw = float(wins.loc[name])
        swaps = int(((t_prio > 0) & (c_prio == 0)).sum())
        pass_g = (d_all > 0) and (d_bal > 0) and (d_fld > 0) and (d_yr > 0) and (d_fwd > 0) and (mw >= 0.55)
        if swaps > 0:
            pass_g = pass_g and (d_auc > 0) and (d_vy_tv > 0) and (d_vy_cl > 0) and (d_vy_w1 > 0)
        rows.append(dict(
            method=name, pass_g=pass_g, d_auc=d_auc, d_vy_tv=d_vy_tv, d_vy_cl=d_vy_cl, d_vy_w1=d_vy_w1,
            all_tr=d_all, bal=d_bal, fld=d_fld, yr=d_yr, fwd=d_fwd, min_w=mw, swaps=swaps,
        ))

    board = pd.DataFrame(rows).sort_values(["pass_g", "all_tr"], ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    print("\n=== BGE-LARGE (335M) 7-GATE ANTI-OVERFIT LEADERBOARD VS 0.67191 ===")
    print(board.round(5).to_string(index=False))

    if args.export:
        for tag, sub in [
            ("best_ordonly", board.loc[board.pass_g & (board.swaps == 0) & (~board.method.eq("ref_067213"))]),
            ("best_both", board.loc[board.pass_g & (board.swaps > 0)]),
        ]:
            if sub.empty:
                continue
            winner = sub.iloc[0].method
            p = make_priority(te_ids, *pol_test[winner])
            assert sorted(p[p > 0]) == list(range(1, 359))
            out_csv = HISTORY_DIR / f"aligned_specter_bgelarge_{winner}_top358.csv"
            pd.DataFrame({"id": te_ids, "priority": p}).to_csv(out_csv, index=False)
            validate_submission(out_csv, TEST_CSV)
            print(f"\nEXPORTED ({tag}): {out_csv} | SHA256={sha256(out_csv.read_bytes()).hexdigest()[:16]} | swaps={int(sub.iloc[0].swaps)}")


if __name__ == "__main__":
    main()
