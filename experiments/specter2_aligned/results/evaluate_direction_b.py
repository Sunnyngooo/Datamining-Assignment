"""Evaluate Direction B (BGE-Large 335M + SPECTER2 Full-Abstract 256-token Dual-View) on 7 anti-overfit gates."""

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
SCRIPTS_EXP = ROOT / "experiments/specter2_aligned/scripts"
OLD_EXP = ROOT / "results/experiments/aligned_specter_ensemble"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS_EXP))
sys.path.insert(0, str(HERE))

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
SL_OUT = HERE / "shortlist_20261207" if (HERE / "shortlist_20261207/distillation_grades.npz").exists() else OLD_EXP / "shortlist_20261207"
eds.OUTPUT = SL_OUT
eds.HERE = HERE if (HERE / "author_dropout/graded_results").exists() else OLD_EXP

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, priority_order
from evaluate_daily_shortlist import AUTHOR, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN, validate_probabilities
from evaluate_multibackbone_clean import CHAMPION, EVAL_SEEDS, load_colab_results, within_vy_pairwise, within_vy_worth_auc, z_align
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

OUTPUT = HERE / "direction_b_20261209"
HISTORY_DIR = ROOT / "submissions/history"
GPU_ZIP = OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip"


def load_dual(zip_path: Path, train: pd.DataFrame, test: pd.DataFrame, folds: np.ndarray):
    extract = OUTPUT / "extracted"
    extract.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        zf.extractall(extract)

    tr_ids = train.id.to_numpy(dtype=str)
    te_ids = test.id.to_numpy(dtype=str)
    out = {}
    for key in ("bge_large", "specter2_fullabs"):
        with np.load(extract / f"{key}_dual.npz", allow_pickle=False) as d:
            np.testing.assert_array_equal(d["train_ids"].astype(str), tr_ids)
            np.testing.assert_array_equal(d["test_ids"].astype(str), te_ids)
            np.testing.assert_array_equal(d["folds"].astype(int), folds.astype(int))
            ot, oa = d["oof_title"].astype(np.float64), d["oof_abs"].astype(np.float64)
            tt, ta = d["test_title"].astype(np.float64), d["test_abs"].astype(np.float64)
            validate_probabilities(ot, len(train))
            validate_probabilities(oa, len(train))
            validate_probabilities(tt, len(test))
            validate_probabilities(ta, len(test))
            out[key] = dict(
                oof_title=ot, oof_abs=oa, test_title=tt, test_abs=ta,
                tr_has=d["train_has_abs"].astype(bool), te_has=d["test_has_abs"].astype(bool),
            )
    return out


def zero_shift_delta(p_abs, p_title, has_mask):
    g_delta = (p_abs - p_title) @ GAIN
    w_delta = p_title[:, 0] - p_abs[:, 0]
    out_g = np.zeros_like(g_delta)
    out_w = np.zeros_like(w_delta)
    out_g[has_mask] = np.clip(g_delta[has_mask] - g_delta[has_mask].mean(), -0.15, 0.15)
    out_w[has_mask] = np.clip(w_delta[has_mask] - w_delta[has_mask].mean(), -0.15, 0.15)
    return out_g, out_w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Path to co3029_direction_b_fullabs_results.zip")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)
    bb_oof, bb_test = load_colab_results(GPU_ZIP, train, test, folds)
    dual = load_dual(args.results, train, test, folds)

    m_dir = ROOT / "results/model"
    e345_oof = sum(pd.read_csv(m_dir / f"oof_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4", "e5")) / 3.0
    e345_test = sum(pd.read_csv(m_dir / f"test_raw_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4", "e5")) / 3.0

    def build_cands(pol, bb_p, e345, split: str):
        champ_g, champ_o = pol[CHAMPION]
        d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]
        g3 = ((bb_p["specter2"] + bb_p["scincl"] + bb_p["scibert"]) / 3.0) @ GAIN

        bge_t = dual["bge_large"][f"{split}_title"]
        bge_a = dual["bge_large"][f"{split}_abs"]
        sp_t = dual["specter2_fullabs"][f"{split}_title"]
        sp_a = dual["specter2_fullabs"][f"{split}_abs"]
        has_m = dual["bge_large"]["tr_has" if split == "oof" else "te_has"]

        bge_dg, bge_dw = zero_shift_delta(bge_a, bge_t, has_m)
        sp_dg, sp_dw = zero_shift_delta(sp_a, sp_t, has_m)
        dual_dg = 0.5 * bge_dg + 0.5 * sp_dg
        dual_sel_delta = dual_dg + 0.35 * (0.5 * bge_dw + 0.5 * sp_dw)

        bge_g = bge_t @ GAIN
        sp_g = sp_t @ GAIN
        dirb_g = 0.5 * bge_g + 0.5 * sp_g

        ord_067213 = 0.65 * champ_o + 0.35 * z_align(g3, champ_o) + 0.5 * d_auth_o
        return {
            CHAMPION: (champ_g, champ_o),
            "ref_067213_ordonly": (champ_g, ord_067213),
            "bge_large_title": (bge_g, bge_g),
            "bge_large_dual_zshift": (bge_g + bge_dg, bge_g + bge_dg),
            "sp2_fullabs_dual_zshift": (sp_g + sp_dg, sp_g + sp_dg),
            # Zero-swap ordering upgrades on 0.67191/0.67213 shortlist
            "ord_dirb25_gpu25_auth50": (champ_g, 0.50 * champ_o + 0.25 * z_align(g3, champ_o) + 0.25 * z_align(dirb_g + dual_dg, champ_o) + 0.5 * d_auth_o),
            "ord_bge20_gpu25_e345_15_dualabs": (champ_g, 0.40 * champ_o + 0.25 * z_align(g3, champ_o) + 0.20 * z_align(bge_g + bge_dg, champ_o) + 0.15 * z_align(e345, champ_o) + 0.5 * d_auth_o + 0.30 * dual_dg),
            # Full selection + ordering upgrades
            "both_champ_plus_dualabs35": (champ_g + 0.35 * dual_sel_delta, ord_067213 + 0.35 * dual_dg),
            "both_champ_bge15_dualabs35": (
                0.85 * champ_g + 0.15 * z_align(bge_g, champ_g) + 0.35 * dual_sel_delta,
                0.55 * champ_o + 0.25 * z_align(g3, champ_o) + 0.20 * z_align(bge_g, champ_o) + 0.35 * dual_dg + 0.5 * d_auth_o,
            ),
            "both_full_dirb20_gpu15_e345_15": (
                0.50 * champ_g + 0.20 * z_align(dirb_g + dual_sel_delta, champ_g) + 0.15 * z_align(g3, champ_g) + 0.15 * z_align(e345, champ_g),
                0.45 * champ_o + 0.20 * z_align(dirb_g + dual_dg, champ_o) + 0.20 * z_align(g3, champ_o) + 0.15 * z_align(e345, champ_o) + 0.5 * d_auth_o,
            ),
        }

    pol_oof = build_cands(oof_base, bb_oof, e345_oof, "oof")
    pol_test = build_cands(deployed_base, bb_test, e345_test, "test")

    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    fwd = train.year.ge(2022).to_numpy()
    y_tv = train.Label.to_numpy()[tv]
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
        pass_all = (d_all > 0) and (d_bal > 0) and (d_fld > 0) and (d_yr > 0) and (d_fwd > 0) and (mw >= 0.55)
        if swaps > 0:
            pass_all = pass_all and (d_auc > 0) and (d_vy_tv > 0) and (d_vy_cl > 0) and (d_vy_w1 > 0)
        rows.append(dict(
            method=name, pass_gates=pass_all, d_auc=d_auc, d_vy_tv=d_vy_tv, d_vy_cl=d_vy_cl, d_vy_w1=d_vy_w1,
            all_tr=d_all, bal=d_bal, fld=d_fld, yr=d_yr, fwd=d_fwd, min_w=mw, swaps=swaps,
        ))

    board = pd.DataFrame(rows).sort_values(["pass_gates", "all_tr"], ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    print(board.round(5).to_string(index=False))

    if args.export:
        for tag, sub in [("best_ordonly", board.loc[board.pass_gates & (board.swaps == 0)]),
                         ("best_both", board.loc[board.pass_gates & (board.swaps > 0)])]:
            if sub.empty:
                continue
            winner = sub.iloc[0].method
            p = make_priority(te_ids, *pol_test[winner])
            assert sorted(p[p > 0]) == list(range(1, 359))
            out_csv = HISTORY_DIR / f"aligned_specter_dirb_{winner}_top358.csv"
            pd.DataFrame({"id": te_ids, "priority": p}).to_csv(out_csv, index=False)
            validate_submission(out_csv, TEST_CSV)
            print(f"EXPORTED ({tag}): {out_csv} | SHA256={sha256(out_csv.read_bytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
