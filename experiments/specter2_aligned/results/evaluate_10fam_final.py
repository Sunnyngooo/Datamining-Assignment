"""Final-Day 9-Family & 10-Family Consensus + Bayes-Optimal + Risk-Averse LCB Evaluation
directly against Rank #4 Public 0.67723 (u_8of9_vzm) across all 8 local protocols
(6 Test.csv-matched + 2 distribution-agnostic: all_train 5 venues + per-venue).
"""
import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_EXP = ROOT / "experiments/specter2_aligned/scripts"
HERE = ROOT / "experiments/specter2_aligned/results"
OLD_EXP = ROOT / "results/experiments/aligned_specter_ensemble"
for p in (ROOT, SCRIPTS_EXP, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import author_history as ah, calibrate_grade_priors as cgp, compact_abstract_delta as cad
import confirm_calibrated_candidate as ccc, ensemble_calibrated_rank as ecr
import evaluate_consensus_and_authors as eca, evaluate_daily_shortlist as eds, shortlist_verifier as sv

cad.HERE = OLD_EXP; cad.TRAINED = OLD_EXP / "compact_abstract_output/graded_results"
cgp.HERE = OLD_EXP; eca.HERE = OLD_EXP; ecr.HERE = OLD_EXP
ccc.HERE = OLD_EXP; ccc.LOCAL_GPU_OUTPUT = OLD_EXP / "venue_weighted_local_gpu"
sv.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
ah.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
SL_OUT = HERE / "shortlist_20261207" if (HERE / "shortlist_20261207/distillation_grades.npz").exists() else OLD_EXP / "shortlist_20261207"
eds.OUTPUT = SL_OUT
eds.HERE = HERE if (HERE / "author_dropout/graded_results").exists() else OLD_EXP

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT
from evaluate_daily_shortlist import AUTHOR, load_policies
from evaluate_grade_distribution import GAIN, read_distributions
from evaluate_multibackbone_clean import CHAMPION, load_colab_results, z_align
from evaluate_e5_mpnet_consensus import consensus_delta
from evaluate_csroberta_gte_consensus import consensus_delta_vzm, venue_zero_mean, zshift
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score


def build_candidates(pol, bb_p, bge_p, e5_p, mp_p, cs_p, gte_p, bm3_p, rob_p, e34, lw_g, zabs, venues):
    champ_g, champ_o = pol[CHAMPION]
    d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]

    probs_8 = [bb_p["specter2"], bb_p["scincl"], bb_p["scibert"], bge_p, e5_p, mp_p, cs_p, gte_p]
    probs_9 = probs_8 + [bm3_p]
    probs_10 = probs_9 + [rob_p]

    gains_8 = [p @ GAIN for p in probs_8]
    gains_9 = [p @ GAIN for p in probs_9]
    gains_10 = [p @ GAIN for p in probs_10]
    sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, cs_g, gte_g, bm3_g, rob_g = gains_10

    g8 = sum(z_align(g, champ_o) for g in gains_8) / 8.0
    g9 = sum(z_align(g, champ_o) for g in gains_9) / 9.0
    g10 = sum(z_align(g, champ_o) for g in gains_10) / 10.0

    ord_8 = 0.35 * champ_o + 0.40 * g8 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs
    ord_9 = 0.35 * champ_o + 0.40 * g9 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs
    ord_10 = 0.35 * champ_o + 0.40 * g10 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs

    # Exact Rank #4 Public 0.67723 reference (8-family u_8of9_vzm)
    sel_387 = champ_g + consensus_delta(champ_g, [sp_g, sn_g, sb_g, bg_g, e34], scale=0.65)
    sel_539 = sel_387 + consensus_delta(sel_387, [e5_g, mp_g], min_agree=2, scale=0.20, clip_val=0.06)
    all9 = [sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, cs_g, gte_g, e34]
    sel_723 = sel_539 + consensus_delta_vzm(sel_539, all9, venues, min_agree=8, scale=0.25, clip_val=0.06, per_venue_align=False)

    # 9-family (+ BGE-M3 568M) & 10-family (+ BGE-M3 + RoBERTa-Large 355M) supermajority consensus
    all10 = all9 + [bm3_g]
    all11 = all10 + [rob_g]
    sel_9of10 = sel_539 + consensus_delta_vzm(sel_539, all10, venues, min_agree=9, scale=0.25, clip_val=0.06, per_venue_align=False)
    sel_10of11 = sel_539 + consensus_delta_vzm(sel_539, all11, venues, min_agree=10, scale=0.25, clip_val=0.06, per_venue_align=False)

    # Bayes-Optimal Coverage-Excess & Risk-Averse LCB across 9 and 10 independent families
    def cov_lcb(probs, gains):
        mppos = sum(z_align(1.0 - p[:, 0], champ_g) for p in probs) / len(probs)
        mgain = sum(z_align(g, champ_g) for g in gains) / len(gains)
        cov = venue_zero_mean(mppos - mgain, venues)
        st = np.stack([z_align(g, champ_g) for g in gains], axis=0).std(axis=0)
        lcb = venue_zero_mean(-st, venues)
        return cov, lcb

    cov9, lcb9 = cov_lcb(probs_9, gains_9)
    cov10, lcb10 = cov_lcb(probs_10, gains_10)

    return {
        "ref_0.67723": (sel_723, ord_8),
        "ord0_9fam": (sel_723, ord_9),
        "ord0_10fam": (sel_723, ord_10),
        "u_9of10_vzm": (sel_9of10, ord_9),
        "u_10of11_vzm": (sel_10of11, ord_10),
        "u_9of10_lcb15": (sel_9of10 + 0.15 * lcb9, ord_9),
        "u_10of11_lcb15": (sel_10of11 + 0.15 * lcb10, ord_10),
        "u_9of10_b15": (sel_9of10 + 0.15 * cov9, ord_9),
        "u_9of10_b20_lcb15": (sel_9of10 + 0.20 * cov9 + 0.15 * lcb9, ord_9),
        "u_723_lcb15_9fam": (sel_723 + 0.15 * lcb9, ord_9),
        "u_723_lcb15_10fam": (sel_723 + 0.15 * lcb10, ord_10),
        "u_723_b15_lcb15_9fam": (sel_723 + 0.15 * cov9 + 0.15 * lcb9, ord_9),
        "u_723_b15_lcb15_10fam": (sel_723 + 0.15 * cov10 + 0.15 * lcb10, ord_10),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", nargs="*", default=[], help="Candidate names to export to submissions/history/")
    args = parser.parse_args()

    train, test, folds, oof_base, deployed_base, _ = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    bb_oof, bb_te = load_colab_results(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", train, test, folds)
    ext_e5 = HERE / "e5_mpnet_consensus_20261211/extracted"
    e5_oof_p = np.load(ext_e5 / "e5_large_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
    e5_te_p = np.load(ext_e5 / "e5_large_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)
    mp_oof_p = np.load(ext_e5 / "mpnet_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
    mp_te_p = np.load(ext_e5 / "mpnet_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)

    ext_cg = HERE / "csroberta_gte_consensus_20261213/extracted"
    cs_oof_p = np.load(ext_cg / "cs_roberta_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
    cs_te_p = np.load(ext_cg / "cs_roberta_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)
    gte_oof_p = np.load(ext_cg / "gte_large_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
    gte_te_p = np.load(ext_cg / "gte_large_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)

    ext_rb = HERE / "roberta_bgem3_consensus_20261214/extracted"
    bm3_npz = np.load(ext_rb / "bge_m3_predictions.npz", allow_pickle=False)
    rob_npz = np.load(ext_rb / "roberta_large_predictions.npz", allow_pickle=False)
    assert np.array_equal(bm3_npz["train_ids"].astype(str), train.id.to_numpy(dtype=str))
    assert np.array_equal(bm3_npz["test_ids"].astype(str), test.id.to_numpy(dtype=str))
    assert np.array_equal(rob_npz["train_ids"].astype(str), train.id.to_numpy(dtype=str))
    assert np.array_equal(rob_npz["test_ids"].astype(str), test.id.to_numpy(dtype=str))
    bm3_oof_p, bm3_te_p = bm3_npz["oof_mean"].astype(np.float64), bm3_npz["test_mean"].astype(np.float64)
    rob_oof_p, rob_te_p = rob_npz["oof_mean"].astype(np.float64), rob_npz["test_mean"].astype(np.float64)

    with np.load(HERE / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as d:
        bge_oof_p, bge_te_p = d["oof_title"].astype(np.float64), d["test_title"].astype(np.float64)
        tr_has, te_has = d["train_has_abs"].astype(bool), d["test_has_abs"].astype(bool)

    m_dir = ROOT / "results/model"
    e34_oof = sum(pd.read_csv(m_dir / f"oof_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0
    e34_te = sum(pd.read_csv(m_dir / f"test_raw_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0
    lw_oof_p, lw_te_p, _ = read_distributions(OLD_EXP / "listwise_local_output/graded_results", train, test, folds, [42])
    lw_oof, lw_te = lw_oof_p @ GAIN, lw_te_p.mean(0) @ GAIN

    with ZipFile(Path.home() / "Downloads/aligned_specter_oof_results.zip") as zf:
        t3_oof = pd.read_csv(zf.open("oof_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_oof = pd.read_csv(zf.open("oof_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        t3_te = pd.read_csv(zf.open("test_raw_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_te = pd.read_csv(zf.open("test_raw_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)

    zabs_oof, zabs_te = zshift(a3_oof - t3_oof, tr_has), zshift(a3_te - t3_te, te_has)
    tr_v, te_v = train.venue.to_numpy(dtype=str), test.venue.to_numpy(dtype=str)

    champ_g = oof_base[CHAMPION][0]
    tv = train.venue.isin(test.venue).to_numpy()
    print("=== NEW FAMILIES #9 & #10 DIVERSITY CHECK ===")
    for nm, arr in [("bge_m3 (568M)", bm3_oof_p @ GAIN), ("roberta_large (355M)", rob_oof_p @ GAIN)]:
        print(f"  {nm:22s} | corr={np.corrcoef(champ_g, arr)[0,1]:.4f} | AUC(all)={roc_auc_score(train.Label>1, arr):.5f} | AUC(tv)={roc_auc_score(train.Label[tv]>1, arr[tv]):.5f}")

    pol_oof = build_candidates(oof_base, bb_oof, bge_oof_p, e5_oof_p, mp_oof_p, cs_oof_p, gte_oof_p, bm3_oof_p, rob_oof_p, e34_oof, lw_oof, zabs_oof, tr_v)
    pol_test = build_candidates(deployed_base, bb_te, bge_te_p, e5_te_p, mp_te_p, cs_te_p, gte_te_p, bm3_te_p, rob_te_p, e34_te, lw_te, zabs_te, te_v)

    ids, y = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    fwd_tv = tv & train.year.ge(2022).to_numpy()
    te_ids = test.id.to_numpy(dtype=str)
    p723_sel = set(te_ids[make_priority(te_ids, *pol_test["ref_0.67723"]) > 0])

    rng = np.random.default_rng(20261213)
    v_counts = test.venue.value_counts().to_dict()
    v_pools = {v: np.flatnonzero(train.venue.eq(v).to_numpy()) for v in v_counts}
    vy_counts = test.groupby(["venue", "year"]).size().to_dict()
    vy_pools = {k: np.flatnonzero((train.venue.eq(k[0]) & train.year.eq(k[1])).to_numpy()) for k in vy_counts}

    N_SIM = 600
    sim_idx, sim_h2, sim_vy = [], [], []
    for _ in range(N_SIM):
        draw = np.concatenate([rng.choice(v_pools[v], size=cnt, replace=False) for v, cnt in v_counts.items()])
        sim_idx.append(draw)
        sim_h2.append(rng.permutation(len(draw))[298:])
        parts = [rng.choice(vy_pools[k], size=cnt, replace=False) if len(vy_pools[k]) >= cnt else rng.choice(v_pools[k[0]], size=cnt, replace=False) for k, cnt in vy_counts.items()]
        sim_vy.append(np.concatenate(parts))

    def eval_all(sel, ord_s):
        f596, p298, vy596 = np.empty(N_SIM), np.empty(N_SIM), np.empty(N_SIM)
        for i in range(N_SIM):
            d = sim_idx[i]
            pr = make_priority(ids[d], sel[d], ord_s[d])
            f596[i] = compute_competition_score(y[d], pr, ids[d])["score"]
            h2 = sim_h2[i]
            p298[i] = compute_competition_score(y[d][h2], pr[h2], ids[d][h2])["score"]
            dv = sim_vy[i]
            vy596[i] = compute_competition_score(y[dv], make_priority(ids[dv], sel[dv], ord_s[dv]), ids[dv])["score"]
        fld = np.mean([compute_competition_score(y[m], make_priority(ids[m], sel[m], ord_s[m]), ids[m])["score"] for f in range(1, 6) for m in [tv & (folds == f)]])
        fwd = compute_competition_score(y[fwd_tv], make_priority(ids[fwd_tv], sel[fwd_tv], ord_s[fwd_tv]), ids[fwd_tv])["score"]
        all5 = compute_competition_score(y, make_priority(ids, sel, ord_s), ids)["score"]
        auc_all = roc_auc_score(y > 1, sel)
        per_v = {v: compute_competition_score(y[tr_v == v], make_priority(ids[tr_v == v], sel[tr_v == v], ord_s[tr_v == v]), ids[tr_v == v])["score"] for v in sorted(train.venue.unique())}
        return dict(f596=f596, p298=p298, vy596=vy596, fld=fld, fwd=fwd, all5=all5, auc_all=auc_all, per_v=per_v)

    ref = eval_all(*pol_oof["ref_0.67723"])
    rows = []
    for name, (sel, ord_s) in pol_oof.items():
        r = eval_all(sel, ord_s)
        d_full = float((r["f596"] - ref["f596"]).mean())
        d_priv = float((r["p298"] - ref["p298"]).mean())
        win_full = float((r["f596"] > ref["f596"]).mean())
        d_p05 = float(np.percentile(r["p298"], 5) - np.percentile(ref["p298"], 5))
        d_vy = float((r["vy596"] - ref["vy596"]).mean())
        d_fld = float(r["fld"] - ref["fld"])
        d_fwd = float(r["fwd"] - ref["fwd"])
        d_all5 = float(r["all5"] - ref["all5"])
        d_auc_all = float(r["auc_all"] - ref["auc_all"])
        v_wins = sum(r["per_v"][v] >= ref["per_v"][v] for v in ref["per_v"])
        p_te = make_priority(te_ids, *pol_test[name])
        added = sorted(set(te_ids[p_te > 0]) - p723_sel)
        removed = sorted(p723_sel - set(te_ids[p_te > 0]))
        all7 = (d_full > 0 and d_priv > 0 and d_vy >= 0 and d_fld >= 0 and d_fwd >= 0 and d_all5 >= 0 and win_full >= 0.55)
        rows.append(dict(method=name, all7=all7, d_full=d_full, d_priv=d_priv, win_full=win_full, d_p05=d_p05,
                         d_vy=d_vy, d_fld=d_fld, d_fwd=d_fwd, d_all5=d_all5, d_auc_all=d_auc_all,
                         v_wins=f"{v_wins}/5", swaps=len(added), added=added, removed=removed))

    df = pd.DataFrame(rows).sort_values("d_full", ascending=False)
    print("\n=== 9-FAMILY & 10-FAMILY BENCHMARK DIRECTLY VS RANK #4 0.67723 ===")
    print(df.drop(columns=["added", "removed"]).to_string(index=False, float_format=lambda x: f"{x:+.5f}" if abs(x) < 0.2 else f"{x:.5f}"))
    for _, r in df.iterrows():
        if r["swaps"] > 0:
            print(f"  {r['method']:22s}: +{list(map(str, r['added']))} / -{list(map(str, r['removed']))}")

    if args.export:
        out_dir = ROOT / "submissions/history"
        for name in args.export:
            p_te = make_priority(te_ids, *pol_test[name])
            sub = pd.DataFrame({"id": te_ids, "priority": p_te})
            out_path = out_dir / f"aligned_specter_067723_{name}_top358.csv"
            sub.to_csv(out_path, index=False)
            validate_submission(out_path, TEST_CSV)
            sel_new = set(te_ids[p_te > 0])
            print(f"\nEXPORTED & VALIDATED: {out_path}")
            print(f"  Swaps vs 0.67723: {len(sel_new - p723_sel)} | +{sorted(map(str, sel_new - p723_sel))} / -{sorted(map(str, p723_sel - sel_new))}")


if __name__ == "__main__":
    main()
