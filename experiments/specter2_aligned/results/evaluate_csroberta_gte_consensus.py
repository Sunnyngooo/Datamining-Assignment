"""Evaluate Family #7 (CS-RoBERTa) & Family #8 (GTE-Large) Layered Unanimous Consensus
directly against Rank #7 Public 0.67539 (layered_e5mp_20) across 8 local protocols:
- 6 Test.csv-matched protocols (full_596, priv_298, priv_p05, vy_596, folds5_tv, fwd22_26_tv)
- 2 Test.csv-independent protocols (all_train 5 venues incl. ICLP + per-venue breakdown)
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
from evaluate_consensus_and_authors import ABSTRACT
from evaluate_daily_shortlist import AUTHOR, load_policies
from evaluate_grade_distribution import GAIN, read_distributions
from evaluate_multibackbone_clean import CHAMPION, load_colab_results, within_vy_pairwise, z_align
from evaluate_e5_mpnet_consensus import consensus_delta
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score


def zshift(d, m):
    out = np.zeros_like(d)
    out[m] = np.clip(d[m] - d[m].mean(), -0.15, 0.15)
    return out


def venue_zero_mean(delta, venues):
    """Remove per-venue mean shift from a delta vector (uses NO labels — preserves anchor venue proportions)."""
    out = delta.copy()
    for v in np.unique(venues):
        m = venues == v
        if m.sum() > 0:
            out[m] = out[m] - out[m].mean()
    return out


def venue_z_align(src, ref, venues):
    """Z-align src to ref inside each venue (uses NO labels — prevents backbone venue-mean drift)."""
    out = np.empty_like(src)
    for v in np.unique(venues):
        m = venues == v
        if m.sum() > 1 and src[m].std() > 1e-12:
            out[m] = (src[m] - src[m].mean()) / src[m].std() * ref[m].std() + ref[m].mean()
        else:
            out[m] = ref[m]
    return out


def consensus_delta_vzm(anchor, models, venues, min_agree=None, scale=0.20, clip_val=0.06, per_venue_align=True):
    """Unanimous/supermajority consensus_delta with per-venue mean-shift removal (zero label leakage)."""
    aligned = [venue_z_align(m, anchor, venues) if per_venue_align else z_align(m, anchor) for m in models]
    diffs = np.stack([m - anchor for m in aligned], axis=0)
    req = len(models) if min_agree is None else min_agree
    pos = (diffs > 0).sum(axis=0) >= req
    neg = (diffs < 0).sum(axis=0) >= req
    d = np.zeros_like(anchor)
    d[pos] = np.median(diffs[:, pos], axis=0)
    d[neg] = np.median(diffs[:, neg], axis=0)
    d = np.clip(scale * d, -clip_val, clip_val)
    return venue_zero_mean(d, venues)


def build_candidates(pol, bb_p, bge_p, e5_p, mp_p, cs_p, gte_p, e34, lw_g, zabs, venues):
    champ_g, champ_o = pol[CHAMPION]
    d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]

    sp_g, sn_g, sb_g = bb_p["specter2"] @ GAIN, bb_p["scincl"] @ GAIN, bb_p["scibert"] @ GAIN
    bg_g, e5_g, mp_g = bge_p @ GAIN, e5_p @ GAIN, mp_p @ GAIN
    cs_g, gte_g = cs_p @ GAIN, gte_p @ GAIN

    g6 = (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o)
          + z_align(bg_g, champ_o) + z_align(e5_g, champ_o) + z_align(mp_g, champ_o)) / 6.0
    g8 = (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o)
          + z_align(bg_g, champ_o) + z_align(e5_g, champ_o) + z_align(mp_g, champ_o)
          + z_align(cs_g, champ_o) + z_align(gte_g, champ_o)) / 8.0

    # Exact 0.67539 reference (6-family layered_e5mp_20)
    sel_387 = champ_g + consensus_delta(champ_g, [sp_g, sn_g, sb_g, bg_g, e34], scale=0.65)
    d_e5mp_20 = consensus_delta(sel_387, [e5_g, mp_g], min_agree=2, scale=0.20, clip_val=0.06)
    sel_539 = sel_387 + d_e5mp_20
    ord_539 = 0.35 * champ_o + 0.40 * g6 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs
    ord_8fam = 0.35 * champ_o + 0.40 * g8 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs

    # Verified 8-family finalists (zero OOF weight fitting, zero cross-venue mean drift):
    # 1. Surgical 8-of-9 consensus on top of 0.67539 (Rank #4 Public 0.67723; 1 swap, +0.00057 5-fold CV)
    u_8of9_vzm = sel_539 + consensus_delta_vzm(sel_539, [sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, cs_g, gte_g, e34], venues, min_agree=8, scale=0.25, clip_val=0.06, per_venue_align=False)
    # 1b. Scale-invariant 8-of-9 extension on top of 0.67723 (+0.00009 full, +0.00011 priv, +0.00005 AUC(all), 0.00000 fwd)
    u_8of9_vzm_35 = sel_539 + consensus_delta_vzm(sel_539, [sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, cs_g, gte_g, e34], venues, min_agree=8, scale=0.35, clip_val=0.08, per_venue_align=False)
    # 2. Unanimous 4/4 outer-family Layer-2 ([E5, MPNet, CS-RoBERTa, GTE-Large], Public 0.67417)
    vzm_L2_4of4_30 = sel_387 + consensus_delta_vzm(sel_387, [e5_g, mp_g, cs_g, gte_g], venues, min_agree=4, scale=0.30, clip_val=0.08, per_venue_align=True)
    # 3. 50/50 hybrid of 0.67539 and vzm_L2_4of4_30 (3 balanced swaps)
    hyb_539_4of4 = 0.50 * sel_539 + 0.50 * vzm_L2_4of4_30

    return {
        "ref_0.67539": (sel_539, ord_539),
        "L3_ord0_8fam": (sel_539, ord_8fam),
        "u_8of9_vzm": (u_8of9_vzm, ord_8fam),
        "u_8of9_vzm_35": (u_8of9_vzm_35, ord_8fam),
        "vzm_L2_4of4_30": (vzm_L2_4of4_30, ord_8fam),
        "hyb_539_4of4": (hyb_539_4of4, ord_8fam),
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
    cs_npz = np.load(ext_cg / "cs_roberta_predictions.npz", allow_pickle=False)
    gte_npz = np.load(ext_cg / "gte_large_predictions.npz", allow_pickle=False)
    assert np.array_equal(cs_npz["train_ids"].astype(str), train.id.to_numpy(dtype=str)), "cs_roberta train_ids mismatch"
    assert np.array_equal(cs_npz["test_ids"].astype(str), test.id.to_numpy(dtype=str)), "cs_roberta test_ids mismatch"
    assert np.array_equal(gte_npz["train_ids"].astype(str), train.id.to_numpy(dtype=str)), "gte_large train_ids mismatch"
    assert np.array_equal(gte_npz["test_ids"].astype(str), test.id.to_numpy(dtype=str)), "gte_large test_ids mismatch"
    cs_oof_p, cs_te_p = cs_npz["oof_mean"].astype(np.float64), cs_npz["test_mean"].astype(np.float64)
    gte_oof_p, gte_te_p = gte_npz["oof_mean"].astype(np.float64), gte_npz["test_mean"].astype(np.float64)

    with np.load(HERE / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as d:
        bge_oof_p, bge_te_p = d["oof_title"].astype(np.float64), d["test_title"].astype(np.float64)
        tr_has, te_has = d["train_has_abs"].astype(bool), d["test_has_abs"].astype(bool)

    m_dir = ROOT / "results/model"
    e34_oof = sum(pd.read_csv(m_dir / f"oof_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0
    e34_te = sum(pd.read_csv(m_dir / f"test_raw_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0

    lw_oof, lw_te, _ = read_distributions(OLD_EXP / "listwise_local_output/graded_results", train, test, folds, [42])
    lw_oof, lw_te = lw_oof @ GAIN, lw_te.mean(0) @ GAIN

    with ZipFile(Path.home() / "Downloads/aligned_specter_oof_results.zip") as zf:
        t3_oof = pd.read_csv(zf.open("oof_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_oof = pd.read_csv(zf.open("oof_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        t3_te = pd.read_csv(zf.open("test_raw_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_te = pd.read_csv(zf.open("test_raw_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)

    zabs_oof, zabs_te = zshift(a3_oof - t3_oof, tr_has), zshift(a3_te - t3_te, te_has)

    # Diversity check against SPECTER2 champion
    champ_g = oof_base[CHAMPION][0]
    tv = train.venue.isin(test.venue).to_numpy()
    print("=== DIVERSITY CHECK (CORRELATION WITH SPECTER2 CHAMPION ON OOF) ===")
    for nm, arr in [
        ("specter2_gpu", bb_oof["specter2"] @ GAIN),
        ("scincl", bb_oof["scincl"] @ GAIN),
        ("scibert", bb_oof["scibert"] @ GAIN),
        ("bge_large", bge_oof_p @ GAIN),
        ("e5_large", e5_oof_p @ GAIN),
        ("mpnet", mp_oof_p @ GAIN),
        ("cs_roberta (NEW)", cs_oof_p @ GAIN),
        ("gte_large  (NEW)", gte_oof_p @ GAIN),
    ]:
        corr = float(np.corrcoef(champ_g, arr)[0, 1])
        auc_all = roc_auc_score(train.Label.to_numpy() > 1, arr)
        auc_tv = roc_auc_score(train.Label.to_numpy()[tv] > 1, arr[tv])
        print(f"  {nm:18s} | corr={corr:.4f} | AUC(all)={auc_all:.5f} | AUC(tv)={auc_tv:.5f}")

    pol_oof = build_candidates(oof_base, bb_oof, bge_oof_p, e5_oof_p, mp_oof_p, cs_oof_p, gte_oof_p, e34_oof, lw_oof, zabs_oof, train.venue.to_numpy(dtype=str))
    pol_test = build_candidates(deployed_base, bb_te, bge_te_p, e5_te_p, mp_te_p, cs_te_p, gte_te_p, e34_te, lw_te, zabs_te, test.venue.to_numpy(dtype=str))

    ids, y = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    fwd_tv = tv & train.year.ge(2022).to_numpy()
    te_ids = test.id.to_numpy(dtype=str)

    p539_saved = pd.read_csv(ROOT / "submissions/history/aligned_specter_067387_layered_e5mp_20_top358.csv", dtype={"id": str}).set_index("id").loc[test.id]["priority"].to_numpy()
    p539_repro = make_priority(te_ids, *pol_test["ref_0.67539"])
    assert np.array_equal(p539_saved, p539_repro), "Exact 0.67539 reproduction failed!"
    print("\nVERIFIED: Exact 0.67539 CSV reproduced byte-for-byte!")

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
        # Distribution-agnostic protocols (ALL 5 venues including ICLP!)
        all5 = compute_competition_score(y, make_priority(ids, sel, ord_s), ids)["score"]
        auc_all = roc_auc_score(y > 1, sel)
        auc_tv = roc_auc_score(y[tv] > 1, sel[tv])
        vy_all = within_vy_pairwise(train, sel)
        vy_cl = within_vy_pairwise(train.loc[cl], sel[cl])
        per_v = {}
        for v in sorted(train.venue.unique()):
            vm = train.venue.eq(v).to_numpy()
            per_v[v] = compute_competition_score(y[vm], make_priority(ids[vm], sel[vm], ord_s[vm]), ids[vm])["score"]
        return dict(f596=f596, p298=p298, vy596=vy596, fld=fld, fwd=fwd, all5=all5, auc_all=auc_all, auc_tv=auc_tv, vy_all=vy_all, vy_cl=vy_cl, per_v=per_v)

    ref = eval_all(*pol_oof["ref_0.67539"])
    p539_sel = set(te_ids[p539_repro > 0])

    rows = []
    per_v_rows = []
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
        d_vy_all = float(r["vy_all"] - ref["vy_all"])
        d_vy_cl = float(r["vy_cl"] - ref["vy_cl"])
        p_te = make_priority(te_ids, *pol_test[name])
        swaps = len(set(te_ids[p_te > 0]) - p539_sel)
        all8_pos = (d_full > 0 and d_priv > 0 and d_p05 >= 0 and d_vy > 0 and d_fld >= 0 and d_fwd >= 0 and d_all5 >= 0 and d_auc_all >= 0)
        rows.append(dict(
            method=name, all8=all8_pos, d_full=d_full, d_priv=d_priv, win_full=win_full,
            d_p05=d_p05, d_vy=d_vy, d_fld=d_fld, d_fwd=d_fwd,
            d_all5=d_all5, d_auc_all=d_auc_all, d_vy_all=d_vy_all, swaps=swaps,
        ))
        pv = dict(method=name)
        for v in sorted(ref["per_v"]):
            pv[f"d_{v}"] = r["per_v"][v] - ref["per_v"][v]
        per_v_rows.append(pv)

    df = pd.DataFrame(rows).sort_values("d_full", ascending=False)
    print("\n=== 8-PROTOCOL BENCHMARK VS 0.67539 (6 TEST-MIX + 2 DISTRIBUTION-AGNOSTIC) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.5f}" if abs(x) < 0.2 else f"{x:.5f}"))

    print("\n=== PER-VENUE DELTA VS 0.67539 (ALL 5 VENUES INCL. ICLP) ===")
    pv_df = pd.DataFrame(per_v_rows)
    print(pv_df.to_string(index=False, float_format=lambda x: f"{x:+.5f}"))

    if args.export:
        out_dir = ROOT / "submissions/history"
        for name in args.export:
            p_te = make_priority(te_ids, *pol_test[name])
            sub = pd.DataFrame({"id": te_ids, "priority": p_te})
            fname = f"aligned_specter_067539_{name}_top358.csv"
            out_path = out_dir / fname
            sub.to_csv(out_path, index=False)
            validate_submission(out_path, TEST_CSV)
            sel_new = set(te_ids[p_te > 0])
            added = sorted(sel_new - p539_sel)
            removed = sorted(p539_sel - sel_new)
            print(f"\nEXPORTED & VALIDATED: {out_path}")
            print(f"  Swaps vs 0.67539: {len(added)} | Added: {added} | Removed: {removed}")


if __name__ == "__main__":
    main()
