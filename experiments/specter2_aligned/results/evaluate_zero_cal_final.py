"""Final Zero-Calibration Benchmark (Dec 15):
Evaluates 100% ZERO-CALIBRATION end-to-end models & simple averages
(NO 0.67191 champion, NO c_VY, NO venue_zero_mean, NO z_align on test, NO consensus clipping, NO OOF weight fitting!)
across all 8 local protocols including 2016-2019 older papers, 2022-2026 forward papers, and all 5 venues (incl. ICLP).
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
from evaluate_daily_shortlist import load_policies
from evaluate_grade_distribution import GAIN, read_distributions
from evaluate_multibackbone_clean import CHAMPION, load_colab_results
from evaluate_e5_mpnet_consensus import consensus_delta
from evaluate_csroberta_gte_consensus import consensus_delta_vzm
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", nargs="*", default=[], help="Candidate names to export to submissions/history/")
    args = parser.parse_args()

    train, test, folds, oof_base, deployed_base, _ = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    # Load all clean native models (OOF and Test)
    bb_oof, bb_te = load_colab_results(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", train, test, folds)
    def ld_npz(path, k1="oof_mean", k2="test_mean"):
        with np.load(path, allow_pickle=False) as d:
            return d[k1].astype(np.float64) @ GAIN, d[k2].astype(np.float64) @ GAIN

    e5_o, e5_t = ld_npz(HERE / "e5_mpnet_consensus_20261211/extracted/e5_large_predictions.npz")
    mp_o, mp_t = ld_npz(HERE / "e5_mpnet_consensus_20261211/extracted/mpnet_predictions.npz")
    cs_o, cs_t = ld_npz(HERE / "csroberta_gte_consensus_20261213/extracted/cs_roberta_predictions.npz")
    gt_o, gt_t = ld_npz(HERE / "csroberta_gte_consensus_20261213/extracted/gte_large_predictions.npz")
    bm_o, bm_t = ld_npz(HERE / "roberta_bgem3_consensus_20261214/extracted/bge_m3_predictions.npz")
    with np.load(HERE / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as d:
        bg_to, bg_tt = d["oof_title"].astype(np.float64) @ GAIN, d["test_title"].astype(np.float64) @ GAIN
        bg_ao, bg_at = d["oof_abs"].astype(np.float64) @ GAIN, d["test_abs"].astype(np.float64) @ GAIN
        tr_has, te_has = d["train_has_abs"].astype(bool), d["test_has_abs"].astype(bool)
        bg_no, bg_nt = np.where(tr_has, bg_ao, bg_to), np.where(te_has, bg_at, bg_tt)

    # Load NEW Unified End-to-End V2 models (SPECTER2-V2, SciNCL-V2, CS-RoBERTa-V2)
    u2_dir = HERE / "unified_v2_20261215/extracted"
    v2 = {}
    for m in ("specter2_v2", "scincl_v2", "cs_roberta_v2"):
        with np.load(u2_dir / f"{m}_unified.npz", allow_pickle=False) as d:
            assert np.array_equal(d["train_ids"].astype(str), train.id.to_numpy(dtype=str))
            assert np.array_equal(d["test_ids"].astype(str), test.id.to_numpy(dtype=str))
            v2[m] = {
                v: (d[f"oof_{v}"].astype(np.float64) @ GAIN, d[f"test_{v}"].astype(np.float64) @ GAIN)
                for v in ("t_noauth", "t_auth", "d_noauth", "d_auth")
            }

    sp_o, sp_t = bb_oof["specter2"] @ GAIN, bb_te["specter2"] @ GAIN
    sn_o, sn_t = bb_oof["scincl"] @ GAIN, bb_te["scincl"] @ GAIN
    sb_o, sb_t = bb_oof["scibert"] @ GAIN, bb_te["scibert"] @ GAIN

    m_dir = ROOT / "results/model"
    e34_o = 0.5 * (pd.read_csv(m_dir / "oof_title_e3_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
                   + pd.read_csv(m_dir / "oof_title_e4_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64))
    e34_t = 0.5 * (pd.read_csv(m_dir / "test_raw_title_e3_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
                   + pd.read_csv(m_dir / "test_raw_title_e4_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64))
    lw_o_p, lw_t_p, _ = read_distributions(OLD_EXP / "listwise_local_output/graded_results", train, test, folds, [42])
    lw_o, lw_t = lw_o_p @ GAIN, lw_t_p.mean(0) @ GAIN
    hp_o_p, hp_t_p, _ = read_distributions(OLD_EXP / "hard_pairs_local_output/graded_results", train, test, folds, [42, 123])
    hp_o, hp_t = hp_o_p @ GAIN, hp_t_p.mean(0) @ GAIN

    with ZipFile(Path.home() / "Downloads/aligned_specter_oof_results.zip") as zf:
        t3_o = pd.read_csv(zf.open("oof_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_o = pd.read_csv(zf.open("oof_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
        t3_t = pd.read_csv(zf.open("test_raw_title_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
        a3_t = pd.read_csv(zf.open("test_raw_abstract_multiseed.csv"), dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
    a3_no, a3_nt = np.where(tr_has, a3_o, t3_o), np.where(te_has, a3_t, t3_t)

    def make_pure_models(idx):
        # idx=0 for OOF, idx=1 for Test
        sp = (sp_o, sp_t)[idx]; sn = (sn_o, sn_t)[idx]; sb = (sb_o, sb_t)[idx]
        cs = (cs_o, cs_t)[idx]; e5 = (e5_o, e5_t)[idx]; bg = (bg_to, bg_tt)[idx]
        bgn = (bg_no, bg_nt)[idx]; bm = (bm_o, bm_t)[idx]; gt = (gt_o, gt_t)[idx]; mp = (mp_o, mp_t)[idx]
        e34 = (e34_o, e34_t)[idx]; lw = (lw_o, lw_t)[idx]; hp = (hp_o, hp_t)[idx]
        t3 = (t3_o, t3_t)[idx]; a3n = (a3_no, a3_nt)[idx]

        # Unified V2 native averages (100% standalone from 1 single Kaggle GPU run, ZERO calibration!)
        v2_t_na = sum(v2[m]["t_noauth"][idx] for m in v2) / 3.0
        v2_t_au = sum(v2[m]["t_auth"][idx] for m in v2) / 3.0
        v2_d_au = sum(v2[m]["d_auth"][idx] for m in v2) / 3.0
        v2_all4 = 0.5 * (v2_t_na + v2_t_au) * 0.5 + 0.5 * (sum(v2[m]["d_noauth"][idx] for m in v2) / 3.0 + v2_d_au) * 0.5
        v2_t_avg = 0.5 * (v2_t_na + v2_t_au)
        v2_blend_td = 0.65 * v2_t_avg + 0.35 * v2_d_au

        g9 = (sp + sn + sb + cs + e5 + bg + bm + gt + mp) / 9.0
        g9_dual = (sp + sn + sb + cs + e5 + bgn + bm + gt + mp) / 9.0

        return {
            # Standalone Unified V2 (1 single script, 3 models, 0 calibration!)
            "pure_V2_standalone_t": v2_t_avg,
            "pure_V2_standalone_td": v2_blend_td,
            "pure_V2_standalone_d": v2_d_au,
            # Pure ZERO-CALIBRATION multi-family averages (NO 0.67191, NO c_VY, NO vzm, NO z_align, NO clipping!)
            "pure_9fam_V2t_e34_hp": 0.30 * g9 + 0.25 * v2_t_avg + 0.25 * e34 + 0.20 * hp,
            "pure_9fam_V2t_e34_hp_lw": 0.30 * g9 + 0.20 * v2_t_avg + 0.20 * e34 + 0.20 * hp + 0.10 * lw,
            "pure_9fam_V2td_e34_hp_lw": 0.30 * g9 + 0.20 * v2_blend_td + 0.20 * e34 + 0.20 * hp + 0.10 * lw,
            "pure_9fam_V2d_dual_hp_e34_a3": 0.25 * g9_dual + 0.25 * v2_blend_td + 0.20 * e34 + 0.15 * hp + 0.15 * a3n,
            "pure_9fam_V2td_t3_e34_hp": 0.25 * g9 + 0.25 * v2_blend_td + 0.20 * e34 + 0.15 * t3 + 0.15 * hp,
            "pure_equal_16_native": (sp + sn + sb + cs + e5 + bg + bm + gt + mp + e34 + t3 + hp + lw
                                     + v2["specter2_v2"]["t_auth"][idx] + v2["scincl_v2"]["t_auth"][idx] + v2["cs_roberta_v2"]["t_auth"][idx]) / 16.0,
            "pure_equal_16_dual": (sp + sn + sb + cs + e5 + bgn + bm + gt + mp + e34 + a3n + hp + lw
                                   + 0.5*(v2["specter2_v2"]["t_auth"][idx]+v2["specter2_v2"]["d_auth"][idx])
                                   + 0.5*(v2["scincl_v2"]["t_auth"][idx]+v2["scincl_v2"]["d_auth"][idx])
                                   + 0.5*(v2["cs_roberta_v2"]["t_auth"][idx]+v2["cs_roberta_v2"]["d_auth"][idx])) / 16.0,
            "pure_9fam_dual_hp_e34_a3": 0.40 * g9_dual + 0.20 * e34 + 0.20 * hp + 0.20 * a3n,
            "pure_9fam_e34_hp_lw": 0.45 * g9 + 0.25 * e34 + 0.20 * hp + 0.10 * lw,
        }

    oof_m = make_pure_models(0)
    te_m = make_pure_models(1)

    # Reference calibrated 0.67723 (for comparison & swap distance)
    te_ids = test.id.to_numpy(dtype=str)
    p723_saved = pd.read_csv(ROOT / "submissions/history/aligned_specter_067539_u_8of9_vzm_top358.csv", dtype={"id": str}).set_index("id").loc[test.id]["priority"].to_numpy()
    p723_sel = set(te_ids[p723_saved > 0])

    ids, y = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    tv = train.venue.isin(test.venue).to_numpy()
    old_tv = tv & train.year.le(2019).to_numpy()
    fwd_tv = tv & train.year.ge(2022).to_numpy()
    rng = np.random.default_rng(20261213)
    vc = test.venue.value_counts().to_dict()
    vp = {v: np.flatnonzero(train.venue.eq(v).to_numpy()) for v in vc}
    sims = [np.concatenate([rng.choice(vp[v], size=c, replace=False) for v, c in vc.items()]) for _ in range(500)]
    h2s = [rng.permutation(len(d))[298:] for d in sims]

    rows = []
    for name, s in oof_m.items():
        f = np.mean([compute_competition_score(y[d], make_priority(ids[d], s[d], s[d]), ids[d])["score"] for d in sims])
        p = np.array([compute_competition_score(y[d][h], make_priority(ids[d], s[d], s[d])[h], ids[d][h])["score"] for d, h in zip(sims, h2s)])
        fl = np.mean([compute_competition_score(y[m], make_priority(ids[m], s[m], s[m]), ids[m])["score"] for k in range(1, 6) for m in [tv & (folds == k)]])
        ol = compute_competition_score(y[old_tv], make_priority(ids[old_tv], s[old_tv], s[old_tv]), ids[old_tv])["score"]
        fw = compute_competition_score(y[fwd_tv], make_priority(ids[fwd_tv], s[fwd_tv], s[fwd_tv]), ids[fwd_tv])["score"]
        a5 = compute_competition_score(y, make_priority(ids, s, s), ids)["score"]
        auc_tv = roc_auc_score(y[tv] > 1, s[tv])
        p_te = make_priority(te_ids, te_m[name], te_m[name])
        diff723 = len(set(te_ids[p_te > 0]) - p723_sel)
        rows.append(dict(method=name, full=f, priv=p.mean(), p05=np.percentile(p, 5), fld=fl,
                         old16_19=ol, fwd22_26=fw, all5=a5, auc_tv=auc_tv, diff_vs_723=diff723))

    df = pd.DataFrame(rows).sort_values("priv", ascending=False)
    print("=== 100% ZERO-CALIBRATION MODELS (SORTED BY SIMULATED PRIVATE) ===")
    print("  (Ref calibrated Rank #4 0.67723: full=0.62439 priv=0.63037 p05=0.59699 fld=0.63491 old=0.61094 fwd=0.64172 all5=0.64659 auc=0.82237)")
    print("  (Ref calibrated 0.67191        : full=0.62185 priv=0.62797 p05=0.59577 fld=0.63292 old=0.61025 fwd=0.64064 all5=0.64544 auc=0.81816)")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    if args.export:
        out_dir = ROOT / "submissions/history"
        for name in args.export:
            p_te = make_priority(te_ids, te_m[name], te_m[name])
            sub = pd.DataFrame({"id": te_ids, "priority": p_te})
            out_path = out_dir / f"zerocal_{name}_top358.csv"
            sub.to_csv(out_path, index=False)
            validate_submission(out_path, TEST_CSV)
            diff = len(set(te_ids[p_te > 0]) - p723_sel)
            print(f"\nEXPORTED & VALIDATED: {out_path} (diff vs 0.67723: {diff} swaps)")


if __name__ == "__main__":
    main()
