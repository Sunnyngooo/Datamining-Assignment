"""Evaluate 6-family Unanimous/Supermajority Consensus (SPECTER2 + SciNCL + SciBERT + BGE-Large + E5-Large + MPNet)
directly against 0.67370 across all 6 local test-set protocols (exact Test.csv venue/year mix).
"""

import argparse
from hashlib import sha256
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
from evaluate_grade_distribution import GAIN, read_distributions, validate_probabilities
from evaluate_multibackbone_clean import CHAMPION, load_colab_results, within_vy_pairwise, z_align
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

OUTPUT = HERE / "e5_mpnet_consensus_20261211"
HISTORY_DIR = ROOT / "submissions/history"


def load_zip_models(zip_path: Path, keys, train, test, folds):
    ext = OUTPUT / "extracted"
    ext.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        zf.extractall(ext)
    tr_ids, te_ids = train.id.to_numpy(dtype=str), test.id.to_numpy(dtype=str)
    oof, te = {}, {}
    for k in keys:
        with np.load(ext / f"{k}_predictions.npz", allow_pickle=False) as d:
            np.testing.assert_array_equal(d["train_ids"].astype(str), tr_ids)
            np.testing.assert_array_equal(d["test_ids"].astype(str), te_ids)
            np.testing.assert_array_equal(d["folds"].astype(int), folds.astype(int))
            o, t = d["oof_mean"].astype(np.float64), d["test_mean"].astype(np.float64)
            validate_probabilities(o, len(train))
            validate_probabilities(t, len(test))
            oof[k], te[k] = o @ GAIN, t @ GAIN
    return oof, te


def consensus_delta(base, models_list, *, min_agree=None, scale=0.50, clip_val=0.10):
    diffs = np.stack([z_align(m, base) - base for m in models_list], axis=0)
    k = len(models_list) if min_agree is None else min_agree
    pos = (diffs > 0).sum(axis=0) >= k
    neg = (diffs < 0).sum(axis=0) >= k
    med = np.median(diffs, axis=0)
    return np.where(pos | neg, scale * np.clip(med, -clip_val, clip_val), 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Path to co3029_e5_mpnet_clean_results.zip")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    bb_oof, bb_te = load_colab_results(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", train, test, folds)
    new_oof, new_te = load_zip_models(args.results, ("e5_large", "mpnet"), train, test, folds)

    with np.load(HERE / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as d:
        bge_oof = d["oof_title"].astype(np.float64) @ GAIN
        bge_te = d["test_title"].astype(np.float64) @ GAIN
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

    def zshift(d, m):
        out = np.zeros_like(d)
        out[m] = np.clip(d[m] - d[m].mean(), -0.15, 0.15)
        return out

    zabs_oof, zabs_te = zshift(a3_oof - t3_oof, tr_has), zshift(a3_te - t3_te, te_has)

    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    y = train.Label.to_numpy()
    for nm, sc in (("e5_large", new_oof["e5_large"]), ("mpnet", new_oof["mpnet"])):
        corr = np.corrcoef(sc[tv], oof_base[CHAMPION][0][tv])[0, 1]
        print(f"[NEW] {nm:10s}: AUC(TV)={roc_auc_score(y[tv] > 1, sc[tv]):.5f} | VY-CL={within_vy_pairwise(train.loc[cl], sc[cl]):.5f} | corr_with_067191={corr:.4f}")

    def build_all(pol, bb_p, bge_g, e5_g, mp_g, e34, lw_g, zabs):
        champ_g, champ_o = pol[CHAMPION]
        d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]
        sp_g, sn_g, sb_g = bb_p["specter2"] @ GAIN, bb_p["scincl"] @ GAIN, bb_p["scibert"] @ GAIN

        g4 = 0.25 * (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o) + z_align(bge_g, champ_o))
        g6 = (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o) + z_align(bge_g, champ_o) + z_align(e5_g, champ_o) + z_align(mp_g, champ_o)) / 6.0

        ord_370 = 0.40 * champ_o + 0.35 * g4 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o
        ord_6bb = 0.35 * champ_o + 0.40 * g6 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o
        ord_6bb_zabs = ord_6bb + 0.15 * zabs

        c5_ref = consensus_delta(champ_g, [sp_g, sn_g, sb_g, bge_g, e34], scale=0.50)
        # 6 distinct families!
        six_fam = [sp_g, sn_g, sb_g, bge_g, e5_g, mp_g]
        seven_all = [sp_g, sn_g, sb_g, bge_g, e5_g, mp_g, e34]

        return {
            "ref_0.67370": (champ_g + c5_ref, ord_370),
            "cons5_50_ord6bb_zabs": (champ_g + c5_ref, ord_6bb_zabs),
            "cons6fam_all6_65": (champ_g + consensus_delta(champ_g, six_fam, min_agree=6, scale=0.65), ord_6bb_zabs),
            "cons6fam_5of6_50": (champ_g + consensus_delta(champ_g, six_fam, min_agree=5, scale=0.50), ord_6bb_zabs),
            "cons6fam_5of6_65": (champ_g + consensus_delta(champ_g, six_fam, min_agree=5, scale=0.65), ord_6bb_zabs),
            "cons7_all7_75": (champ_g + consensus_delta(champ_g, seven_all, min_agree=7, scale=0.75), ord_6bb_zabs),
            "cons7_6of7_50": (champ_g + consensus_delta(champ_g, seven_all, min_agree=6, scale=0.50), ord_6bb_zabs),
            "cons7_6of7_65": (champ_g + consensus_delta(champ_g, seven_all, min_agree=6, scale=0.65), ord_6bb_zabs),
            "cons7_6of7_50_ord370": (champ_g + consensus_delta(champ_g, seven_all, min_agree=6, scale=0.50), ord_370),
        }

    pol_oof = build_all(oof_base, bb_oof, bge_oof, new_oof["e5_large"], new_oof["mpnet"], e34_oof, lw_oof, zabs_oof)
    pol_test = build_all(deployed_base, bb_te, bge_te, new_te["e5_large"], new_te["mpnet"], e34_te, lw_te, zabs_te)

    ids = train.id.to_numpy(dtype=str)
    te_ids = test.id.to_numpy(dtype=str)
    fwd_tv = tv & train.year.ge(2022).to_numpy()
    ref_t_prio = make_priority(te_ids, *pol_test["ref_0.67370"])

    rng = np.random.default_rng(20261211)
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

    res = {}
    for name, (sg, so) in pol_oof.items():
        f_sc = np.array([compute_competition_score(y[d], make_priority(ids[d], sg[d], so[d]), ids[d])["score"] for d in sim_idx])
        p_sc = np.array([compute_competition_score(y[d][h], make_priority(ids[d], sg[d], so[d])[h], ids[d][h])["score"] for d, h in zip(sim_idx, sim_h2)])
        vy_sc = np.array([compute_competition_score(y[d], make_priority(ids[d], sg[d], so[d]), ids[d])["score"] for d in sim_vy])
        fwd_s = compute_competition_score(y[fwd_tv], make_priority(ids[fwd_tv], sg[fwd_tv], so[fwd_tv]), ids[fwd_tv])["score"]
        fold_s = np.array([compute_competition_score(y[tv & (folds == f)], make_priority(ids[tv & (folds == f)], sg[tv & (folds == f)], so[tv & (folds == f)]), ids[tv & (folds == f)])["score"] for f in range(1, 6)])
        res[name] = dict(full=f_sc, priv=p_sc, vy=vy_sc, fwd=fwd_s, folds=fold_s,
                         auc=roc_auc_score(y[tv] > 1, sg[tv]), vy_cl=within_vy_pairwise(train.loc[cl], sg[cl]))

    ref = res["ref_0.67370"]
    rows = []
    for name, r in res.items():
        tp = make_priority(te_ids, *pol_test[name])
        d_full = r["full"].mean() - ref["full"].mean()
        d_priv = r["priv"].mean() - ref["priv"].mean()
        d_p05 = np.quantile(r["priv"], 0.05) - np.quantile(ref["priv"], 0.05)
        d_vy = r["vy"].mean() - ref["vy"].mean()
        d_fld = r["folds"].mean() - ref["folds"].mean()
        d_fwd = r["fwd"] - ref["fwd"]
        wf = (r["full"] > ref["full"]).mean()
        pass_g = (d_full > 0) and (d_priv > 0) and (d_p05 >= 0) and (d_vy > 0) and (d_fld >= 0) and (wf >= 0.55)
        rows.append(dict(
            method=name, pass_g=pass_g, d_full=d_full, d_priv=d_priv, win_full=wf, d_p05=d_p05,
            d_vy=d_vy, d_fld=d_fld, d_fwd=d_fwd, d_auc=r["auc"] - ref["auc"], d_vy_cl=r["vy_cl"] - ref["vy_cl"],
            swaps_vs_370=int(((tp > 0) & (ref_t_prio == 0)).sum()),
        ))

    board = pd.DataFrame(rows).sort_values(["pass_g", "d_full"], ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    print("\n=== 6-FAMILY CONSENSUS BENCHMARK DIRECTLY VS 0.67370 ===")
    print(board.round(5).to_string(index=False))

    if args.export:
        eligible = board.loc[board.pass_g]
        if not eligible.empty:
            winner = eligible.iloc[0].method
            p = make_priority(te_ids, *pol_test[winner])
            assert sorted(p[p > 0]) == list(range(1, 359))
            out_csv = HISTORY_DIR / f"aligned_specter_6fam_{winner}_top358.csv"
            pd.DataFrame({"id": te_ids, "priority": p}).to_csv(out_csv, index=False)
            validate_submission(out_csv, TEST_CSV)
            print(f"\nEXPORTED VERIFIED 6-FAMILY SUBMISSION: {out_csv} | SHA256={sha256(out_csv.read_bytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
