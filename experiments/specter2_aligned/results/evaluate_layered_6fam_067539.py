"""Benchmark clean 6-family upgrades DIRECTLY against 0.67387 (cons5_65_ord_4bb_e34_lw_zabs15)
across all 6 local test-set protocols (exact Test.csv venue/year mix, 600 paired simulations).
"""
import sys
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"d:\HK261\Data\Datamining-Assignment")
SCRIPTS_EXP = ROOT / "experiments/specter2_aligned/scripts"
HERE = ROOT / "experiments/specter2_aligned/results"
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
from evaluate_e5_mpnet_consensus import consensus_delta
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

bb_oof, bb_te = load_colab_results(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", train, test, folds)
ext_e5 = HERE / "e5_mpnet_consensus_20261211/extracted"
e5_oof_p = np.load(ext_e5 / "e5_large_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
e5_te_p = np.load(ext_e5 / "e5_large_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)
mp_oof_p = np.load(ext_e5 / "mpnet_predictions.npz", allow_pickle=False)["oof_mean"].astype(np.float64)
mp_te_p = np.load(ext_e5 / "mpnet_predictions.npz", allow_pickle=False)["test_mean"].astype(np.float64)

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

def zshift(d, m):
    out = np.zeros_like(d)
    out[m] = np.clip(d[m] - d[m].mean(), -0.15, 0.15)
    return out

zabs_oof, zabs_te = zshift(a3_oof - t3_oof, tr_has), zshift(a3_te - t3_te, te_has)


def build_cands(pol, bb_p, bge_p, e5_p, mp_p, e34, lw_g, zabs):
    champ_g, champ_o = pol[CHAMPION]
    d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]

    sp_g, sn_g, sb_g = bb_p["specter2"] @ GAIN, bb_p["scincl"] @ GAIN, bb_p["scibert"] @ GAIN
    bg_g, e5_g, mp_g = bge_p @ GAIN, e5_p @ GAIN, mp_p @ GAIN

    # Upper-tail probability P(Label >= 4) averaged across all 6 independent GPU backbones
    p45_6fam = (bb_p["specter2"][:, 3:].sum(1) + bb_p["scincl"][:, 3:].sum(1) + bb_p["scibert"][:, 3:].sum(1)
                + bge_p[:, 3:].sum(1) + e5_p[:, 3:].sum(1) + mp_p[:, 3:].sum(1)) / 6.0

    g4 = 0.25 * (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o) + z_align(bg_g, champ_o))
    g6 = (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o) + z_align(bg_g, champ_o) + z_align(e5_g, champ_o) + z_align(mp_g, champ_o)) / 6.0

    # Exact 0.67387 reference
    sel_387 = champ_g + consensus_delta(champ_g, [sp_g, sn_g, sb_g, bg_g, e34], scale=0.65)
    ord_387 = 0.40 * champ_o + 0.35 * g4 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs

    # 1. Clean 0-swap ordering upgrades on exact 0.67387 shortlist
    ord_6bb_zabs = 0.35 * champ_o + 0.40 * g6 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs
    ord_6bb_zabs_p45 = ord_6bb_zabs + 0.08 * (z_align(p45_6fam, champ_o) - champ_o)
    ord_6bb_strong = 0.30 * champ_o + 0.45 * g6 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw_g, champ_o) + 0.5 * d_auth_o + 0.15 * zabs

    # 2. Layered consensus on TOP of 0.67387 (keeps 5/5 core intact, adds conservative E5+MPNet unanimous 2/2 confirmation!)
    d_e5_mp = consensus_delta(sel_387, [e5_g, mp_g], min_agree=2, scale=0.20, clip_val=0.06)
    d_e5_mp_30 = consensus_delta(sel_387, [e5_g, mp_g], min_agree=2, scale=0.30, clip_val=0.08)
    # 3. 5-of-5 core + unanimous 7/7 boost (only amplifies where ALL 7 agree!)
    d_all7 = consensus_delta(champ_g, [sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, e34], min_agree=7, scale=0.35, clip_val=0.08)
    # 4. 50/50 blend between 0.67387 selection and 6/7 selection (stabilized consensus!)
    sel_6of7 = champ_g + consensus_delta(champ_g, [sp_g, sn_g, sb_g, bg_g, e5_g, mp_g, e34], min_agree=6, scale=0.65)
    sel_hyb_50 = 0.50 * sel_387 + 0.50 * sel_6of7
    sel_hyb_65 = 0.65 * sel_387 + 0.35 * sel_6of7

    return {
        "ref_0.67387": (sel_387, ord_387),
        "ord0_6bb_zabs": (sel_387, ord_6bb_zabs),
        "ord0_6bb_zabs_p45": (sel_387, ord_6bb_zabs_p45),
        "ord0_6bb_strong": (sel_387, ord_6bb_strong),
        "layered_e5mp_20": (sel_387 + d_e5_mp, ord_6bb_zabs),
        "layered_e5mp_30": (sel_387 + d_e5_mp_30, ord_6bb_zabs),
        "cons5_plus_all7_35": (sel_387 + d_all7, ord_6bb_zabs),
        "hybrid_65_cons5_35_cons6of7": (sel_hyb_65, ord_6bb_zabs),
        "hybrid_50_cons5_50_cons6of7": (sel_hyb_50, ord_6bb_zabs),
    }


pol_oof = build_cands(oof_base, bb_oof, bge_oof_p, e5_oof_p, mp_oof_p, e34_oof, lw_oof, zabs_oof)
pol_test = build_cands(deployed_base, bb_te, bge_te_p, e5_te_p, mp_te_p, e34_te, lw_te, zabs_te)

ids, y = train.id.to_numpy(dtype=str), train.Label.to_numpy()
tv = train.venue.isin(test.venue).to_numpy()
cl = train.venue.isin(["cav", "lics"]).to_numpy()
fwd_tv = tv & train.year.ge(2022).to_numpy()
te_ids = test.id.to_numpy(dtype=str)

# Verify exact 0.67387 reproduction
p387_saved = pd.read_csv(ROOT / "submissions/history/aligned_specter_cons5_65_ord_4bb_e34_lw_zabs15_top358.csv", dtype={"id": str}).set_index("id").loc[test.id]["priority"].to_numpy()
p387_repro = make_priority(te_ids, *pol_test["ref_0.67387"])
assert np.array_equal(p387_saved, p387_repro), "Exact 0.67387 reproduction failed!"
print("VERIFIED: Exact 0.67387 CSV reproduced byte-for-byte!")

rng = np.random.default_rng(20261212)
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

ref = res["ref_0.67387"]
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
    all_pos = (d_full > 0) and (d_priv > 0) and (d_vy > 0) and (d_fld >= 0) and (d_fwd >= 0) and (wf >= 0.55)
    rows.append(dict(
        method=name, all_pos=all_pos, d_full=d_full, d_priv=d_priv, win_full=wf, d_p05=d_p05,
        d_vy=d_vy, d_fld=d_fld, d_fwd=d_fwd, d_auc=r["auc"] - ref["auc"], d_vy_cl=r["vy_cl"] - ref["vy_cl"],
        swaps_vs_387=int(((tp > 0) & (p387_saved == 0)).sum()),
    ))

board = pd.DataFrame(rows).sort_values(["all_pos", "d_full"], ascending=False)
print("\n=== DIRECT BENCHMARK VS 0.67387 ON ALL 6 LOCAL TEST PROTOCOLS ===")
print(board.round(5).to_string(index=False))

# Export top 0-swap and top consensus candidates that strictly beat 0.67387
out_dir = ROOT / "submissions/history"
for tag, sub in [
    ("0swap_best", board.loc[(board.swaps_vs_387 == 0) & (board.d_full > 0)]),
    ("layered_best", board.loc[(board.swaps_vs_387 > 0) & (board.d_full > 0)]),
]:
    if sub.empty:
        continue
    w = sub.iloc[0].method
    p = make_priority(te_ids, *pol_test[w])
    assert sorted(p[p > 0]) == list(range(1, 359))
    out = out_dir / f"aligned_specter_067387_{w}_top358.csv"
    pd.DataFrame({"id": te_ids, "priority": p}).to_csv(out, index=False)
    validate_submission(out, TEST_CSV)
    print(f"\nEXPORTED ({tag}): {out} | SHA256={sha256(out.read_bytes()).hexdigest()[:16]} | swaps={int(sub.iloc[0].swaps_vs_387)}")
    if int(sub.iloc[0].swaps_vs_387) > 0:
        m = test.assign(old_p=p387_saved, new_p=p)
        print("  ADDED:", m.loc[(m.old_p==0)&(m.new_p>0), ["id","venue","year","new_p","title"]].to_string(index=False))
        print("  REMOVED:", m.loc[(m.old_p>0)&(m.new_p==0), ["id","venue","year","old_p","title"]].to_string(index=False))
