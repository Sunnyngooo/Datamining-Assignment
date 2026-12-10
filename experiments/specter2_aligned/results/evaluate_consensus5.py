"""Test Unanimous 4-Backbone Consensus Selection + Clean Author-Free Multi-Backbone Ordering vs 0.67215."""
import sys
from pathlib import Path
from hashlib import sha256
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

import author_history as ah, calibrate_grade_priors as cgp, compact_abstract_delta as cad
import confirm_calibrated_candidate as ccc, ensemble_calibrated_rank as ecr
import evaluate_consensus_and_authors as eca, evaluate_daily_shortlist as eds, shortlist_verifier as sv

cad.HERE = OLD_EXP; cad.TRAINED = OLD_EXP / "compact_abstract_output/graded_results"
cgp.HERE = OLD_EXP; eca.HERE = OLD_EXP; ecr.HERE = OLD_EXP
ccc.HERE = OLD_EXP; ccc.LOCAL_GPU_OUTPUT = OLD_EXP / "venue_weighted_local_gpu"
sv.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
ah.ORDINAL_OUTPUT = OLD_EXP / "ordinal_kaggle_output/ordinal_results"
SL_OUT = RESULTS_EXP / "shortlist_20261207" if (RESULTS_EXP / "shortlist_20261207/distillation_grades.npz").exists() else OLD_EXP / "shortlist_20261207"
eds.OUTPUT = SL_OUT
eds.HERE = RESULTS_EXP if (RESULTS_EXP / "author_dropout/graded_results").exists() else OLD_EXP

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT
from evaluate_daily_shortlist import AUTHOR, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN, read_distributions
from evaluate_multibackbone_clean import CHAMPION, EVAL_SEEDS, load_colab_results, within_vy_pairwise, within_vy_worth_auc, z_align
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)
bb_oof, bb_test = load_colab_results(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", train, test, folds)

with np.load(ROOT / "bge_large_dual.npz", allow_pickle=False) as d:
    bge_oof = d["oof_title"].astype(np.float64) @ GAIN
    bge_te = d["test_title"].astype(np.float64) @ GAIN

# Clean e3+e4 (16 seeds, NO overfit e5!)
m_dir = ROOT / "results/model"
e34_oof = sum(pd.read_csv(m_dir / f"oof_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0
e34_te = sum(pd.read_csv(m_dir / f"test_raw_title_{ep}_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64) for ep in ("e3", "e4")) / 2.0

# Existing high-VY-CL clean models: listwise_1seed + author_masked_1seed
lw_oof, lw_te, _ = read_distributions(OLD_EXP / "listwise_local_output/graded_results", train, test, folds, [42])
lw_oof, lw_te = lw_oof @ GAIN, lw_te.mean(0) @ GAIN
am_oof, am_te, _ = read_distributions(eds.HERE / "author_dropout/graded_results", train, test, folds, [42], "authorless")
am_oof, am_te = am_oof @ GAIN, am_te.mean(0) @ GAIN


def unanimous_delta(base_score, models_list, scale=0.35):
    """Apply a delta ONLY where ALL independent backbones agree on the sign vs base_score!"""
    diffs = np.stack([z_align(m, base_score) - base_score for m in models_list], axis=0)
    all_pos = np.all(diffs > 0, axis=0)
    all_neg = np.all(diffs < 0, axis=0)
    agree = all_pos | all_neg
    # Use conservative median across the 4 backbones only where all 4 agree!
    med = np.median(diffs, axis=0)
    return np.where(agree, scale * np.clip(med, -0.10, 0.10), 0.0)


def build_cands(pol, bb_p, bge_g, e34, lw, am):
    champ_g, champ_o = pol[CHAMPION]
    d_auth_o = pol[AUTHOR][1] - pol[ABSTRACT][1]
    sp_g = bb_p["specter2"] @ GAIN
    sn_g = bb_p["scincl"] @ GAIN
    sb_g = bb_p["scibert"] @ GAIN
    g3 = (sp_g + sn_g + sb_g) / 3.0
    g4 = 0.25 * (z_align(sp_g, champ_o) + z_align(sn_g, champ_o) + z_align(sb_g, champ_o) + z_align(bge_g, champ_o))

    # Reference 0.67215
    ref_067215_o = 0.55 * champ_o + 0.25 * z_align(g3, champ_o) + 0.20 * z_align(bge_g, champ_o) + 0.5 * d_auth_o

    # Unanimous 4-backbone consensus delta on selection
    u4_sel_35 = unanimous_delta(champ_g, [sp_g, sn_g, sb_g, bge_g], scale=0.35)
    u4_sel_50 = unanimous_delta(champ_g, [sp_g, sn_g, sb_g, bge_g], scale=0.50)
    u4_sel_75 = unanimous_delta(champ_g, [sp_g, sn_g, sb_g, bge_g], scale=0.75)
    # 5-model unanimous consensus (4 GPU backbones + 16-seed e34)
    u5_sel_50 = unanimous_delta(champ_g, [sp_g, sn_g, sb_g, bge_g, e34], scale=0.50)

    # Stronger clean 0-swap orderings
    ord_4bb_45 = 0.55 * champ_o + 0.45 * g4 + 0.5 * d_auth_o
    ord_4bb_55 = 0.45 * champ_o + 0.55 * g4 + 0.5 * d_auth_o
    ord_4bb_lw_am = 0.45 * champ_o + 0.35 * g4 + 0.10 * z_align(lw, champ_o) + 0.10 * z_align(am, champ_o) + 0.5 * d_auth_o
    ord_4bb_e34_lw = 0.40 * champ_o + 0.35 * g4 + 0.15 * z_align(e34, champ_o) + 0.10 * z_align(lw, champ_o) + 0.5 * d_auth_o

    return {
        CHAMPION: (champ_g, champ_o),
        "ref_067215": (champ_g, ref_067215_o),
        # 0-swap clean ordering upgrades vs 0.67215
        "ord_4bb_45_auth50": (champ_g, ord_4bb_45),
        "ord_4bb_55_auth50": (champ_g, ord_4bb_55),
        "ord_4bb_lw_am": (champ_g, ord_4bb_lw_am),
        "ord_4bb_e34_lw": (champ_g, ord_4bb_e34_lw),
        # Unanimous 4/5-backbone consensus selection + best ordering
        "cons4_35_ord067215": (champ_g + u4_sel_35, ref_067215_o),
        "cons4_50_ord067215": (champ_g + u4_sel_50, ref_067215_o),
        "cons4_75_ord067215": (champ_g + u4_sel_75, ref_067215_o),
        "cons5_50_ord_4bb_e34_lw": (champ_g + u5_sel_50, ord_4bb_e34_lw),
        "cons4_50_ord_4bb_e34_lw": (champ_g + u4_sel_50, ord_4bb_e34_lw),
    }


pol_oof = build_cands(oof_base, bb_oof, bge_oof, e34_oof, lw_oof, am_oof)
pol_test = build_cands(deployed_base, bb_test, bge_te, e34_te, lw_te, am_te)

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
    _, rep = evaluate_train(train, held, pol_oof, seeds=seeds, reference="ref_067215")
    reps.append(rep.assign(evaluation=label))
full = pd.concat(reps, ignore_index=True)
delta = full.pivot_table(index="method", columns="scope", values="delta", aggfunc="mean")
wins = full.loc[full.scope.isin(["all_train", "balanced_train_venues"])].groupby("method").win_fraction.min()

rows = []
for name, pair in pol_oof.items():
    t_prio = make_priority(te_ids, *pol_test[name])
    rows.append(dict(
        method=name,
        d_auc=roc_auc_score(y_tv > 1, pair[0][tv]) - c_auc,
        d_vy_cl=within_vy_pairwise(train.loc[cl], pair[0][cl]) - c_vy_cl,
        d_all_vs_215=float(delta.loc[name, "all_train"]),
        d_bal_vs_215=float(delta.loc[name, "balanced_train_venues"]),
        d_fld_vs_215=float(delta.loc[name, "grouped_folds"]),
        d_yr_vs_215=float(delta.loc[name, "year_segments_oof"]),
        d_fwd_vs_191=fwd_s(pair) - c_fwd,
        min_w_vs_215=float(wins.loc[name]),
        swaps=int(((t_prio > 0) & (c_prio == 0)).sum()),
    ))
board = pd.DataFrame(rows).sort_values("d_all_vs_215", ascending=False)
print("=== DIRECT COMPARISON VS 0.67215 (ref_067215) ===")
print(board.round(5).to_string(index=False))

# Also check shortlist size K sensitivity on ref_067215 (strictly on OOF!)
print("\n=== SHORTLIST SIZE K SENSITIVITY ON ref_067215 (OOF all_train, 500 draws) ===")
rng = np.random.default_rng(20261210)
g_ref, o_ref = pol_oof["ref_067215"]
draws = [rng.choice(len(train), size=596, replace=False) for _ in range(400)]
for k in (340, 348, 354, 358, 362, 368, 376):
    sc = []
    for idx in draws:
        p = make_priority(tr_ids[idx], g_ref[idx], o_ref[idx], fraction=k / 596.0)
        sc.append(compute_competition_score(y_all[idx], p, tr_ids[idx])["score"])
    print(f"  K={k:3d} ({k/596:.3f}): mean OOF = {np.mean(sc):.5f}")
