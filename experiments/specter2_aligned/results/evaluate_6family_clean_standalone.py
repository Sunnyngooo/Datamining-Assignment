"""Self-contained 6-Family Clean Ensemble & Unanimous Consensus benchmark (ZERO dependency on Downloads!).

Uses 100% repo-local artifacts:
  1. SPECTER2 GPU (3 seeds, RPS + Abstract-Teacher, author-free)
  2. SciNCL GPU (3 seeds, RPS + Abstract-Teacher, author-free)
  3. SciBERT GPU (3 seeds, RPS + Abstract-Teacher, author-free)
  4. BGE-Large 335M GPU (2 seeds, Dual-View, author-free)
  5. E5-Large 335M GPU (2 seeds, RPS + Abstract-Teacher, author-free)
  6. MPNet-Base GPU (2 seeds, RPS + Abstract-Teacher, author-free)
  7. 16-seed SPECTER2 e3+e4 (results/model/) + compact_abstract delta + abstract_teacher delta + author_dropout delta + listwise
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

from evaluate_grade_distribution import GAIN, read_distributions, validate_probabilities
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score

OUTPUT = HERE / "six_family_clean_20261211"
HISTORY_DIR = ROOT / "submissions/history"


def z_align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8) * ref.std() + ref.mean()


def within_vy_pairwise(df: pd.DataFrame, score: np.ndarray) -> float:
    y = df.Label.to_numpy()
    c = t = 0.0
    for (_, _), idx in df.groupby(["venue", "year"]).indices.items():
        if len(idx) < 2:
            continue
        yi, si = y[idx], score[idx]
        m = (yi[:, None] - yi[None, :]) > 0
        if not m.any():
            continue
        ds = si[:, None] - si[None, :]
        c += float((ds[m] > 0).sum()) + 0.5 * float((ds[m] == 0).sum())
        t += float(m.sum())
    return c / t


def load_zip_probs(zip_path: Path, keys, train, test, folds, sub_dir: str):
    ext = OUTPUT / sub_dir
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
            oof[k], te[k] = o, t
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
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_input(ROOT / "data/train.csv")
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds_df = pd.read_csv(ROOT / "data/folds/bge_oof_folds.csv", dtype={"id": str}).set_index("id").loc[train.id]
    folds = folds_df["fold"].to_numpy(dtype=int)

    # 1. Load 6 independent GPU backbones
    gpu3_oof, gpu3_te = load_zip_probs(OLD_EXP / "co3029_multibackbone_clean_gpu_results.zip", ("specter2", "scincl", "scibert"), train, test, folds, "gpu3")
    e5mp_oof, e5mp_te = load_zip_probs(OLD_EXP / "co3029_e5_mpnet_clean_results.zip", ("e5_large", "mpnet"), train, test, folds, "e5mp")
    with np.load(HERE / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as d:
        bge_oof_p, bge_te_p = d["oof_title"].astype(np.float64), d["test_title"].astype(np.float64)

    # 2. Load 16-seed e3+e4 SPECTER2
    m_dir = ROOT / "results/model"
    e3_oof = pd.read_csv(m_dir / "oof_title_e3_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
    e4_oof = pd.read_csv(m_dir / "oof_title_e4_8seed.csv", dtype={"id": str}).set_index("id").loc[train.id]["raw_gain"].to_numpy(dtype=np.float64)
    e3_te = pd.read_csv(m_dir / "test_raw_title_e3_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
    e4_te = pd.read_csv(m_dir / "test_raw_title_e4_8seed.csv", dtype={"id": str}).set_index("id").loc[test.id]["raw_gain"].to_numpy(dtype=np.float64)
    e34_oof, e34_te = 0.5 * (e3_oof + e4_oof), 0.5 * (e3_te + e4_te)

    # 3. Load repo-local clean deltas: abstract_teacher, compact_abstract, author_dropout, hard_pairs, listwise
    sl_npz = HERE / "shortlist_20261207/distillation_grades.npz"
    if not sl_npz.exists():
        sl_npz = OLD_EXP / "shortlist_20261207/distillation_grades.npz"
    with np.load(sl_npz, allow_pickle=False) as d:
        dt_oof = d["oof_with_abstract_teacher"] - d["oof_title_control"]
        dt_te = d["test_with_abstract_teacher"] - d["test_title_control"]
    at_gate_oof = 0.5 * np.clip(dt_oof @ GAIN - 0.3 * dt_oof[:, 0], -0.12, 0.12)
    at_ord_oof = 0.5 * np.clip(dt_oof @ GAIN, -0.12, 0.12)
    at_gate_te = 0.5 * np.clip(dt_te @ GAIN - 0.3 * dt_te[:, 0], -0.12, 0.12)
    at_ord_te = 0.5 * np.clip(dt_te @ GAIN, -0.12, 0.12)

    ct_oof, ct_te, _ = read_distributions(OLD_EXP / "compact_abstract_output/graded_results", train, test, folds, [42], "title")
    ca_oof, ca_te, _ = read_distributions(OLD_EXP / "compact_abstract_output/graded_results", train, test, folds, [42], "abstract")
    ct_te, ca_te = ct_te.mean(0), ca_te.mean(0)
    ca_dg_oof, ca_dg_te = (ca_oof - ct_oof) @ GAIN, (ca_te - ct_te) @ GAIN
    ca_dw_oof, ca_dw_te = ct_oof[:, 0] - ca_oof[:, 0], ct_te[:, 0] - ca_te[:, 0]
    ca_gate_oof = 0.25 * np.clip(ca_dg_oof + 0.5 * ca_dw_oof, -0.12, 0.12)
    ca_ord_oof = 0.25 * np.clip(ca_dg_oof, -0.12, 0.12)
    ca_gate_te = 0.25 * np.clip(ca_dg_te + 0.5 * ca_dw_te, -0.12, 0.12)
    ca_ord_te = 0.25 * np.clip(ca_dg_te, -0.12, 0.12)

    auth_dir = HERE / "author_dropout/graded_results" if (HERE / "author_dropout/graded_results").exists() else OLD_EXP / "author_dropout/graded_results"
    af_oof, af_te, _ = read_distributions(auth_dir, train, test, folds, [42])
    am_oof, am_te, _ = read_distributions(auth_dir, train, test, folds, [42], "authorless")
    d_auth_oof = 0.20 * np.clip((am_oof - af_oof) @ GAIN, -0.12, 0.12)
    d_auth_te = 0.20 * np.clip((am_te.mean(0) - af_te.mean(0)) @ GAIN, -0.12, 0.12)

    hp_oof, hp_te, _ = read_distributions(OLD_EXP / "hard_pairs_local_output/graded_results", train, test, folds, [42, 123])
    hp_oof, hp_te = hp_oof @ GAIN, hp_te.mean(0) @ GAIN
    lw_oof, lw_te, _ = read_distributions(OLD_EXP / "listwise_local_output/graded_results", train, test, folds, [42])
    lw_oof, lw_te = lw_oof @ GAIN, lw_te.mean(0) @ GAIN

    # Venue*year reliable calibration (fit strictly inside each outer fold on e34_oof!)
    from venue_year_calibration import fit_adjustments
    # Per-fold e34 test not needed; use full e34_te replicated for calibration helper
    ry_oof, ry_te, _ = fit_adjustments(train, test, folds, e34_oof, np.broadcast_to(e34_te, (5, len(test))), reliability=True)

    def build_policies(g3, e5mp, bge_p, e34, hp, lw, at_g, at_o, ca_g, ca_o, d_auth, ry):
        sp, sn, sb = g3["specter2"] @ GAIN, g3["scincl"] @ GAIN, g3["scibert"] @ GAIN
        e5, mp, bg = e5mp["e5_large"] @ GAIN, e5mp["mpnet"] @ GAIN, bge_p @ GAIN

        # 6 completely independent GPU backbones (equal weight, zero tuning!)
        six_models = [sp, sn, sb, bg, e5, mp]
        six_eq = sum(z_align(m, e34) for m in six_models) / 6.0
        # Weighted by scientific-domain strength (fixed prior: 20% sp, 18% sn, 16% sb, 16% e5, 16% bg, 14% mp)
        six_sci = (0.20 * z_align(sp, e34) + 0.18 * z_align(sn, e34) + 0.16 * z_align(sb, e34)
                   + 0.16 * z_align(e5, e34) + 0.16 * z_align(bg, e34) + 0.14 * z_align(mp, e34))

        # Rebuilt clean anchor (replaces old noisy 3-seed SPECTER2 with 16-seed e3+e4 + hard_pairs + reliable_year + compact_abs + abstract_teacher)
        anchor_g = 0.70 * e34 + 0.30 * z_align(hp, e34) + ry + ca_g + at_g
        anchor_o = 0.70 * e34 + 0.30 * z_align(hp, e34) + ry + ca_o + at_o

        # Ordering combining anchor + all 6 independent backbones + listwise + author-masking
        ord_6fam = 0.35 * anchor_o + 0.55 * z_align(six_sci, anchor_o) + 0.10 * z_align(lw, anchor_o) + 0.5 * d_auth

        # Unanimous / supermajority consensus on top of clean 16-seed anchor
        c6_all = consensus_delta(anchor_g, six_models, min_agree=6, scale=0.65)
        c6_5of6 = consensus_delta(anchor_g, six_models, min_agree=5, scale=0.50)
        c7_6of7 = consensus_delta(anchor_g, [*six_models, lw], min_agree=6, scale=0.50)

        return {
            "pure_6fam_equal": (six_eq, six_eq),
            "pure_6fam_plus_deltas": (six_sci + ca_g + at_g + 0.5 * d_auth, six_sci + ca_o + at_o + 0.5 * d_auth),
            "anchor_16seed_clean": (anchor_g, anchor_o),
            "anchor_plus_ord6fam": (anchor_g, ord_6fam),
            "anchor_cons6_all6": (anchor_g + c6_all, ord_6fam),
            "anchor_cons6_5of6": (anchor_g + c6_5of6, ord_6fam),
            "anchor_cons7_6of7": (anchor_g + c7_6of7, ord_6fam),
            "blend_50anchor_50sixfam": (
                0.50 * anchor_g + 0.50 * z_align(six_sci, anchor_g) + 0.5 * d_auth,
                0.45 * anchor_o + 0.45 * z_align(six_sci, anchor_o) + 0.10 * z_align(lw, anchor_o) + 0.5 * d_auth,
            ),
            "blend_65anchor_35sixfam": (
                0.65 * anchor_g + 0.35 * z_align(six_sci, anchor_g) + 0.5 * d_auth,
                0.45 * anchor_o + 0.45 * z_align(six_sci, anchor_o) + 0.10 * z_align(lw, anchor_o) + 0.5 * d_auth,
            ),
        }

    pol_oof = build_policies(gpu3_oof, e5mp_oof, bge_oof_p, e34_oof, hp_oof, lw_oof, at_gate_oof, at_ord_oof, ca_gate_oof, ca_ord_oof, d_auth_oof, ry_oof)
    pol_test = build_policies(gpu3_te, e5mp_te, bge_te_p, e34_te, hp_te, lw_te, at_gate_te, at_ord_te, ca_gate_te, ca_ord_te, d_auth_te, ry_te)

    ids = train.id.to_numpy(dtype=str)
    y = train.Label.to_numpy()
    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    fwd_tv = tv & train.year.ge(2022).to_numpy()

    # Exact same 600 paired Test.csv venue/year simulations as our previous benchmark!
    rng = np.random.default_rng(20261210)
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

    te_ids = test.id.to_numpy(dtype=str)
    p387 = pd.read_csv(HISTORY_DIR / "aligned_specter_cons5_65_ord_4bb_e34_lw_zabs15_top358.csv", dtype={"id": str}).set_index("id").loc[test.id]["priority"].to_numpy()

    rows = []
    for name, (sg, so) in pol_oof.items():
        f_sc = np.array([compute_competition_score(y[d], make_priority(ids[d], sg[d], so[d]), ids[d])["score"] for d in sim_idx])
        p_sc = np.array([compute_competition_score(y[d][h], make_priority(ids[d], sg[d], so[d])[h], ids[d][h])["score"] for d, h in zip(sim_idx, sim_h2)])
        vy_sc = np.array([compute_competition_score(y[d], make_priority(ids[d], sg[d], so[d]), ids[d])["score"] for d in sim_vy])
        fwd_s = compute_competition_score(y[fwd_tv], make_priority(ids[fwd_tv], sg[fwd_tv], so[fwd_tv]), ids[fwd_tv])["score"]
        fold_s = np.array([compute_competition_score(y[tv & (folds == f)], make_priority(ids[tv & (folds == f)], sg[tv & (folds == f)], so[tv & (folds == f)]), ids[tv & (folds == f)])["score"] for f in range(1, 6)])
        tp = make_priority(te_ids, *pol_test[name])
        rows.append(dict(
            method=name,
            full_596=f_sc.mean(),
            priv_298=p_sc.mean(),
            priv_p05=np.quantile(p_sc, 0.05),
            vy_596=vy_sc.mean(),
            folds5_tv=fold_s.mean(),
            fwd22_26_tv=fwd_s,
            auc_tv=roc_auc_score(y[tv] > 1, sg[tv]),
            vy_cl=within_vy_pairwise(train.loc[cl], sg[cl]),
            swaps_vs_387=int(((tp > 0) & (p387 == 0)).sum()),
        ))

    board = pd.DataFrame(rows).sort_values("full_596", ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    print("=== 6-FAMILY STANDALONE & CONSENSUS BENCHMARK (REFERENCE 0.67370 HAD full_596=0.62463, priv_298=0.63028, fwd=0.64280) ===")
    print(board.round(5).to_string(index=False))

    if args.export:
        winner = board.iloc[0].method
        p = make_priority(te_ids, *pol_test[winner])
        assert sorted(p[p > 0]) == list(range(1, 359))
        out_csv = HISTORY_DIR / f"aligned_specter_6fam_{winner}_top358.csv"
        pd.DataFrame({"id": te_ids, "priority": p}).to_csv(out_csv, index=False)
        validate_submission(out_csv, TEST_CSV)
        print(f"\nEXPORTED #1 6-FAMILY SUBMISSION: {out_csv} | SHA256={sha256(out_csv.read_bytes()).hexdigest()[:16]} | swaps_vs_067387={int(board.iloc[0].swaps_vs_387)}")


if __name__ == "__main__":
    main()
