"""Evaluate GPU Full Fine-Tune 3-backbone blended into the title backbone without diluting abstract deltas."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, UPPER, priority_order
from evaluate_daily_shortlist import AUTHOR, OUTPUT as SL_OUT, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN
from evaluate_multibackbone_clean import (
    AUDIT_JSON,
    CHAMPION,
    CHAMPION_CSV,
    EVAL_SEEDS,
    load_colab_results,
    within_vy_pairwise,
    within_vy_worth_auc,
    z_align,
)
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score

OUTPUT = HERE / "gpu_multibackbone_final_20261209"
CANDIDATES = ROOT / "submissions/candidates"
GPU_ZIP = HERE / "co3029_multibackbone_clean_gpu_results.zip"
FIVE_ENC_CACHE = HERE / "clean_5enc_20261208/five_enc_aligned.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    te_ids = test.id.to_numpy(dtype=str)
    champ_priority = make_priority(te_ids, *deployed_base[CHAMPION])
    saved_champ = pd.read_csv(CHAMPION_CSV, dtype={"id": str})
    np.testing.assert_array_equal(saved_champ.id, te_ids)
    np.testing.assert_array_equal(saved_champ.priority, champ_priority)

    bb_oof, bb_test = load_colab_results(GPU_ZIP, train, test, folds)
    with np.load(FIVE_ENC_CACHE, allow_pickle=False) as d5:
        oof_5enc = d5["oof_abs"] @ GAIN
        test_5enc = d5["test_abs"] @ GAIN

    def make_cands(pol, bb_p, g5):
        champ = pol[CHAMPION]
        abs_b = pol[ABSTRACT]
        # Pure abstract-teacher delta (from 0.66851 -> 0.67191)
        d_absteach = (champ[0] - abs_b[0], champ[1] - abs_b[1])
        d_auth = (pol[AUTHOR][0] - abs_b[0], pol[AUTHOR][1] - abs_b[1])

        # GPU 3-backbone equal prob (specter2 + scincl + scibert)
        p3 = (bb_p["specter2"] + bb_p["scincl"] + bb_p["scibert"]) / 3.0
        g3 = p3 @ GAIN
        w3 = 0.85 * g3 + 0.15 * (1.0 - p3[:, 0])

        # GPU 2 diverse backbones (scincl + scibert)
        p2 = 0.5 * bb_p["scincl"] + 0.5 * bb_p["scibert"]
        g2 = p2 @ GAIN
        w2 = 0.85 * g2 + 0.15 * (1.0 - p2[:, 0])

        def keep_deltas(sel_other, ord_other, w):
            # Blend into abs_b (title+reliable_year+compact_abs), then add FULL abstract_teacher delta!
            g = (1 - w) * abs_b[0] + w * z_align(sel_other, abs_b[0]) + d_absteach[0]
            o = (1 - w) * abs_b[1] + w * z_align(ord_other, abs_b[1]) + d_absteach[1]
            return (g, o)

        def add_auth(pair, scale=0.5):
            return (pair[0] + scale * d_auth[0], pair[1] + scale * d_auth[1])

        c_3bb_20 = keep_deltas(g3, g3, 0.20)
        c_3bb_30 = keep_deltas(g3, g3, 0.30)
        c_3bb_w20 = keep_deltas(w3, g3, 0.20)
        c_2bb_20 = keep_deltas(g2, g2, 0.20)
        c_2bb_25 = keep_deltas(g2, g2, 0.25)
        c_2bb_w25 = keep_deltas(w2, g2, 0.25)

        return {
            CHAMPION: champ,
            "gpu_3bb_20_keep": c_3bb_20,
            "gpu_3bb_30_keep": c_3bb_30,
            "gpu_3bb_w20_keep": c_3bb_w20,
            "gpu_div2bb_20_keep": c_2bb_20,
            "gpu_div2bb_25_keep": c_2bb_25,
            "gpu_div2bb_w25_keep": c_2bb_w25,
            "gpu_3bb_20_auth50": add_auth(c_3bb_20, 0.5),
            "gpu_div2bb_20_auth50": add_auth(c_2bb_20, 0.5),
            "gpu_div2bb_25_auth50": add_auth(c_2bb_25, 0.5),
            "gpu_3bb_20_5enc10_auth50": (
                0.70 * abs_b[0] + 0.20 * z_align(g3, abs_b[0]) + 0.10 * z_align(g5, abs_b[0]) + d_absteach[0] + 0.5 * d_auth[0],
                0.70 * abs_b[1] + 0.20 * z_align(g3, abs_b[1]) + 0.10 * z_align(g5, abs_b[1]) + d_absteach[1] + 0.5 * d_auth[1],
            ),
            "gpu_div2bb_20_5enc10_auth50": (
                0.70 * abs_b[0] + 0.20 * z_align(g2, abs_b[0]) + 0.10 * z_align(g5, abs_b[0]) + d_absteach[0] + 0.5 * d_auth[0],
                0.70 * abs_b[1] + 0.20 * z_align(g2, abs_b[1]) + 0.10 * z_align(g5, abs_b[1]) + d_absteach[1] + 0.5 * d_auth[1],
            ),
        }

    pol_oof = make_cands(oof_base, bb_oof, oof_5enc)
    pol_test = make_cands(deployed_base, bb_test, test_5enc)

    tv = train.venue.isin(test.venue).to_numpy()
    cl = train.venue.isin(["cav", "lics"]).to_numpy()
    fwd = train.year.ge(2022).to_numpy()
    y_tv = train.Label.to_numpy()[tv]
    tr_ids = train.id.to_numpy(dtype=str)
    y_all = train.Label.to_numpy()

    def fwd_score(pair):
        p = make_priority(tr_ids[fwd], pair[0][fwd], pair[1][fwd])
        return compute_competition_score(y_all[fwd], p, tr_ids[fwd])["score"]

    champ_auc = roc_auc_score(y_tv > 1, pol_oof[CHAMPION][0][tv])
    champ_vy_tv = within_vy_pairwise(train.loc[tv], pol_oof[CHAMPION][0][tv])
    champ_vy_cl = within_vy_pairwise(train.loc[cl], pol_oof[CHAMPION][0][cl])
    champ_vy_w1 = within_vy_worth_auc(train.loc[tv], pol_oof[CHAMPION][0][tv])
    champ_fwd = fwd_score(pol_oof[CHAMPION])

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
        auc_tv = roc_auc_score(y_tv > 1, pair[0][tv])
        vy_tv = within_vy_pairwise(train.loc[tv], pair[0][tv])
        vy_cl = within_vy_pairwise(train.loc[cl], pair[0][cl])
        vy_w1 = within_vy_worth_auc(train.loc[tv], pair[0][tv])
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
        g6 = auc_tv > champ_auc
        g7 = r_hash not in submitted_hashes
        passed = bool(g1 and g2 and g3 and g4 and g5 and g6 and g7)

        rows.append(dict(
            method=name,
            pass_7=passed,
            d_auc=auc_tv - champ_auc,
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
            changed=int((t_prio != champ_priority).sum()),
            ranking_sha256=r_hash,
        ))

    board = pd.DataFrame(rows).sort_values(["pass_7", "worst_scope", "mean_scope"], ascending=False)
    board.to_csv(OUTPUT / "leaderboard.csv", index=False)
    cols = ["method", "pass_7", "d_auc", "d_vy_tv", "d_vy_cl", "d_vy_w1", "d_all", "d_bal", "d_fld", "d_yr", "d_fwd", "min_win", "swaps"]
    print("=== GPU FULL FINE-TUNE 7-GATE ANTI-OVERFIT LEADERBOARD VS 0.67191 ===")
    print(board[cols].round(5).to_string(index=False))

    selected = None
    eligible = board.loc[board.pass_7]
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
        print("\nEXPORTED VERIFIED GPU 7-GATE SUBMISSION:", out_csv)
        print("SHA-256:", selected["sha256"])

    (OUTPUT / "decision.json").write_text(json.dumps(dict(selected=selected, eval_seeds=EVAL_SEEDS), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
