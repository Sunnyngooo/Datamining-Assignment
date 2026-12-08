"""Train Joint 5-Encoder Clean RPS+Abstract-Teacher and run strict 7-gate anti-overfit evaluation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from abstract_sections import embed_sections, load_sections
from build_submission import load_embeddings
from calibrate_grade_priors import prepare_grade_prior_policies
from evaluate_consensus_and_authors import ABSTRACT, priority_order
from evaluate_daily_shortlist import AUTHOR, OUTPUT as SL_OUT, evaluate_train, load_policies
from evaluate_grade_distribution import GAIN, read_distributions, validate_probabilities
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
from fetch_openalex_metadata import doi_keys
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from specter_adapter_ablation import ADAPTER_REVISION, BASE_REVISION, MODES as ADAPTER_MODES, OUTPUT as ADAPTER_OUT
from src.data.text import normalize_title
from src.metrics import compute_competition_score

OUTPUT = HERE / "clean_5enc_20261208"
CANDIDATES = ROOT / "submissions/candidates"
COLAB_DIR = HERE / "multibackbone_clean_20261208/colab_extracted"
SEEDS = (42, 123, 456, 789, 1001, 1002, 1003, 1004, 1005, 1006)
YEAR_BLOCKS = ((2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026))


class FiveEncHead(nn.Module):
    def __init__(self, in_dim: int, abs_dim: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.grade_head = nn.Linear(128, 5)
        self.abs_head = nn.Linear(128, abs_dim)

    def forward(self, x, return_abs: bool = False):
        h = self.net(x)
        logits = self.grade_head(h)
        if return_abs:
            return logits, self.abs_head(h)
        return logits


def rps_loss(logits, labels):
    probs = logits.softmax(dim=1)
    gain_vals = torch.linspace(0.0, 1.0, 5, device=logits.device)
    gain_mse = F.mse_loss(probs @ gain_vals, labels.float() / 4.0)
    threshold = labels[:, None].gt(torch.arange(4, device=logits.device)).float()
    cumulative = 1.0 - probs.cumsum(dim=1)[:, :-1]
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=logits.device)
    rps = ((cumulative - threshold).square() * weights).sum(dim=1).mean() / weights.sum()
    return 0.45 * F.cross_entropy(logits, labels) + 2.5 * rps + 0.5 * gain_mse


def load_specter_cached(papers):
    ids = papers.id.to_numpy(dtype=str)
    sig = sha256(papers[["id", "title"]].to_csv(index=False).encode("utf-8")).hexdigest()
    cache = ADAPTER_OUT / f"specter_title_{BASE_REVISION[:10]}_{ADAPTER_REVISION[:10]}_{sig[:12]}.npz"
    with np.load(cache, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["ids"], ids)
        return [d[m].astype(np.float32) for m in ADAPTER_MODES]


def load_5enc_views(papers):
    views = load_specter_cached(papers)  # specter2_base (768), specter2_cls (768)
    views.append(load_embeddings(papers.id.to_numpy()).astype(np.float32))  # bge (768)
    for bb in ("scincl", "scibert"):
        with np.load(COLAB_DIR / f"{bb}_predictions.npz", allow_pickle=False) as d:
            all_ids = np.concatenate([d["train_ids"].astype(str), d["test_ids"].astype(str)])
            np.testing.assert_array_equal(all_ids, papers.id.to_numpy(dtype=str))
            views.append(d["clean_title_embeddings"].astype(np.float32))  # 1536 each
    return views


def scale_views(views, meta, fit_idx):
    blocks = []
    for v in views:
        c = v - v[fit_idx].mean(axis=0, keepdims=True)
        s = float(np.sqrt(np.mean(c[fit_idx] ** 2))) + 1e-6
        blocks.append(c / s)
    m_mean = meta[fit_idx].mean(axis=0, keepdims=True)
    m_std = meta[fit_idx].std(axis=0, keepdims=True) + 1e-6
    blocks.append(2.0 * (meta - m_mean) / m_std)
    return np.column_stack(blocks).astype(np.float32)


def fit_5enc(x_fit, y_fit, abs_t, abs_m, x_query, *, abs_weight: float, seeds, device):
    xf = torch.as_tensor(x_fit, device=device)
    yf = torch.as_tensor(y_fit, dtype=torch.long, device=device)
    af = torch.as_tensor(abs_t, dtype=torch.float32, device=device)
    mf = torch.as_tensor(abs_m, dtype=torch.float32, device=device)
    xq = torch.as_tensor(x_query, device=device)
    preds = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = FiveEncHead(x_fit.shape[1], abs_dim=abs_t.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.025)
        model.train()
        for _ in range(24):
            for idx in torch.randperm(len(xf), device=device).split(96):
                logits, ap = model(xf[idx], return_abs=True)
                loss = rps_loss(logits, yf[idx])
                if abs_weight > 0.0 and mf[idx].sum() > 0:
                    err = (ap - af[idx]).square().mean(dim=1)
                    loss = loss + abs_weight * (err * mf[idx]).sum() / mf[idx].sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.inference_mode():
            preds.append(model(xq).softmax(dim=1).cpu().numpy())
    return np.mean(preds, axis=0).astype(np.float64)


def train_5enc_aligned(train, test, folds, views, meta, abstract, supported, device):
    cache = OUTPUT / "five_enc_aligned.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as d:
            return d["oof_ctrl"], d["test_ctrl"], d["oof_abs"], d["test_abs"]

    n_tr = len(train)
    test_rows = np.arange(n_tr, n_tr + len(test))
    labels = train.Label.to_numpy(dtype=np.int64) - 1
    dois = doi_keys(train).to_numpy()
    titles = normalize_title(train.title).to_numpy()

    oof_ctrl = np.full((n_tr, 5), np.nan, dtype=np.float64)
    oof_abs = np.full((n_tr, 5), np.nan, dtype=np.float64)
    test_ctrl_f, test_abs_f = [], []

    for fold in range(1, 6):
        t0 = time.time()
        held = np.flatnonzero(folds == fold)
        h_dois = set(dois[held]) - {""}
        h_titles = set(titles[held]) - {""}
        dup = np.array([(d in h_dois) or (t in h_titles) for d, t in zip(dois, titles)], dtype=bool)
        fit = np.flatnonzero((folds != fold) & ~dup)
        query = np.r_[held, test_rows]

        X = scale_views(views, meta, fit)
        use = supported[fit]
        abs_t = np.zeros((len(fit), 48), dtype=np.float32)
        abs_t[use] = np.clip(PCA(n_components=48, whiten=True, random_state=42).fit_transform(abstract[fit[use]]), -4, 4)
        abs_m = use.astype(np.float32)

        f_seeds = [s + 1000 * fold for s in SEEDS]
        p_ctrl = fit_5enc(X[fit], labels[fit], abs_t, abs_m, X[query], abs_weight=0.0, seeds=f_seeds, device=device)
        p_abs = fit_5enc(X[fit], labels[fit], abs_t, abs_m, X[query], abs_weight=0.45, seeds=f_seeds, device=device)

        oof_ctrl[held] = p_ctrl[: len(held)]
        test_ctrl_f.append(p_ctrl[len(held) :])
        oof_abs[held] = p_abs[: len(held)]
        test_abs_f.append(p_abs[len(held) :])
        print(f"[5-enc] fold {fold}/5 done in {time.time() - t0:.1f}s | AUC(abs)={roc_auc_score(labels[held] > 0, oof_abs[held] @ GAIN):.4f}", flush=True)

    test_ctrl = np.mean(test_ctrl_f, axis=0)
    test_abs = np.mean(test_abs_f, axis=0)
    np.savez_compressed(cache, oof_ctrl=oof_ctrl, test_ctrl=test_ctrl, oof_abs=oof_abs, test_abs=test_abs)
    return oof_ctrl, test_ctrl, oof_abs, test_abs


def audit_year_blocks(train, views, meta, abstract, supported, device):
    """Independent 5-year-block holdout audit: does 5-enc + abstract teacher beat 5-enc control across unseen years?"""
    n_tr = len(train)
    tr_views = [v[:n_tr] for v in views]
    tr_meta = meta[:n_tr]
    labels = train.Label.to_numpy(dtype=np.int64) - 1
    dois = doi_keys(train).to_numpy()
    titles = normalize_title(train.title).to_numpy()
    ids = train.id.to_numpy(dtype=str)
    truth = train.Label.to_numpy()

    rows = []
    for b_idx, (y0, y1) in enumerate(YEAR_BLOCKS):
        held = np.flatnonzero(train.year.between(y0, y1).to_numpy())
        h_dois = set(dois[held]) - {""}
        h_titles = set(titles[held]) - {""}
        dup = np.array([(d in h_dois) or (t in h_titles) for d, t in zip(dois, titles)], dtype=bool)
        fit = np.flatnonzero(~train.year.between(y0, y1).to_numpy() & ~dup)

        X = scale_views(tr_views, tr_meta, fit)
        use = supported[fit]
        abs_t = np.zeros((len(fit), 48), dtype=np.float32)
        abs_t[use] = np.clip(PCA(n_components=48, whiten=True, random_state=42).fit_transform(abstract[fit[use]]), -4, 4)
        abs_m = use.astype(np.float32)

        b_seeds = [s + 2000 * b_idx for s in SEEDS[:4]]
        p_ctrl = fit_5enc(X[fit], labels[fit], abs_t, abs_m, X[held], abs_weight=0.0, seeds=b_seeds, device=device)
        p_abs = fit_5enc(X[fit], labels[fit], abs_t, abs_m, X[held], abs_weight=0.45, seeds=b_seeds, device=device)

        g_c, g_a = p_ctrl @ GAIN, p_abs @ GAIN
        s_c = compute_competition_score(truth[held], make_priority(ids[held], g_c, g_c), ids[held])["score"]
        s_a = compute_competition_score(truth[held], make_priority(ids[held], g_a, g_a), ids[held])["score"]
        rows.append(dict(block=f"{y0}-{y1}", n=len(held), ctrl=s_c, with_abs=s_a, delta=s_a - s_c))
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "year_block_audit.csv", index=False)
    print("\n=== INDEPENDENT HELD-OUT YEAR-BLOCK AUDIT (5-enc with_abs vs 5-enc ctrl) ===")
    print(df.round(5).to_string(index=False))
    print(f"Mean delta: {df.delta.mean():+.5f} | Wins: {(df.delta > 0).sum()}/5")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cpu")

    train, test, folds, oof_base, deployed_base, held = prepare_grade_prior_policies()
    load_policies(train, test, folds, oof_base, deployed_base, SL_OUT, probability_available=True)

    # Verify champion reproduction
    te_ids = test.id.to_numpy(dtype=str)
    champ_priority = make_priority(te_ids, *deployed_base[CHAMPION])
    saved_champ = pd.read_csv(CHAMPION_CSV, dtype={"id": str})
    np.testing.assert_array_equal(saved_champ.id, te_ids)
    np.testing.assert_array_equal(saved_champ.priority, champ_priority)

    papers = pd.concat((train, test), ignore_index=True)
    supported, starts, ends = load_sections(papers)
    abstract = embed_sections(papers, supported, starts, ends)
    views = load_5enc_views(papers)
    meta = pd.get_dummies(papers[["venue", "year"]], columns=["venue"], dtype=np.float32).fillna(0.0).to_numpy(dtype=np.float32)

    oof_ctrl, test_ctrl, oof_abs, test_abs = train_5enc_aligned(train, test, folds, views, meta, abstract, supported, device)
    audit_year_blocks(train, views, meta, abstract, supported, device)

    # Load Colab 3bb + fine-tuned SciBERT + author delta
    bb_oof, bb_test = load_colab_results(COLAB_DIR, train, test, folds)
    sb_oof, sb_test, _ = read_distributions(HERE / "scibert_local_output/graded_results", train, test, folds, [42])

    def build_all(pol_base, bb_p, sb_p, c5_ctrl, c5_abs):
        champ = pol_base[CHAMPION]
        abs_b = pol_base[ABSTRACT]
        d_auth = (pol_base[AUTHOR][0] - abs_b[0], pol_base[AUTHOR][1] - abs_b[1])

        g_3bb = (sum(bb_p.values()) / 3.0) @ GAIN
        g_5enc = c5_abs @ GAIN
        g_sb = sb_p @ GAIN

        ch_5 = c5_abs - c5_ctrl
        d5_gate = 0.5 * np.clip(ch_5 @ GAIN - 0.3 * ch_5[:, 0], -0.12, 0.12)
        d5_ord = 0.5 * np.clip(ch_5 @ GAIN, -0.12, 0.12)

        def mix(base, other, w):
            return (
                (1 - w) * base[0] + w * z_align(other, base[0]),
                (1 - w) * base[1] + w * z_align(other, base[1]),
            )

        out = {
            CHAMPION: champ,
            "champ_plus_5enc_delta": (champ[0] + d5_gate, champ[1] + d5_ord),
            "champ_plus_5enc_10": mix(champ, g_5enc, 0.10),
            "champ_plus_5enc_15": mix(champ, g_5enc, 0.15),
            "champ_plus_3bb_10": mix(champ, g_3bb, 0.10),
            "champ_plus_3bb_15": mix(champ, g_3bb, 0.15),
            "champ_plus_scibert_10": mix(champ, g_sb, 0.10),
            "champ_plus_half_author": (champ[0] + 0.5 * d_auth[0], champ[1] + 0.5 * d_auth[1]),
            # Clean diverse ensembles (fixed, zero-tuning weights)
            "clean_div_3bb10_sb8_auth50": (
                0.82 * champ[0] + 0.10 * z_align(g_3bb, champ[0]) + 0.08 * z_align(g_sb, champ[0]) + 0.5 * d_auth[0],
                0.82 * champ[1] + 0.10 * z_align(g_3bb, champ[1]) + 0.08 * z_align(g_sb, champ[1]) + 0.5 * d_auth[1],
            ),
            "clean_div_5enc10_sb8_auth50": (
                0.82 * champ[0] + 0.10 * z_align(g_5enc, champ[0]) + 0.08 * z_align(g_sb, champ[0]) + 0.5 * d_auth[0],
                0.82 * champ[1] + 0.10 * z_align(g_5enc, champ[1]) + 0.08 * z_align(g_sb, champ[1]) + 0.5 * d_auth[1],
            ),
            "clean_div_5enc12_sb8": (
                0.80 * champ[0] + 0.12 * z_align(g_5enc, champ[0]) + 0.08 * z_align(g_sb, champ[0]),
                0.80 * champ[1] + 0.12 * z_align(g_5enc, champ[1]) + 0.08 * z_align(g_sb, champ[1]),
            ),
            "clean_div_3bb12_sb8": (
                0.80 * champ[0] + 0.12 * z_align(g_3bb, champ[0]) + 0.08 * z_align(g_sb, champ[0]),
                0.80 * champ[1] + 0.12 * z_align(g_3bb, champ[1]) + 0.08 * z_align(g_sb, champ[1]),
            ),
            "clean_div_5enc10_auth50": (
                0.90 * champ[0] + 0.10 * z_align(g_5enc, champ[0]) + 0.5 * d_auth[0],
                0.90 * champ[1] + 0.10 * z_align(g_5enc, champ[1]) + 0.5 * d_auth[1],
            ),
            "clean_div_3bb10_auth50": (
                0.90 * champ[0] + 0.10 * z_align(g_3bb, champ[0]) + 0.5 * d_auth[0],
                0.90 * champ[1] + 0.10 * z_align(g_3bb, champ[1]) + 0.5 * d_auth[1],
            ),
        }
        return out

    pol_oof = build_all(oof_base, bb_oof, sb_oof, oof_ctrl, oof_abs)
    pol_test = build_all(deployed_base, bb_test, sb_test.mean(0), test_ctrl, test_abs)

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
    print("\n=== STRICT 7-GATE ANTI-OVERFIT LEADERBOARD VS 0.67191 ===")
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
        print("\nEXPORTED VERIFIED 7-GATE ANTI-OVERFIT SUBMISSION:", out_csv)
        print("SHA-256:", selected["sha256"])

    (OUTPUT / "decision.json").write_text(json.dumps(dict(selected=selected, eval_seeds=EVAL_SEEDS), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
