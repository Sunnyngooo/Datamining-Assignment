"""Test multi-hop propagation of reading-preference labels on a title-similarity graph."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_embeddings, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title

OUTPUT = Path(__file__).resolve().parent / "topic_graph"
NEIGHBORS = 20
TEMPERATURE = .09
DIFFUSION = .65
STEPS = 20
GRAPH_WEIGHT = .15
SEEDS = (42, 137)


def neighborhood(similarity):
    count = min(NEIGHBORS, similarity.shape[1])
    idx = np.argpartition(similarity, -count, axis=1)[:, -count:]
    best = np.take_along_axis(similarity, idx, axis=1)
    if not np.isfinite(best.max(axis=1)).all():
        raise ValueError("A paper has no acceptable neighbor")
    raw = np.exp((best - best.max(axis=1, keepdims=True)) / TEMPERATURE)
    weights = raw / raw.sum(axis=1, keepdims=True)
    return idx, weights


def smooth_on_graph(similarity, gain):
    idx, weights = neighborhood(similarity)
    n = len(gain)
    edges = csr_matrix((weights.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
    estimate = gain.copy()
    for _ in range(STEPS):
        estimate = (1 - DIFFUSION) * gain + DIFFUSION * (edges @ estimate)
    return estimate


def mask_shared_records(similarity, query, fit, titles, doi):
    for value in (titles, doi):
        key = value[query]
        duplicate = (key[:, None] == value[fit][None, :]) & (key[:, None] != "")
        similarity[duplicate] = -np.inf


def crossfit(train, test, folds):
    papers = pd.concat([train, test], ignore_index=True)
    title = normalize_title(papers.title).to_numpy(dtype=str)
    doi = (papers.doi.str.strip().str.casefold()
           .str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True).to_numpy(dtype=str))
    embedding = load_embeddings(papers.id.to_numpy())
    outcomes = (train.Label.to_numpy(dtype=float) - 1) / 4
    oof = np.full((len(train), 2), np.nan)
    by_fold = []
    final_test = np.arange(len(train), len(papers))
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        seen_doi = set(doi[held]) - {""}
        fit = np.flatnonzero((folds != fold) & ~np.isin(doi[:len(train)], list(seen_doi)))
        query = np.r_[held, final_test]
        fit_embed, query_embed = embedding[fit], embedding[query]
        fit_similarity = fit_embed @ fit_embed.T
        mask_shared_records(fit_similarity, fit, fit, title, doi)
        np.fill_diagonal(fit_similarity, -np.inf)
        query_similarity = query_embed @ fit_embed.T
        mask_shared_records(query_similarity, query, fit, title, doi)

        # Center the supervised signal by venue before smoothing, and shrink
        # each venue mean toward the mean across all fit papers.
        fit_gain = outcomes[fit]
        global_gain = fit_gain.mean()
        fit_venue = papers.venue.iloc[fit].to_numpy()
        query_venue = papers.venue.iloc[query].to_numpy()
        venue_mean = {}
        for v in np.unique(fit_venue):
            local = fit_gain[fit_venue == v]
            venue_mean[v] = (local.sum() + 30 * global_gain) / (len(local) + 30)
        fit_prior = np.array([venue_mean[v] for v in fit_venue])
        query_prior = np.array([venue_mean.get(v, global_gain) for v in query_venue])
        residual = fit_gain - fit_prior
        diffused_residual = smooth_on_graph(fit_similarity, residual)
        idx, weights = neighborhood(query_similarity)
        one_hop = query_prior + np.sum(weights * residual[idx], axis=1)
        multi_hop = query_prior + np.sum(weights * diffused_residual[idx], axis=1)
        estimates = np.clip(np.column_stack((one_hop, multi_hop)), 0, 1)
        oof[held] = estimates[:len(held)]
        by_fold.append(estimates[len(held):])
        print(f"Topic graph fold {fold}/5 | graph papers {len(fit)} | degree {NEIGHBORS}", flush=True)
    return oof, np.mean(by_fold, axis=0)


def policies(title, ordinal, upper, graph):
    rank = title + .20 * upper
    static = .80 * title + .20 * ordinal
    knn = (1 - GRAPH_WEIGHT) * title + GRAPH_WEIGHT * graph[:, 0]
    diffuse = (1 - GRAPH_WEIGHT) * title + GRAPH_WEIGHT * graph[:, 1]
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (static, static),
        "upper_tail_reference": (title, rank),
        "static_combination": (static, rank),
        "knn_alone": (graph[:, 0], graph[:, 0]),
        "graph_alone": (graph[:, 1], graph[:, 1]),
        "title85_knn15": (knn, rank),
        "title85_graph15": (diffuse, rank),
    }


def comparisons(details):
    rows = []
    for (seed, scope), block in details.groupby(["seed", "scope"], sort=False):
        pair_axis = "fold" if scope == "strict_fold" else "draw"
        scores = block.groupby([pair_axis, "method"]).score.mean().unstack()
        for name, refs in (
            ("graph_alone", ("knn_alone",)),
            ("title85_graph15", ("title85_knn15", "upper_tail_reference", "static_combination", "ordinal_reference")),
        ):
            for ref in refs:
                delta = scores[name] - scores[ref]
                rows.append({"seed": seed, "scope": scope, "method": name, "reference": ref,
                             "mean": scores[name].mean(), "ref_mean": scores[ref].mean(),
                             "delta": delta.mean(), "wins": int(delta.gt(0).sum()), "pairs": len(delta),
                             "win_fraction": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def qualifies(pairs):
    evidence = pairs.loc[pairs.method.eq("title85_graph15")]
    matched = evidence.loc[evidence.scope.eq("venue_matched")]
    ordinary = evidence.loc[evidence.scope.eq("unstratified")]
    strict = evidence.loc[evidence.scope.eq("strict_fold") & evidence.reference.eq("upper_tail_reference")]
    return bool(matched.delta.gt(0).all() and matched.win_fraction.ge(.50).all()
                and ordinary.delta.gt(0).all() and strict.wins.ge(3).all())


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    graph_oof, graph_test = crossfit(train, test, folds)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    verifier_oof, verifier_test, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernel_oof, kernel_test)
    if not all(np.isfinite(x).all() for x in (graph_oof, graph_test, verifier_oof, verifier_test)):
        raise ValueError("Missing or nonfinite graph or verifier scores")
    policy_oof = policies(raw_oof, ordinal_oof, verifier_oof[:, 1], graph_oof)
    policy_test = policies(raw_test, ordinal_test, verifier_test[:, 1], graph_test)
    ids = test.id.to_numpy(dtype=str)
    priority = {name: make_priority(ids, *scores) for name, scores in policy_test.items()}
    require_reference_matches(priority, ids)
    tested = [compare(train, test, policy_oof, held, seed=seed) for seed in SEEDS]
    summary = pd.concat([r[0].assign(seed=seed) for seed, r in zip(SEEDS, tested)], ignore_index=True)
    details = pd.concat([r[1].assign(seed=seed) for seed, r in zip(SEEDS, tested)], ignore_index=True)
    pairs = comparisons(details)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, "knn_gain": graph_oof[:, 0],
                  "graph_gain": graph_oof[:, 1]}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": ids, **priority}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)

    winner = priority["title85_graph15"]
    candidate = None
    if qualifies(pairs) and all(not np.array_equal(winner, priority[ref]) for ref in REFERENCES):
        assert np.count_nonzero(winner) == 358
        candidate = ROOT / "submissions/candidates/aligned_specter85_topicgraph15_top358_trial.csv"
        proposed = pd.DataFrame({"id": ids, "priority": winner})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposed)
        else:
            proposed.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decision = {"candidate": str(candidate) if candidate else None,
                "test_swaps_vs_upper_tail": int(np.count_nonzero((winner > 0) & (priority["upper_tail_reference"] == 0))),
                "trial_criterion": "positive paired mean vs kNN and all score references at both seeds/mixes; "
                                   "at least 50% venue-matched wins and 3/5 strict-fold wins versus upper tail",
                "reference_sha256": {key: sha256(path.read_bytes()).hexdigest() for key, path in REFERENCES.items()}}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    focus = summary.loc[summary.method.isin(["upper_tail_reference", "knn_alone", "graph_alone",
                                             "title85_knn15", "title85_graph15"]), ["seed", "scope", "method", "mean"]]
    print(focus.round(5).to_string(index=False))
    print(pairs.loc[(pairs.method.eq("title85_graph15")) & (pairs.reference.eq("upper_tail_reference"))]
          .round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
