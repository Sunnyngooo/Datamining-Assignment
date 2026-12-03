"""Learn shortlist and order corrections with a smooth relevance/coverage objective."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from residual_ranker import matching_venue_counts, metadata_features
from shortlist_verifier import compare, fit_verifier, make_priority, model_features
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title

OUTPUT = Path(__file__).resolve().parent / "direct_metric_ranker"
FRACTION = 358 / 596
RESIDUAL_CAP = .08
TEMPERATURE = .04
STEPS = 120
COHORT_SIZE = 96
SEEDS = (42, 137)
MODES = ("metric_learned_both", "metric_learned_order_only")


class MetricRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, 2, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, features, base):
        correction = RESIDUAL_CAP * self.projection(features).tanh()
        scores = base[:, None] + correction
        return scores, correction


def pairwise_ahead(score):
    return torch.sigmoid((score[None, :] - score[:, None]) / TEMPERATURE)


def soft_metric(scores, gain):
    gate, order = scores.unbind(dim=1)
    count = round(FRACTION * len(gain))
    global_rank = .5 + pairwise_ahead(gate).sum(dim=1)
    chosen = torch.sigmoid((count + .5 - global_rank) / 2.5)
    # Each comparison contributes only the probability that the other paper is included.
    rank_selected = 1 + pairwise_ahead(order) @ chosen - .5 * chosen
    # Simulate reduced competition for each position when only half is graded.
    half_rank = 1 + .5 * (rank_selected - 1)
    discount = chosen / torch.log2(1 + half_rank)
    relevance = (discount * gain).sum() / discount.sum().clamp_min(1e-8)
    worthwhile = gain.gt(0).float()
    coverage = (chosen * worthwhile).sum() / worthwhile.sum().clamp_min(1)
    utility = 2 * relevance * coverage / (relevance + coverage).clamp_min(1e-8)
    return utility, chosen.mean()


def fit_metric_model(frame, base, labels, venues, counts, seed):
    scale = StandardScaler().fit(frame)
    x = torch.tensor(np.clip(scale.transform(frame), -4, 4), dtype=torch.float32)
    anchor = torch.as_tensor(base, dtype=torch.float32)
    gain = torch.as_tensor((labels - 1) / 4, dtype=torch.float32)
    model = MetricRanker(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.015, weight_decay=.01)
    pools = {venue: np.flatnonzero(venues == venue) for venue in counts.index}
    selected_per_venue = {venue: min(int(n), len(pools[venue])) for venue, n in counts.items()}
    rng = np.random.default_rng(seed)
    for _ in range(STEPS):
        sample = np.concatenate([rng.choice(pools[v], count, replace=False)
                                 for v, count in selected_per_venue.items() if count])
        if len(sample) < 2:
            raise ValueError("Too few fit papers from the test venues")
        optimizer.zero_grad(set_to_none=True)
        scores, residual = model(x[sample], anchor[sample])
        utility, fraction = soft_metric(scores, gain[sample])
        adjustment = .03 * (residual / RESIDUAL_CAP).square().mean()
        budget = .5 * (fraction - FRACTION).square()
        loss = -utility + adjustment + budget
        loss.backward()
        optimizer.step()
    return model, scale


def apply_metric_model(fitted, features, anchor):
    model, scaler = fitted
    inputs = torch.tensor(np.clip(scaler.transform(features), -4, 4), dtype=torch.float32)
    base = torch.as_tensor(anchor, dtype=torch.float32)
    with torch.inference_mode():
        _, corrections = model(inputs, base)
    # Keep the original float64 anchor, especially for equal archived scores.
    return anchor[:, None] + corrections.numpy()


def crossfit(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test):
    papers = pd.concat([train, test], ignore_index=True)
    n = len(train)
    metadata = metadata_features(papers)
    x = model_features(metadata.iloc[:n], title_oof, ordinal_oof, kernel_oof)
    labels = train.Label.to_numpy(dtype=int)
    venues = train.venue.to_numpy()
    anchor = .8 * title_oof[:, 0] + .2 * ordinal_oof
    groups = normalize_title(train.title)
    groups = groups.where(groups.ne(""), train.id).to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    counts = matching_venue_counts(test, COHORT_SIZE)
    oof = np.full((n, 2), np.nan)
    test_folds = []
    held = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for inner, (fit, valid) in enumerate(splitter.split(x.iloc[rows], labels[rows], groups[rows]), start=1):
            fit_rows, valid_rows = rows[fit], rows[valid]
            held_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[~doi.iloc[fit_rows].isin(held_doi).to_numpy()]
            # Base features share the same held-out outer fold; the inner fit
            # keeps a separate group of rows out of the metric-trained model.
            models = fit_metric_model(x.iloc[fit_rows], anchor[fit_rows], labels[fit_rows], venues[fit_rows],
                                      counts, seed=42 + fold * 100 + inner)
            oof[valid_rows] = apply_metric_model(models, x.iloc[valid_rows], anchor[valid_rows])
            held.append((fold, valid_rows))

        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["test_ids"], test.id)
            np.testing.assert_array_equal(stored["valid_ids"], train.id.iloc[rows])
            np.testing.assert_allclose(stored["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            ordinal = stored["test"]
        title = title_test[fold - 1]
        query = model_features(metadata.iloc[n:], title, ordinal, kernel_test[fold - 1])
        models = fit_metric_model(x.iloc[rows], anchor[rows], labels[rows], venues[rows], counts, seed=42 + fold * 100)
        test_folds.append(apply_metric_model(models, query, .8 * title[:, 0] + .2 * ordinal))
        print(f"Direct-metric fold {fold}/5 finished", flush=True)
    return oof, np.mean(test_folds, axis=0), held


def policies(title, ordinal, upper, learned):
    static = .8 * title + .2 * ordinal
    rank = title + .2 * upper
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (static, static),
        "upper_tail_reference": (title, rank),
        "static_combination": (static, rank),
        "metric_learned_both": (learned[:, 0], learned[:, 1]),
        "metric_learned_order_only": (title, learned[:, 1]),
    }


def comparisons(details):
    rows = []
    for (seed, scope), frame in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        results = frame.groupby([key, "method"]).score.mean().unstack()
        for method in MODES:
            for reference in ("upper_tail_reference", "ordinal_reference", "static_combination"):
                delta = results[method] - results[reference]
                rows.append({"seed": seed, "scope": scope, "method": method, "reference": reference,
                             "score": results[method].mean(), "ref_score": results[reference].mean(),
                             "delta": delta.mean(), "wins": int(delta.gt(0).sum()),
                             "pairs": len(delta), "win_fraction": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def choose_trial(pairs):
    qualified = []
    for method in MODES:
        rows = pairs.loc[pairs.method.eq(method)]
        venue = rows.loc[rows.scope.eq("venue_matched")]
        random = rows.loc[rows.scope.eq("unstratified")]
        folds = rows.loc[rows.scope.eq("strict_fold") & rows.reference.eq("upper_tail_reference")]
        if (venue.delta.gt(0).all() and venue.win_fraction.ge(.50).all()
                and random.delta.gt(0).all() and folds.wins.ge(3).all()):
            qualified.append(method)
    matched = pairs.loc[pairs.scope.eq("venue_matched") & pairs.reference.eq("upper_tail_reference")]
    return max(qualified, key=matched.groupby("method").delta.mean().get, default=None), qualified


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    oof, test_scores, held = crossfit(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    baseline_oof, baseline_test, comparable_held = fit_verifier(train, test, folds, title_oof, title_test,
                                                              ordinal_oof, kernel_oof, kernel_test)
    if not np.isfinite(oof).all() or not np.isfinite(test_scores).all():
        raise ValueError("Missing or nonfinite out-of-fold scores")
    for (fold, rows), (ref_fold, ref_rows) in zip(held, comparable_held, strict=True):
        if fold != ref_fold:
            raise ValueError("Validation folds differ from the reference")
        np.testing.assert_array_equal(rows, ref_rows)
    oof_policies = policies(raw_oof, ordinal_oof, baseline_oof[:, 1], oof)
    test_policies = policies(raw_test, ordinal_test, baseline_test[:, 1], test_scores)
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *policy) for name, policy in test_policies.items()}
    require_reference_matches(priorities, ids)
    evaluations = [compare(train, test, oof_policies, held, seed=seed) for seed in SEEDS]
    summary = pd.concat([r[0].assign(seed=seed) for seed, r in zip(SEEDS, evaluations)], ignore_index=True)
    details = pd.concat([r[1].assign(seed=seed) for seed, r in zip(SEEDS, evaluations)], ignore_index=True)
    pairs = comparisons(details)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, "gate": oof[:, 0], "order": oof[:, 1]}).to_csv(
        OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)
    method, qualified = choose_trial(pairs)
    candidate = None
    if method and all(not np.array_equal(priorities[method], priorities[ref]) for ref in REFERENCES):
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{method}_top358_trial.csv"
        priority = priorities[method]
        assert np.count_nonzero(priority) == 358
        result = pd.DataFrame({"id": ids, "priority": priority})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
        else:
            result.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)

    decision = {"candidate": str(candidate) if candidate else None, "qualified": qualified,
                "reference_sha256": {key: sha256(p.read_bytes()).hexdigest() for key, p in REFERENCES.items()},
                "training_cohort_size": COHORT_SIZE, "optimizer_steps_per_fit": STEPS,
                "score_adjustment_cap": RESIDUAL_CAP, "draw_seeds": list(SEEDS)}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(summary.loc[summary.method.isin([*MODES, "upper_tail_reference", "static_combination"]),
                      ["seed", "scope", "method", "mean"]].round(5).to_string(index=False))
    print(pairs.loc[pairs.reference.eq("upper_tail_reference"),
                    ["seed", "scope", "method", "delta", "wins", "pairs"]].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
