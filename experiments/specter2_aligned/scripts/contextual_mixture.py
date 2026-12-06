"""Learn per-paper ensemble weights while preserving the submitted ranking step."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from residual_ranker import load_abstract_features
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "contextual_mixture"
SEEDS = (42, 137)
VENUES = ("cav", "kr", "lics", "lpnmr", "iclp")
MODELS = ("learned_global", "learned_contextual")


def gate_context(papers, title, ordinal, abstract, reliable):
    title_gain, worthwhile = title.T
    year_scaled = np.nan_to_num((papers.year.to_numpy(dtype=float) - 2021) / 5)
    ordinal_disagreement = np.minimum(np.abs(title_gain - ordinal) / .2, 2)
    abstract_disagreement = np.minimum(np.abs(title_gain - abstract) / .2, 2) * reliable
    venue_signals = [papers.venue.eq(venue).to_numpy(dtype=float) for venue in VENUES]
    # Shrink context-dependent effects more than the intercept.
    context = np.column_stack([
        worthwhile - .60, ordinal_disagreement - .5, abstract_disagreement,
        np.clip(year_scaled, -2, 2), reliable.astype(float), *venue_signals,
    ])
    return np.column_stack([np.ones(len(papers)), .5 * context])


def fit_gate(context, title, ordinal, abstract, reliable, labels):
    ordinal_delta = ordinal - title
    abstract_delta = (abstract - title) * reliable
    design = np.column_stack([context * ordinal_delta[:, None], context * abstract_delta[:, None]])
    anchor = title + .20 * ordinal_delta
    target = (labels - 1) / 4 - anchor
    return Ridge(alpha=2., fit_intercept=False).fit(design, target)


def gate_scores(model, context, title, ordinal, abstract, reliable):
    ordinal_coef, abstract_coef = np.split(model.coef_, 2)
    ordinal_weight = np.clip(.20 + context @ ordinal_coef, 0, .35)
    abstract_weight = np.clip(context @ abstract_coef, 0, .15) * reliable
    score = (1 - ordinal_weight - abstract_weight) * title + ordinal_weight * ordinal + abstract_weight * abstract
    return np.column_stack([score, ordinal_weight, abstract_weight])


def fit_cross_fitted(train, test, folds, title_oof, title_test, ordinal_oof):
    abs_oof, abs_test, reliable, groups = load_abstract_features(train, test, folds)
    n = len(train)
    reliable_oof, reliable_test = reliable[:n], reliable[n:]
    grouped_doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    labels = train.Label.to_numpy(dtype=int)
    title = title_oof[:, 0]
    full_context = gate_context(train, title_oof, ordinal_oof, abs_oof, reliable_oof)
    oof = {name: np.full((n, 3), np.nan) for name in MODELS}
    test_folds = {name: [] for name in MODELS}
    validation_blocks = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for fit, held in splitter.split(full_context[rows], labels[rows], groups[rows]):
            sample, valid = rows[fit], rows[held]
            held_doi = set(grouped_doi.iloc[valid]) - {""}
            sample = sample[~grouped_doi.iloc[sample].isin(held_doi).to_numpy()]
            validation_blocks.append((fold, valid))
            # Every feature in a block comes from a base model trained without that
            # block's entire base fold, so the nested fit can use the block safely.
            for name, context in zip(MODELS, (full_context[:, :1], full_context)):
                model = fit_gate(context[sample], title[sample], ordinal_oof[sample], abs_oof[sample],
                                 reliable_oof[sample], labels[sample])
                oof[name][valid] = gate_scores(model, context[valid], title[valid], ordinal_oof[valid],
                                               abs_oof[valid], reliable_oof[valid])
        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["test_ids"], test.id)
            np.testing.assert_array_equal(data["valid_ids"], train.id.iloc[rows])
            np.testing.assert_allclose(data["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            fold_ordinal = data["test"]
        fold_title = title_test[fold - 1]
        fold_abstract = abs_test[fold - 1]
        test_context = gate_context(test, fold_title, fold_ordinal, fold_abstract, reliable_test)
        for name, context, query in zip(MODELS, (full_context[:, :1], full_context),
                                       (test_context[:, :1], test_context)):
            model = fit_gate(context[rows], title[rows], ordinal_oof[rows], abs_oof[rows],
                             reliable_oof[rows], labels[rows])
            estimates = gate_scores(model, query, fold_title[:, 0], fold_ordinal, fold_abstract, reliable_test)
            test_folds[name].append(estimates)
    return oof, {name: np.mean(value, axis=0) for name, value in test_folds.items()}, validation_blocks


def policies(title, ordinal, mixture, upper_tail):
    static = .8 * title + .2 * ordinal
    rank = title + .20 * upper_tail
    return {
        "title_baseline": (title, title),
        "ordinal_reference": (static, static),
        "upper_tail_reference": (title, rank),
        "static_combination": (static, rank),
        **{name: (value[:, 0], rank) for name, value in mixture.items()},
    }


def comparisons(details):
    rows = []
    for (seed, scope), frame in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        means = frame.groupby([key, "method"]).score.mean().unstack()
        for name in MODELS:
            for ref in ("upper_tail_reference", "static_combination", "ordinal_reference"):
                delta = means[name] - means[ref]
                rows.append({"seed": seed, "scope": scope, "method": name, "reference": ref,
                             "score": means[name].mean(), "delta": delta.mean(), "wins": int(delta.gt(0).sum()),
                             "pairs": len(delta), "win_fraction": delta.gt(0).mean(),
                             "p05_delta": delta.quantile(.05), "p95_delta": delta.quantile(.95)})
    return pd.DataFrame(rows)


def choose_trial(pairs):
    eligible = []
    for name in MODELS:
        scope = pairs.loc[pairs.method.eq(name)]
        matched = scope.loc[scope.scope.eq("venue_matched")]
        ordinary = scope.loc[scope.scope.eq("unstratified")]
        strict = scope.loc[scope.scope.eq("strict_fold") & scope.reference.eq("upper_tail_reference")]
        if (matched.delta.gt(0).all() and matched.win_fraction.ge(.50).all()
                and ordinary.delta.gt(0).all() and strict.wins.ge(3).all()):
            eligible.append(name)
    means = pairs.loc[pairs.scope.eq("venue_matched") & pairs.reference.eq("upper_tail_reference")]
    return max(eligible, key=means.groupby("method").delta.mean().get, default=None), eligible


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    oof_title, test_title = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, oof_title, test_title)
    mixture_oof, mixture_test, held = fit_cross_fitted(train, test, folds, title_oof, title_test, ordinal_oof)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    oof_verifier, test_verifier, held_reference = fit_verifier(train, test, folds, title_oof, title_test,
                                                             ordinal_oof, kernel_oof, kernel_test)
    if len(held) != len(held_reference):
        raise ValueError("Mixture and reference validation blocks differ")
    for (fold, group), (ref_fold, ref_group) in zip(held, held_reference):
        if fold != ref_fold:
            raise ValueError("Mixture and reference folds differ")
        np.testing.assert_array_equal(group, ref_group)
    oof = policies(oof_title, ordinal_oof, mixture_oof, oof_verifier[:, 1])
    test_score = policies(test_title, ordinal_test, mixture_test, test_verifier[:, 1])
    for data in (*mixture_oof.values(), *mixture_test.values()):
        assert np.isfinite(data).all() and (data[:, 1:] >= 0).all() and (data[:, 1:].sum(axis=1) <= .50).all()

    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *policy) for name, policy in test_score.items()}
    require_reference_matches(priorities, ids)
    tested = [compare(train, test, oof, held, seed=seed) for seed in SEEDS]
    details = pd.concat([results[1].assign(seed=seed) for seed, results in zip(SEEDS, tested)], ignore_index=True)
    summary = pd.concat([results[0].assign(seed=seed) for seed, results in zip(SEEDS, tested)], ignore_index=True)
    pairs = comparisons(details)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    weights = []
    for split, frame, outputs in (("oof", train, mixture_oof), ("test", test, mixture_test)):
        for name, data in outputs.items():
            weights.append(frame[["id", "venue"]].assign(split=split, method=name, score=data[:, 0],
                           ordinal_weight=data[:, 1], abstract_weight=data[:, 2]))
    weight_table = pd.concat(weights, ignore_index=True)
    weight_table.to_csv(OUTPUT / "mixture_weights.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)

    winner, eligible = choose_trial(pairs)
    candidate = None
    if winner and all(not np.array_equal(priorities[winner], priorities[ref]) for ref in REFERENCES):
        priority = priorities[winner]
        assert np.count_nonzero(priority) == 358
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{winner}_top358_trial.csv"
        frame = pd.DataFrame({"id": ids, "priority": priority})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), frame)
        else:
            frame.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decision = {"candidate": str(candidate) if candidate else None, "eligible": eligible,
                "ref_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in REFERENCES.items()},
                "trial_criterion": "positive mixed-venue and random mean vs all references at both seeds; "
                                   "at least 50% mixed-venue wins and 3/5 strict-fold wins versus upper tail"}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    compact = summary.loc[summary.method.isin([*MODELS, "upper_tail_reference", "static_combination"]),
                          ["seed", "scope", "method", "mean"]]
    print(compact.round(5).to_string(index=False))
    head_to_head = pairs.loc[pairs.reference.eq("upper_tail_reference"),
                             ["seed", "scope", "method", "delta", "wins", "pairs"]]
    print(head_to_head.round(5).to_string(index=False))
    print(weight_table.groupby(["split", "method"])[["ordinal_weight", "abstract_weight"]].mean())
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
