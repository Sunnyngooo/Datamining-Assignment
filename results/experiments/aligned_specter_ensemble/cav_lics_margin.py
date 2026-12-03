"""Train a guarded CAV/LICS shortlist selector without changing the ranker."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from residual_ranker import matching_venue_counts, metadata_features
from shortlist_verifier import fit_verifier, make_priority, model_features
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score

OUTPUT = Path(__file__).resolve().parent / "cav_lics_margin"
VENUES = ("cav", "lics")
TEST_SIZE = 596
FRACTION = 358 / TEST_SIZE
MARGIN_FRACTION = .10
SWAP_LIMIT = 4
MIN_PROBABILITY_GAIN = .10
MAX_GAIN_DROP = .05
SEEDS = (42, 137)
METHODS = ("focused_rank_mix", "focused_guarded", "general_guarded")


def fit_margin_classifier(features, labels, title_gain):
    cutoff = np.quantile(title_gain, 1 - FRACTION)
    # Keep all target-venue fit papers. Upweight borderline examples smoothly.
    distance = (title_gain - cutoff) / .10
    weights = 1 + 3 * np.exp(-.5 * np.square(distance))
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=.15, max_iter=1000))
    return classifier.fit(features, labels > 1, logisticregression__sample_weight=weights)


def predict_margin_classifier(model, frame):
    return model.predict_proba(frame)[:, 1]


def crossfit(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test):
    metadata = metadata_features(pd.concat([train, test], ignore_index=True))
    n = len(train)
    features = model_features(metadata.iloc[:n], title_oof, ordinal_oof, kernel_oof)
    labels = train.Label.to_numpy(dtype=int)
    targets = train.venue.isin(VENUES).to_numpy()
    groups = normalize_title(train.title)
    groups = groups.where(groups.ne(""), train.id).to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    oof = np.full(n, np.nan)
    test_folds = []
    holdouts = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for fit, valid in splitter.split(features.iloc[rows], labels[rows], groups[rows]):
            fit_rows, valid_rows = rows[fit], rows[valid]
            valid_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[targets[fit_rows] & ~doi.iloc[fit_rows].isin(valid_doi).to_numpy()]
            # Every input score in this block comes from a model that excluded
            # the whole base fold. Only labels inside its fit partition train this head.
            model = fit_margin_classifier(features.iloc[fit_rows], labels[fit_rows], title_oof[fit_rows, 0])
            oof[valid_rows] = predict_margin_classifier(model, features.iloc[valid_rows])
            holdouts.append((fold, valid_rows))

        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["test_ids"], test.id)
            np.testing.assert_array_equal(data["valid_ids"], train.id.iloc[rows])
            np.testing.assert_allclose(data["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            ordinal = data["test"]
        query = model_features(metadata.iloc[n:], title_test[fold-1], ordinal, kernel_test[fold-1])
        selected = rows[targets[rows]]
        model = fit_margin_classifier(features.iloc[selected], labels[selected], title_oof[selected, 0])
        test_folds.append(predict_margin_classifier(model, query))
        print(f"Focused CAV/LICS fold {fold}/5 trained", flush=True)
    return oof, np.mean(test_folds, axis=0), holdouts


def rank_fraction(values):
    return pd.Series(values).rank(pct=True, method="average").to_numpy()


def reorder_selected(ids, selected, rank_score):
    keep = np.flatnonzero(selected)
    ranked = keep[np.lexsort((ids[keep], -rank_score[keep]))]
    result = np.zeros(len(ids), dtype=int)
    result[ranked] = np.arange(len(keep), 0, -1)
    return result


def proposed_swaps(ids, title, score, inside, outside, cap, *, guarded):
    if guarded:
        # Baseline gain bounds the potential relevance loss for each replacement.
        pairs = [(score[new] - score[old], old, new) for old in inside for new in outside
                 if score[new] - score[old] >= MIN_PROBABILITY_GAIN and title[old] - title[new] <= MAX_GAIN_DROP]
        pairs.sort(key=lambda pair: (-pair[0], ids[pair[1]], ids[pair[2]]))
        used_old, used_new = set(), set()
        swaps = []
        for _, old, new in pairs:
            if old in used_old or new in used_new:
                continue
            used_old.add(old)
            used_new.add(new)
            swaps.append((old, new))
            if len(swaps) == cap:
                break
        return swaps

    pocket = np.r_[inside, outside]
    mix = .5 * rank_fraction(title[pocket]) + .5 * rank_fraction(score[pocket])
    old_order = inside[np.lexsort((ids[inside], mix[:len(inside)]))]
    new_order = outside[np.lexsort((ids[outside], -mix[len(inside):]))]
    score_by_row = dict(zip(pocket, mix))
    return [(old, new) for old, new in list(zip(old_order, new_order))[:cap]
            if score_by_row[new] > score_by_row[old]]


def policies(ids, venues, raw, rank, focused, general, ordinal):
    upper = make_priority(ids, raw, rank)
    static = .80 * raw + .20 * ordinal
    results = {"upper_tail_reference": upper,
               "ordinal_reference": make_priority(ids, static, static),
               "title_baseline": make_priority(ids, raw, raw)}
    n = len(ids)
    count = round(FRACTION * n)
    margin = max(1, round(MARGIN_FRACTION * n))
    raw_order = np.lexsort((ids, -raw))
    before = raw_order[max(0, count-margin):count]
    after = raw_order[count:min(n, count+margin)]
    cap = max(1, round(SWAP_LIMIT * n / TEST_SIZE))
    for name, score, guarded in (("focused_rank_mix", focused, False), ("focused_guarded", focused, True),
                                 ("general_guarded", general, True)):
        selection = upper > 0
        for venue in VENUES:
            inside, outside = before[venues[before] == venue], after[venues[after] == venue]
            if len(inside) and len(outside):
                for drop, add in proposed_swaps(ids, raw, score, inside, outside, cap, guarded=guarded):
                    selection[drop] = False
                    selection[add] = True
        results[name] = reorder_selected(ids, selection, rank)
    return results


def assess(train, test, signals, held, seed, *, additional=None, policy_factory=policies):
    ids, venues, labels = train.id.to_numpy(dtype=str), train.venue.to_numpy(), train.Label.to_numpy()
    counts = matching_venue_counts(test, len(test))
    pools = {venue: np.flatnonzero(venues == venue) for venue in counts.index}
    all_eligible = np.flatnonzero(train.venue.isin(counts.index).to_numpy())
    rng = np.random.default_rng(seed)
    logs = []

    def grade(scope, draw, fold, rows):
        pred = policy_factory(ids[rows], venues[rows], *(column[rows] for column in signals))
        if additional is not None:
            pred.update(additional(ids[rows], *(column[rows] for column in signals)))
        halves = np.array_split(rng.permutation(len(rows)), 2)
        selected_before = pred["upper_tail_reference"] > 0
        y = labels[rows]
        target = np.isin(venues[rows], VENUES)
        for name, priority in pred.items():
            selected = priority > 0
            halves_scores = [compute_competition_score(y[h], priority[h], ids[rows][h]) for h in halves]
            measured = {k: np.mean([m[k] for m in halves_scores]) for k in ("score", "relevance", "coverage")}
            changed = selected.astype(int) - selected_before.astype(int)
            logs.append({"scope": scope, "seed": seed, "draw": draw, "fold": fold, "method": name, **measured,
                         "swaps": int((changed > 0).sum()), "net_worthwhile": int(changed @ (y > 1)),
                         "net_target_worthwhile": int(changed @ (target & (y > 1))),
                         "net_high": int(changed @ (y >= 4))})

    for draw in range(500):
        matched = np.concatenate([rng.choice(pools[v], int(k), replace=False) for v, k in counts.items()])
        ordinary = rng.choice(all_eligible, len(test), replace=False)
        grade("venue_matched", draw, 0, matched)
        grade("unstratified", draw, 0, ordinary)
    for draw, (fold, rows) in enumerate(held):
        grade("strict_fold", draw, fold, rows[np.isin(rows, all_eligible)])
    return pd.DataFrame(logs)


def summarize(frame):
    report = []
    for (seed, scope), block in frame.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        means = block.groupby([key, "method"]).score.mean().unstack()
        metrics = block.groupby("method")[["relevance", "coverage", "swaps", "net_target_worthwhile", "net_high"]].mean()
        for name in means.columns:
            delta = means[name] - means.upper_tail_reference
            changed = int(delta.ne(0).sum())
            wins = int(delta.gt(0).sum())
            report.append({"seed": seed, "scope": scope, "method": name, "score": means[name].mean(),
                           "delta": delta.mean(), "wins": wins, "pairs": len(delta),
                           "changed_pairs": changed, "wins_when_changed": wins / changed if changed else 0,
                           "nonlosses": int(delta.ge(0).sum()), **metrics.loc[name].to_dict()})
    return pd.DataFrame(report)


def choose_trial(summary):
    eligible = []
    for name in METHODS[:2]:
        measures = summary.loc[summary.method.eq(name)]
        matched = measures.loc[measures.scope.eq("venue_matched")]
        ordinary = measures.loc[measures.scope.eq("unstratified")]
        strict = measures.loc[measures.scope.eq("strict_fold")]
        if (matched.delta.gt(0).all() and ordinary.delta.ge(0).all()
                and matched.net_target_worthwhile.gt(0).all() and matched.wins_when_changed.ge(.55).all()
                and strict.nonlosses.ge(3).all() and strict.wins.ge(1).all()):
            eligible.append(name)
    matched = summary.loc[summary.scope.eq("venue_matched")].groupby("method").delta.mean()
    return max(eligible, key=matched.get, default=None), eligible


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    focused_oof, focused_test, held = crossfit(train, test, folds, title_oof, title_test,
                                              ordinal_oof, kernel_oof, kernel_test)
    verifier_oof, verifier_test, ref_held = fit_verifier(train, test, folds, title_oof, title_test,
                                                        ordinal_oof, kernel_oof, kernel_test)
    for (fold, rows), (ref_fold, ref_rows) in zip(held, ref_held, strict=True):
        if fold != ref_fold:
            raise ValueError("Validation fold drift")
        np.testing.assert_array_equal(rows, ref_rows)
    oof_signals = (raw_oof, raw_oof + .20 * verifier_oof[:, 1], focused_oof, verifier_oof[:, 0], ordinal_oof)
    test_signals = (raw_test, raw_test + .20 * verifier_test[:, 1], focused_test, verifier_test[:, 0], ordinal_test)
    if not all(np.isfinite(values).all() for values in (*oof_signals, *test_signals)):
        raise ValueError("Missing scores")
    ids = test.id.to_numpy(dtype=str)
    priorities = policies(ids, test.venue.to_numpy(), *test_signals)
    require_reference_matches(priorities, ids)
    previous = priorities["upper_tail_reference"] > 0
    for name in METHODS:
        chosen = priorities[name] > 0
        assert chosen.sum() == 358
        np.testing.assert_array_equal(chosen[~test.venue.isin(VENUES)], previous[~test.venue.isin(VENUES)])
        for venue in VENUES:
            v = test.venue.eq(venue).to_numpy()
            assert (chosen & v).sum() == (previous & v).sum()

    detail = pd.concat([assess(train, test, oof_signals, held, seed) for seed in SEEDS], ignore_index=True)
    summary = summarize(detail)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    detail.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, "focused_p_worthwhile": focused_oof,
                  "general_p_worthwhile": verifier_oof[:, 0]}).to_csv(OUTPUT / "oof_verifiers.csv", index=False)
    chosen, eligible = choose_trial(summary)
    candidate = None
    if chosen and all(not np.array_equal(priorities[chosen], priorities[ref]) for ref in REFERENCES):
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_cav_lics_{chosen}_top358_trial.csv"
        proposed = pd.DataFrame({"id": ids, "priority": priorities[chosen]})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposed)
        else:
            proposed.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decisions = {"candidate": str(candidate) if candidate else None, "eligible": eligible,
                 "swaps_on_test": {name: int(np.count_nonzero((priorities[name] > 0) & ~previous)) for name in METHODS},
                 "cutoff_window_fraction_each_side": MARGIN_FRACTION, "max_swaps_per_venue_at_596_rows": SWAP_LIMIT,
                 "guard_min_p_gain": MIN_PROBABILITY_GAIN, "guard_max_gain_drop": MAX_GAIN_DROP,
                 "source_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in REFERENCES.items()}}
    (OUTPUT / "decision.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    cols = ["seed", "scope", "method", "score", "delta", "wins", "changed_pairs", "coverage", "relevance",
            "swaps", "net_target_worthwhile", "net_high"]
    print(summary.loc[summary.method.isin(("upper_tail_reference", *METHODS)), cols].round(5).to_string(index=False))
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
