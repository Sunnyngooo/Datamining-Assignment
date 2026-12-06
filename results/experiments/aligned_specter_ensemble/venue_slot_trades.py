"""Learn venue-aware expected gains and test constrained trades of shortlist slots."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from cav_lics_margin import assess, reorder_selected, summarize
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from shortlist_verifier import fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title

OUTPUT = Path(__file__).resolve().parent / "venue_slot_trades"
N_TEST = 596
FRACTION = 358 / N_TEST
MAX_TRADES = 4
WINDOW_FRACTION = .10
MAX_EXPECTED_RELEVANCE_DROP = .002
SEEDS = (42, 137)


def features(metadata, title, ordinal, kernel):
    return metadata.assign(title_gain=title[:, 0], title_probability=title[:, 1],
                           ordinal_gain=ordinal, kernel_gain=kernel[:, 0], kernel_probability=kernel[:, 1])


def fit_calibration(frame, labels):
    probability = make_pipeline(StandardScaler(), LogisticRegression(C=.15, max_iter=1000))
    gain = make_pipeline(StandardScaler(), Ridge(alpha=25.))
    return probability.fit(frame, labels > 1), gain.fit(frame, (labels - 1) / 4)


def estimate(fitted, data):
    probability, gain = fitted
    p = probability.predict_proba(data)[:, 1]
    g = np.clip(gain.predict(data), .25 * p, p)
    return np.column_stack([g, p])


def crossfit(train, test, folds, specter_oof, specter_test, ordinal_oof, kernel_oof, kernel_test):
    papers = pd.concat([train, test], ignore_index=True)
    combined_meta = pd.get_dummies(papers.venue, prefix="venue", dtype=float).assign(
        year=np.nan_to_num((papers.year.to_numpy(dtype=float) - 2021) / 5),
    )
    n = len(train)
    x = features(combined_meta.iloc[:n], specter_oof, ordinal_oof, kernel_oof)
    y = train.Label.to_numpy(dtype=int)
    group = normalize_title(train.title)
    group = group.where(group.ne(""), train.id).to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    oof = np.full((n, 2), np.nan)
    forecasts = []
    held = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for fit, valid in splitter.split(x.iloc[rows], y[rows], group[rows]):
            fit_rows, valid_rows = rows[fit], rows[valid]
            held_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[~doi.iloc[fit_rows].isin(held_doi).to_numpy()]
            model = fit_calibration(x.iloc[fit_rows], y[fit_rows])
            oof[valid_rows] = estimate(model, x.iloc[valid_rows])
            held.append((fold, valid_rows))

        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["valid_ids"], train.id.iloc[rows])
            np.testing.assert_array_equal(archive["test_ids"], test.id)
            np.testing.assert_allclose(archive["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            ordinal_test = archive["test"]
        model = fit_calibration(x.iloc[rows], y[rows])
        query = features(combined_meta.iloc[n:], specter_test[fold-1], ordinal_test, kernel_test[fold-1])
        forecasts.append(estimate(model, query))
        print(f"Venue calibration fold {fold}/5 complete", flush=True)
    return oof, np.mean(forecasts, axis=0), held


def expected_metrics(selected, rank_order, gain, worthwhile, discount, worthwhile_total):
    chosen = rank_order[selected[rank_order]]
    q = float(gain[chosen] @ discount)
    r = float(worthwhile[chosen].sum() / worthwhile_total)
    return q, r, 2 * q * r / max(q + r, 1e-8)


def optimize_slots(raw_order, rank_order, venues, gain, worthwhile, *, coverage_control):
    n = len(raw_order)
    count = round(FRACTION * n)
    margin = max(1, round(WINDOW_FRACTION * n))
    limit = max(1, round(MAX_TRADES * n / N_TEST))
    band = raw_order[max(0, count-margin):min(n, count+margin)]
    by_venue = {venue: band[venues[band] == venue] for venue in np.unique(venues[band])}
    selected = np.zeros(n, dtype=bool)
    selected[raw_order[:count]] = True
    # Approximate the rank of a paper when only a random half is scored.
    discount = 1 / np.log2(2 + .5 * np.arange(count))
    discount /= discount.sum()
    total = max(worthwhile.sum(), 1e-8)
    q0, current_r, current_score = expected_metrics(selected, rank_order, gain, worthwhile, discount, total)
    for _ in range(limit):
        # Preserve within-venue ordering for the allocation stage. Only trade
        # a venue's lowest selected raw score for another venue's next paper.
        drops, adds = {}, {}
        for venue, rows in by_venue.items():
            take = selected[rows]
            if take.any():
                drops[venue] = rows[take][-1]
            if (~take).any():
                adds[venue] = rows[~take][0]
        best, improvement = None, 0.0
        for venue_out, old in drops.items():
            for venue_in, new in adds.items():
                delta_p = worthwhile[new] - worthwhile[old]
                if venue_out == venue_in or delta_p <= 0:
                    continue
                selected[old] = False
                selected[new] = True
                q, r, score = expected_metrics(selected, rank_order, gain, worthwhile, discount, total)
                selected[old] = True
                selected[new] = False
                if not coverage_control and q < q0 - MAX_EXPECTED_RELEVANCE_DROP:
                    continue
                delta = r - current_r if coverage_control else score - current_score
                if delta > improvement + 1e-10:
                    best, improvement = (old, new, r, score), delta
        if best is None:
            break
        old, new, current_r, current_score = best
        selected[old] = False
        selected[new] = True
    return selected


def policies(ids, venues, raw, rank, ordinal, gain, worthwhile):
    static = .8 * raw + .2 * ordinal
    out = {
        "title_baseline": make_priority(ids, raw, raw),
        "upper_tail_reference": make_priority(ids, raw, rank),
        "ordinal_reference": make_priority(ids, static, static),
        "static_combination": make_priority(ids, static, rank),
    }
    raw_order = np.lexsort((ids, -raw))
    rank_order = np.lexsort((ids, -rank))
    for name, control in (("expected_metric_trades", False), ("coverage_only_trades", True)):
        selected = optimize_slots(raw_order, rank_order, venues, gain, worthwhile, coverage_control=control)
        out[name] = reorder_selected(ids, selected, rank)
    return out


def trial_supported(summary):
    method = "expected_metric_trades"
    current = summary.loc[summary.method.eq("upper_tail_reference")].set_index(["seed", "scope"])
    evidence = summary.loc[summary.method.eq(method)].set_index(["seed", "scope"])
    matched = evidence.xs("venue_matched", level="scope")
    ordinary = evidence.xs("unstratified", level="scope")
    strict = evidence.xs("strict_fold", level="scope")
    return bool(matched.delta.gt(0).all() and matched.wins_when_changed.ge(.55).all()
                and matched.coverage.gt(current.xs("venue_matched", level="scope").coverage).all()
                and ordinary.delta.ge(0).all() and strict.nonlosses.ge(3).all() and strict.wins.ge(1).all())


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    estimates_oof, estimates_test, held = crossfit(train, test, folds, title_oof, title_test, ordinal_oof,
                                                  kernel_oof, kernel_test)
    verifier_oof, verifier_test, verifier_held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof,
                                                             kernel_oof, kernel_test)
    if not np.isfinite(estimates_oof).all() or not np.isfinite(estimates_test).all():
        raise ValueError("Missing calibrated predictions")
    for (fold, rows), (ref_fold, ref_rows) in zip(held, verifier_held, strict=True):
        if fold != ref_fold:
            raise ValueError("Validation block drift")
        np.testing.assert_array_equal(rows, ref_rows)
    signals = (raw_oof, raw_oof + .2 * verifier_oof[:, 1], ordinal_oof, *estimates_oof.T)
    test_signals = (raw_test, raw_test + .2 * verifier_test[:, 1], ordinal_test, *estimates_test.T)
    ids = test.id.to_numpy(dtype=str)
    priorities = policies(ids, test.venue.to_numpy(), *test_signals)
    require_reference_matches(priorities, ids)
    detail = pd.concat([assess(train, test, signals, held, seed, policy_factory=policies) for seed in SEEDS],
                       ignore_index=True)
    summary = summarize(detail)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    detail.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)
    choice = priorities["expected_metric_trades"]
    baseline = priorities["upper_tail_reference"]
    swaps = int(np.count_nonzero((choice > 0) & (baseline == 0)))
    assert np.count_nonzero(choice) == 358 and swaps <= MAX_TRADES
    candidate = None
    if swaps and trial_supported(summary) and all(not np.array_equal(choice, priorities[ref]) for ref in REFERENCES):
        candidate = ROOT / "submissions/candidates/aligned_specter_venue_slot_trades_top358_trial.csv"
        frame = pd.DataFrame({"id": ids, "priority": choice})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), frame)
        else:
            frame.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    counts = {name: test.assign(selected=values > 0).groupby("venue").selected.sum().to_dict()
              for name, values in priorities.items() if name in (
                  "upper_tail_reference", "expected_metric_trades", "coverage_only_trades")}
    counts = {name: {venue: int(n) for venue, n in count.items()} for name, count in counts.items()}
    decision = {"candidate": str(candidate) if candidate else None, "test_swaps": swaps,
                "test_selected_by_venue": counts, "max_estimated_relevance_drop": MAX_EXPECTED_RELEVANCE_DROP,
                "baseline_sha256": sha256(REFERENCES["upper_tail_reference"].read_bytes()).hexdigest()}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    columns = ["seed", "scope", "method", "score", "delta", "wins", "changed_pairs", "coverage", "relevance",
               "swaps", "net_target_worthwhile", "net_high"]
    print(summary.loc[summary.method.isin(["upper_tail_reference", "expected_metric_trades", "coverage_only_trades"]),
                      columns].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
