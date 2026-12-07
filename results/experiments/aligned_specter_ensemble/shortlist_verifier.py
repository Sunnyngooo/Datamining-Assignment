"""Compare three ways to improve the submitted SPECTER2 shortlist at fixed size."""

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

from author_history import ORDINAL_OUTPUT, load_ordinal
from build_submission import SPECTER_ZIP, TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, matching_venue_counts, metadata_features
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score

OUTPUT = Path(__file__).resolve().parent / "shortlist_verifier"
FRACTION = 358 / 596
TRIAL_POLICIES = ("three_way", "negative_verifier", "upper_tail_rerank")
FRONTMATTER = re.compile(
    r"^\s*(?:(?:front matter|back matter|table of contents|author index|subject index|"
    r"copyright(?: page)?|editorial board|title page|cover page|conference organization|"
    r"program committee|general chair(?:'s)? message)\s*[.!]?$|(?:preface|foreword|welcome message)\b|"
    r"proceedings of (?:the|volume)\b)", re.IGNORECASE,
)


def model_features(meta, title, ordinal, kernel):
    return meta.assign(title_gain=title[:, 0], title_probability=title[:, 1],
                       ordinal_gain=ordinal, kernel_gain=kernel[:, 0], kernel_worthwhile=kernel[:, 1])


def classifier(frame, target, weights):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.12, max_iter=1000))
    return model.fit(frame, target, logisticregression__sample_weight=weights)


def fit_scores(frame, labels):
    weights = np.where(frame.title_gain >= frame.title_gain.quantile(.40), 1.5, 1.0)
    return (classifier(frame, labels > 1, weights),
            classifier(frame, labels >= 4, weights),
            classifier(frame[["title_gain"]], labels >= 4, weights))


def predict_scores(fitted, frame):
    worthwhile, upper, raw_control = fitted
    low_risk = worthwhile.predict_proba(frame)[:, 1]
    upper_delta = upper.predict_proba(frame)[:, 1] - raw_control.predict_proba(frame[["title_gain"]])[:, 1]
    return np.column_stack((low_risk, upper_delta))


def fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test):
    n = len(train)
    labels = train.Label.to_numpy(dtype=int)
    meta = metadata_features(pd.concat([train, test], ignore_index=True))
    features = model_features(meta.iloc[:n], title_oof, ordinal_oof, kernel_oof)
    groups = normalize_title(train.title)
    groups = groups.where(groups.ne(""), train.id).to_numpy()
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    verifier_oof = np.full((n, 2), np.nan)
    verifier_test = []
    held_blocks = []
    for fold in range(1, 6):
        rows = np.flatnonzero(folds == fold)
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        for fit, valid in splitter.split(features.iloc[rows], labels[rows], groups[rows]):
            fit_rows, valid_rows = rows[fit], rows[valid]
            held_doi = set(doi.iloc[valid_rows]) - {""}
            fit_rows = fit_rows[~doi.iloc[fit_rows].isin(held_doi).to_numpy()]
            models = fit_scores(features.iloc[fit_rows], labels[fit_rows])
            verifier_oof[valid_rows] = predict_scores(models, features.iloc[valid_rows])
            held_blocks.append((fold, valid_rows))

        with np.load(ORDINAL_OUTPUT / f"ordinal_fold{fold}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["test_ids"], test.id)
            np.testing.assert_array_equal(data["valid_ids"], train.id.iloc[rows])
            np.testing.assert_allclose(data["valid"], ordinal_oof[rows], atol=1e-7, rtol=1e-6)
            ordinal_test = data["test"]
        query = model_features(meta.iloc[n:], title_test[fold - 1], ordinal_test, kernel_test[fold - 1])
        models = fit_scores(features.iloc[rows], labels[rows])
        verifier_test.append(predict_scores(models, query))
    return verifier_oof, np.mean(verifier_test, axis=0), held_blocks


def policy_scores(title, ordinal, kernel, verifier, frontmatter):
    penalty = .08 * np.clip((.55 - verifier[:, 0]) / .55, 0, 1)
    three_way = .80 * title + .10 * ordinal + .10 * kernel
    ordinal_blend = .80 * title + .20 * ordinal
    return {
        "title_baseline": (title, title),
        "frontmatter_filter": (np.where(frontmatter, -10.0, title), title),
        "ordinal_reference": (ordinal_blend, ordinal_blend),
        "three_way": (three_way, three_way),
        "negative_verifier": (title - penalty, title),
        "upper_tail_rerank": (title, title + .20 * verifier[:, 1]),
    }


def make_priority(ids, gate, rank, *, fraction=FRACTION):
    count = round(fraction * len(ids))
    keep = np.lexsort((ids, -gate))[:count]
    order = keep[np.lexsort((ids[keep], -rank[keep]))]
    result = np.zeros(len(ids), dtype=int)
    result[order] = np.arange(count, 0, -1)
    return result


def compare(train, test, policies, held_blocks, *, seed=42, priority_builder=None):
    ids, labels = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    counts = matching_venue_counts(test, len(test))
    pools = {venue: np.flatnonzero(train.venue.eq(venue).to_numpy()) for venue in counts.index}
    eligible = np.flatnonzero(train.venue.isin(counts.index).to_numpy())
    rng = np.random.default_rng(seed)
    matches = []
    if priority_builder is None:
        priority_builder = lambda name, paper_ids, gate, rank: make_priority(paper_ids, gate, rank)

    def grade(scope, draw, fold, rows, halves):
        for name, (gate, rank) in policies.items():
            priority = priority_builder(name, ids[rows], gate[rows], rank[rows])
            scores = [compute_competition_score(labels[rows][half], priority[half], ids[rows][half])["score"]
                      for half in halves]
            matches.append({"scope": scope, "draw": draw, "fold": fold, "method": name, "score": np.mean(scores)})

    for draw in range(500):
        matched = np.concatenate([rng.choice(pools[v], int(k), replace=False) for v, k in counts.items()])
        random = rng.choice(eligible, size=len(test), replace=False)
        for scope, rows in (("venue_matched", matched), ("unstratified", random)):
            grade(scope, draw, 0, rows, np.array_split(rng.permutation(len(rows)), 2))
    for draw, (fold, rows) in enumerate(held_blocks):
        rows = rows[np.isin(rows, eligible)]
        grade("strict_fold", draw, fold, rows, np.array_split(rng.permutation(len(rows)), 2))

    details = pd.DataFrame(matches)
    summary = []
    for scope, frame in details.groupby("scope", sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        paired = frame.groupby([key, "method"]).score.mean().unstack()
        for name in paired.columns:
            delta = paired[name] - paired.title_baseline
            summary.append({"scope": scope, "method": name, "mean": paired[name].mean(), "delta": delta.mean(),
                            "wins": int(delta.gt(0).sum()), "pairs": len(delta), "win_fraction": delta.gt(0).mean(),
                            "p05_delta": delta.quantile(.05), "p95_delta": delta.quantile(.95)})
    return pd.DataFrame(summary), details


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    verifier_oof, verifier_test, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernel_oof, kernel_test)
    front_oof, front_test = (table.title.str.contains(FRONTMATTER).to_numpy() for table in (train, test))
    oof = policy_scores(raw_oof, ordinal_oof, kernel_oof[:, 0], verifier_oof, front_oof)
    predictions = policy_scores(raw_test, ordinal_test, kernel_test.mean(axis=0)[:, 0], verifier_test, front_test)
    if not all(np.isfinite(array).all() for score in (*oof.values(), *predictions.values()) for array in score):
        raise ValueError("Nonfinite policy scores")
    summary, details = compare(train, test, oof, held)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    ids = test.id.to_numpy(dtype=str)
    previous = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(previous.id, ids)
    baseline = make_priority(ids, *predictions["title_baseline"])
    np.testing.assert_array_equal(previous.priority, baseline)
    submitted_ordinal = make_priority(ids, *predictions["ordinal_reference"])
    overlap = []
    eligible = []
    for name, policy in predictions.items():
        priority = make_priority(ids, *policy)
        diff = int(np.count_nonzero(priority != baseline))
        overlap.append({"method": name, "changed_priorities": diff,
                        "new_selected": int(np.count_nonzero((priority > 0) & (baseline == 0)))})
        if name not in TRIAL_POLICIES or not diff or np.array_equal(priority, submitted_ordinal):
            continue
        evidence = summary.loc[summary.method.eq(name)].set_index("scope")
        # This is the minimum bar for a clearly marked optional trial. The earlier
        # +.005/70%/4-fold criterion still applies to promoting a main submission.
        sample = evidence.loc[["venue_matched", "unstratified"]]
        if (sample.delta.gt(0).all() and evidence.loc["venue_matched", "win_fraction"] >= .55
                and evidence.loc["strict_fold", "wins"] >= 3):
            eligible.append(name)
    pd.DataFrame(overlap).to_csv(OUTPUT / "test_differences.csv", index=False)
    means = summary.loc[summary.scope.eq("venue_matched")].set_index("method")["mean"]
    selected = max(eligible, key=means.get, default=None)
    candidate = None
    if selected:
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{selected}_top358_trial.csv"
        result = pd.DataFrame({"id": ids, "priority": make_priority(ids, *predictions[selected])})
        assert result.priority.gt(0).sum() == 358
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
        else:
            result.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decision = {"candidate": str(candidate) if candidate else None, "eligible": eligible,
                "baseline_sha256": sha256(BASELINE_PATH.read_bytes()).hexdigest(),
                "specter_archive_sha256": sha256(SPECTER_ZIP.read_bytes()).hexdigest(),
                "frontmatter_label_counts": {str(k): int(v) for k, v in train.loc[front_oof].Label.value_counts().items()},
                "frontmatter_test_count": int(front_test.sum()),
                "frontmatter_selected_by_baseline": int(np.count_nonzero(front_test & (baseline > 0))),
                "trial_criterion": "positive paired mean in both mixes, >=55% venue-matched wins, >=3/5 strict folds"}
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print(pd.DataFrame(overlap).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
