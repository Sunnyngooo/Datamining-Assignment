"""Evaluate held-out publication-history adjustments to the current SPECTER2 rank."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from build_submission import SPECTER_ZIP, TEST_CSV, TRAIN_CSV, Policy, load_specter, priority_for
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, FRACTION, metadata_features, summary_for
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "author_history"
ORDINAL_OUTPUT = OUTPUT.parent / "ordinal_kaggle_output/ordinal_results"


def author_key(name):
    cleaned = unicodedata.normalize("NFKC", name).casefold()
    cleaned = re.sub(r"[^\w\s'-]", " ", cleaned)
    return " ".join(cleaned.split())


def authors(text):
    # Exact normalized names only. Drop initials-only and empty tokens.
    names = {author_key(part) for part in re.split(r"[,;]", text)}
    return {name for name in names if len(name.replace(" ", "")) >= 5 and len(name.split()) >= 2}


def author_rows(sets, support):
    result = []
    for names in sets:
        # Keep the weight per paper comparable across different team sizes.
        present = sorted(name for name in names if support.get(name, 0) >= 2)
        scale = 1 / np.sqrt(max(len(names), 1))
        result.append({name: scale for name in present})
    return result


def title_type(papers):
    title = papers.title.str.strip().str.casefold()
    # Use narrow cues. A title about a proceedings collection is not itself front matter.
    plain = title.str.fullmatch(
        r"(?:pre[- ]?face|foreword|front matter|back matter|table of contents|index|"
        r"(?:author|subject) index|copyright(?: page)?|title page|cover page|editorial)[.!]?"
    )
    collection = title.str.match(r"^(?:proceedings of\b|preface[:\-]|foreword[:\-])")
    return plain | collection


def train_author_models(train, test, folds):
    papers = pd.concat([train, test], ignore_index=True)
    names = papers.authors.map(authors).tolist()
    meta = metadata_features(papers).drop(columns="frontmatter").assign(
        title_type=title_type(papers).astype(float),
        authors_missing=papers.authors.str.strip().eq("").astype(float),
    )
    meta_x = sparse.csr_matrix(meta.to_numpy(dtype=float) * .5)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    labels = (train.Label.to_numpy(dtype=float) - 1) / 4
    test_rows = np.arange(len(train), len(papers))
    name_oof = np.full(len(train), np.nan)
    combined_oof = np.full(len(train), np.nan)
    coverage_oof = np.zeros(len(train), dtype=bool)
    name_test = []
    combined_test = []
    coverage_test = []
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        held_doi = set(doi.iloc[valid]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
        query = np.r_[valid, test_rows]
        support = Counter(name for i in fit for name in names[i])
        vectorizer = DictVectorizer(sparse=True)
        seen = vectorizer.fit_transform(author_rows([names[i] for i in fit], support))
        queried = vectorizer.transform(author_rows([names[i] for i in query], support))
        if not seen.shape[1]:
            raise ValueError(f"No repeated authors in fold {fold}")
        design = sparse.hstack([meta_x[fit], seen], format="csr")
        model = Ridge(alpha=5., solver="lsqr", tol=1e-9).fit(design, labels[fit])
        offset = np.asarray(queried @ model.coef_[meta_x.shape[1]:]).ravel()
        gain = model.predict(sparse.hstack([meta_x[query], queried], format="csr"))
        known = queried.getnnz(axis=1) > 0
        count = len(valid)
        name_oof[valid], combined_oof[valid], coverage_oof[valid] = offset[:count], gain[:count], known[:count]
        name_test.append(offset[count:])
        combined_test.append(gain[count:])
        coverage_test.append(known[count:])
        print(f"Author history fold {fold}/5 | supported names {seen.shape[1]} | validation coverage {known[:count].mean():.1%}", flush=True)
    return (name_oof, np.mean(name_test, axis=0), combined_oof, np.mean(combined_test, axis=0),
            coverage_oof, np.mean(coverage_test, axis=0))


def load_ordinal(train, test, folds, title_oof, title_test):
    oof = pd.read_csv(ORDINAL_OUTPUT / "ordinal_oof.csv", dtype={"id": str})
    pred = pd.read_csv(ORDINAL_OUTPUT / "ordinal_test.csv", dtype={"id": str})
    for frame, ids in ((oof, train.id), (pred, test.id)):
        np.testing.assert_array_equal(frame.id, ids)
    np.testing.assert_array_equal(oof.fold, folds)
    np.testing.assert_array_equal(oof.Label, train.Label)
    np.testing.assert_allclose(oof.raw_gain, title_oof, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(pred.raw_gain, title_test, atol=1e-8, rtol=1e-6)
    values = oof.ordinal_gain.to_numpy(), pred.ordinal_gain.to_numpy()
    if not all(np.isfinite(value).all() and ((value >= 0) & (value <= 1)).all() for value in values):
        raise ValueError("Invalid ordinal probabilities")
    return values


def observed_scores(title, ordinal, author_effect, author_gain):
    return {
        "title_baseline": title,
        "title80_ordinal20_reference": .80 * title + .20 * ordinal,
        "author_history_only": author_gain,
        # A one-dimensional author offset keeps all untouched scores on the original scale.
        "title_author_offset": title + np.clip(.50 * author_effect, -.07, .07),
        "title80_history20": .80 * title + .20 * author_gain,
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, s_oof, s_test = load_specter(train, test)
    title_oof, title_test = s_oof[:, 0], s_test.mean(axis=0)[:, 0]
    ord_oof, ord_test = load_ordinal(train, test, folds, title_oof, title_test)
    shift_oof, shift_test, gain_oof, gain_test, covered_oof, covered_test = train_author_models(train, test, folds)
    scores = observed_scores(title_oof, ord_oof, shift_oof, gain_oof)
    predictions = observed_scores(title_test, ord_test, shift_test, gain_test)
    if not all(np.isfinite(values).all() for values in (*scores.values(), *predictions.values())):
        raise ValueError("Nonfinite model scores")
    summary, metrics = summary_for(train, test, folds, scores)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    for name, metric in metrics.items():
        metric.to_csv(OUTPUT / f"{name}_scores.csv", index=False)
    for name, base, known in (("oof", train, covered_oof), ("test", test, covered_test)):
        coverage = base.assign(coverage=known).groupby("venue").coverage.agg(["size", "mean"])
        coverage.to_csv(OUTPUT / f"{name}_coverage.csv")
    pd.DataFrame({"id": train.id, "fold": folds, **scores}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, **predictions}).to_csv(OUTPUT / "test_scores.csv", index=False)

    # Keep the earlier promotion rule. Treat smaller positive signals as exploratory.
    eligible = []
    for policy in ("title_author_offset", "title80_history20"):
        evidence = summary.loc[summary.policy.eq(policy)].set_index("scope")
        draws = evidence.loc[["venue_matched", "unstratified"]]
        if (draws.mean_delta.ge(.005) & draws.win_fraction.ge(.70)).all() and evidence.loc["fold", "wins"] >= 4:
            eligible.append(policy)
    winner = max(eligible, key=lambda policy: metrics["venue_matched"][policy].mean(), default=None)
    ids = test.id.to_numpy(dtype=str)
    previous = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(previous.id, ids)
    np.testing.assert_array_equal(previous.priority, priority_for(Policy(title_test, title_test, FRACTION), ids))
    candidate = None
    if winner:
        rank = predictions[winner]
        priority = priority_for(Policy(rank, rank, FRACTION), ids)
        assert np.count_nonzero(priority) == 358 and not np.array_equal(priority, previous.priority)
        result = pd.DataFrame({"id": ids, "priority": priority})
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{winner}_top358.csv"
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), result)
        else:
            result.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    (OUTPUT / "decision.json").write_text(json.dumps({
        "candidate": str(candidate) if candidate else None,
        "baseline_sha256": sha256(BASELINE_PATH.read_bytes()).hexdigest(),
        "source_sha256": sha256(SPECTER_ZIP.read_bytes()).hexdigest(),
        "oof_author_coverage": float(covered_oof.mean()),
        "test_author_coverage_any_fold": float((covered_test > 0).mean()),
        "policy_promotion": "+0.005 and >=70% paired wins for both distributions, >=4/5 folds",
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False), flush=True)
    print(f"Author coverage OOF {covered_oof.mean():.1%}, on test in any fold {(covered_test > 0).mean():.1%}")
    print("Candidate:", candidate)


if __name__ == "__main__":
    main()
