"""Test public bibliographic features with matched five-fold LightGBM fits."""

from difflib import SequenceMatcher
from hashlib import sha256
import json
import re

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, load_specter, train_local_kernel
from evaluate_grade_distribution import assess_policies
from fetch_openalex_metadata import OUTPUT, doi_keys, known_work_ids
from shortlist_verifier import fit_verifier
from src.data.data import load_input
from src.data.text import normalize_title

CITATION_CUTOFF = 2025
MODES = ("metadata35", "bibliographic_delta35", "bibliographic_delta70")


def read_public_records():
    pages = sorted((*OUTPUT.glob("pages/page_*.json"), *OUTPUT.glob("work_pages/page_*.json")))
    if not pages:
        raise FileNotFoundError("Run fetch_openalex_metadata.py first")
    records = {}
    digest = sha256()
    for path in pages:
        value = path.read_bytes()
        digest.update(value)
        for record in json.loads(value)["records"]:
            records[record["id"].rsplit("/", 1)[-1]] = record
    return records, digest.hexdigest()


def number(value):
    return float(value) if value is not None and re.fullmatch(r"\d+", str(value)) else np.nan


def metadata_features(papers, records):
    by_doi = {re.sub(r"^https?://(?:dx\.)?doi\.org/", "", rec["doi"].casefold()): rec
              for rec in records.values() if rec.get("doi")}
    ids = known_work_ids().reindex(papers.id)
    titles = normalize_title(papers.title)
    names = normalize_title(pd.Series({key: rec.get("title") or "" for key, rec in records.items()}))
    rows = []
    for row, title, key, past_id in zip(papers.itertuples(index=False), titles, doi_keys(papers), ids):
        exact_record = by_doi.get(key)
        record = exact_record or records.get(past_id)
        if record is None:
            rows.append({})
            continue
        openalex_id = record["id"].rsplit("/", 1)[-1]
        year = number(record.get("publication_year"))
        score = SequenceMatcher(None, title, names.loc[openalex_id], autojunk=False).ratio()
        if score < (.85 if exact_record else .95) or (pd.notna(row.year) and np.isfinite(year) and abs(year-row.year) > 1):
            rows.append({})
            continue
        bib = record.get("biblio") or {}
        first, last = number(bib.get("first_page")), number(bib.get("last_page"))
        pages = last - first + 1
        age = max(1, CITATION_CUTOFF - year + 1)
        citations = sum(part["cited_by_count"] for part in record.get("counts_by_year", [])
                        if part["year"] <= CITATION_CUTOFF)
        abstract = record.get("abstract_inverted_index") or {}
        rows.append({"openalex_id": openalex_id, "page_count": pages if 1 <= pages <= 200 else np.nan,
                     "references": number(record.get("referenced_works_count")),
                     "citations_through_2025": citations, "citations_per_year": citations / age,
                     "type": record.get("type"), "abstract_words": sum(map(len, abstract.values())) if abstract else np.nan,
                     "title_similarity": score})
    return pd.DataFrame(rows, index=papers.index)


def fit_variants(papers, train_size, labels, folds, metadata):
    author_count = papers.authors.str.count(r"[,;]") + papers.authors.str.strip().ne("")
    base = pd.get_dummies(papers[["venue", "year"]], columns=["venue"], dtype=float).assign(
        authors=author_count, title_words=papers.title.str.split().str.len(), title_chars=papers.title.str.len(),
        formal_doi=doi_keys(papers).str.startswith("10."))
    extras = pd.get_dummies(metadata.drop(columns=["openalex_id", "title_similarity"]), columns=["type"], dtype=float)
    frame = (base, pd.concat((base, extras), axis=1))
    predictions = np.zeros((train_size, len(frame)))
    predicted_test = []
    doi = doi_keys(papers.iloc[:train_size])
    for fold in range(1, 6):
        held = folds == fold
        fit = np.flatnonzero(~held & ~doi.isin(set(doi[held]) - {""}).to_numpy())
        query = np.concatenate((np.flatnonzero(held), np.arange(train_size, len(papers))))
        test_fold = []
        for col, features in enumerate(frame):
            model = LGBMRegressor(n_estimators=180, learning_rate=.04, num_leaves=9, min_child_samples=35,
                                  reg_lambda=4, colsample_bytree=.9, verbosity=-1, n_jobs=4, random_state=42)
            model.fit(features.iloc[fit], labels[fit])
            values = model.predict(features.iloc[query])
            predictions[held, col] = values[:held.sum()]
            test_fold.append(values[held.sum():])
        predicted_test.append(np.column_stack(test_fold))
    return predictions, np.mean(predicted_test, axis=0)


def policies(raw, ordinal, upper, metadata, supported):
    rank = raw + .2 * upper
    ordinal_mix = .8 * raw + .2 * ordinal
    use_metadata = np.where(supported, metadata[:, 1] - raw, 0)
    increment = np.where(supported, metadata[:, 1] - metadata[:, 0], 0)
    return {
        "title_baseline": (raw, raw),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "upper_tail_reference": (raw, rank),
        "static_combination": (ordinal_mix, rank),
        "metadata35": (raw + .35 * use_metadata, rank + .35 * use_metadata),
        "bibliographic_delta35": (raw + .35 * increment, rank + .35 * increment),
        "bibliographic_delta70": (raw + .70 * increment, rank + .70 * increment),
    }


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    papers = pd.concat((train, test), ignore_index=True)
    records, snapshot = read_public_records()
    features = metadata_features(papers, records)
    matched = features.openalex_id.notna().to_numpy()
    training_matched, test_matched = matched[:len(train)], matched[len(train):]
    print(f"Verified matches: {training_matched.sum()}/{len(train)} train; {test_matched.sum()}/{len(test)} test", flush=True)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    labels = (train.Label.to_numpy() - 1) / 4
    metadata_oof, metadata_test = fit_variants(papers, len(train), labels, folds, features)
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernel_oof, kernel_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, kernel_oof, kernel_test)
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], metadata_oof, training_matched)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], metadata_test, test_matched)
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "openalex", MODES)
    mask = training_matched & train.venue.isin(test.venue.unique()).to_numpy()
    decision.update(snapshot_sha256=snapshot, matching_train=int(training_matched.sum()),
                    matching_test=int(test_matched.sum()), citation_cutoff=CITATION_CUTOFF,
                    matched_oof_rmse={name: mean_squared_error(labels[mask], metadata_oof[mask, col]) ** .5
                                      for col, name in enumerate(("base_metadata", "openalex"))})
    features.assign(id=papers.id).to_csv(OUTPUT / "bibliographic_features.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
