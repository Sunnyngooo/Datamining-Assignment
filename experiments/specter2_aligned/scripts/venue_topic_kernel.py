"""Fit separate shared and venue-specific topic effects with a product kernel."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from abstract_sections import fit_predict
from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, kernel_for, load_embeddings, load_specter, train_local_kernel
from evaluate_grade_distribution import assess_policies
from shortlist_verifier import fit_verifier
from specter_adapter_ablation import embed
from src.data.data import load_input
from venue_year_calibration import fit_adjustments

OUTPUT = Path(__file__).resolve().parent / "venue_topic_kernel"
MODES = ("product_kernel_native", "product_kernel20", "domain_topic_delta", "domain_topic_delta_and_year")


def context_kernel(embedding, venues, years, left, right):
    similarity = np.clip(embedding[left] @ embedding[right].T, -1, 1)
    topic = np.exp(-4 * (1 - similarity))
    same_venue = venues[left, None] == venues[None, right]
    year_gap = np.abs(years[left, None] - years[None, right])
    nearby_year = np.nan_to_num(np.exp(-year_gap / 2.5))
    return .22 * topic + .32 * topic * same_venue + .22 * topic * same_venue * nearby_year


def fit_models(train, test, folds):
    papers = pd.concat((train, test), ignore_index=True)
    bge = load_embeddings(papers.id.to_numpy())
    specter = embed(papers)["classification_adapter"]
    venues = papers.venue.to_numpy()
    years = papers.year.to_numpy(dtype=float, na_value=np.nan)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    labels = train.Label.to_numpy()
    targets = np.column_stack(((labels - 1) / 4, labels > 1))
    test_rows = np.arange(len(train), len(papers))
    oof = np.full((len(train), 2), np.nan)
    output = []
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        held_doi = set(doi.iloc[valid]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
        query = np.r_[valid, test_rows]
        kernel, cross = kernel_for(train.iloc[fit], papers.iloc[query], bge, fit, query)
        kernel = .65 * kernel + context_kernel(specter, venues, years, fit, fit)
        cross = .65 * cross + context_kernel(specter, venues, years, query, fit)
        scores = fit_predict(kernel, cross, targets[fit])
        oof[valid] = scores[:len(valid)]
        output.append(scores[len(valid):])
        print(f"Venue-topic kernel fold {fold}/5", flush=True)
    evaluated = np.stack(output)
    if not np.isfinite(oof).all() or not np.isfinite(evaluated).all():
        raise ValueError("Venue-topic kernel scores are incomplete")
    return oof, evaluated


def policies(raw, ordinal, upper, base, product, year):
    rank = raw + .2 * upper
    gate = .8 * raw + .2 * ordinal
    difference = .5 * np.clip(product[:, 0] - base[:, 0], -.10, .10)
    return {
        "title_baseline": (raw, raw),
        "ordinal_reference": (gate, gate),
        "upper_tail_reference": (raw, rank),
        "static_combination": (gate, rank),
        "product_kernel_native": (product[:, 0], product[:, 0]),
        "product_kernel20": (.8 * raw + .2 * product[:, 0], .8 * rank + .2 * product[:, 0]),
        "domain_topic_delta": (gate + difference, rank + difference),
        "domain_topic_delta_and_year": (gate + difference + .5 * year, rank + difference + .5 * year),
    }


def main():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test[:, :, 0].mean(axis=0)
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    base_oof, base_test = train_local_kernel(train, test, folds)
    upper_oof, upper_test, held = fit_verifier(train, test, folds, title_oof, title_test, ordinal_oof, base_oof, base_test)
    product_oof, product_test = fit_models(train, test, folds)
    year_oof, year_test, _ = fit_adjustments(train, test, folds, raw_oof, title_test[:, :, 0], reliability=True)
    oof = policies(raw_oof, ordinal_oof, upper_oof[:, 1], base_oof, product_oof, year_oof)
    deployed = policies(raw_test, ordinal_test, upper_test[:, 1], base_test.mean(axis=0), product_test.mean(axis=0), year_test)
    decision = assess_policies(train, test, oof, deployed, held, OUTPUT, "specter_venue_topic", MODES)
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
