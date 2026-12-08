"""Learn paper-track effects from verified public proceedings metadata."""

from difflib import SequenceMatcher
from hashlib import sha256
from html import unescape
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score

from abstract_sections import fit_predict
from build_submission import kernel_for, load_embeddings, load_specter
from calibrate_grade_priors import prepare_grade_prior_policies
from citation_graph_ranker import coupling
from evaluate_consensus_and_authors import ABSTRACT, HERE, REFERENCES, UPPER, finish_evaluation
from fetch_openalex_metadata import doi_keys
from src.data.text import normalize_title

OUTPUT = HERE.parent / "results" / "proceedings"
INPUT = OUTPUT / "public_proceedings.json"
CAVS_DOI = r"^10\.1109/cavs\d*\.(2019|2020)\."


def match_records(papers, records):
    frame = pd.DataFrame(records)
    frame["normalized"] = normalize_title(frame.title.map(unescape))
    frame = frame.drop_duplicates(subset=["venue", "year", "normalized", "doi"])
    by_doi = {row.doi: row for row in frame.itertuples(index=False)}
    grouped = frame.groupby(["venue", "year", "normalized"], sort=False)
    by_title = {key: block.iloc[0] for key, block in grouped if len(block) == 1}
    result = []
    titles = normalize_title(papers.title.map(unescape))
    for row, key, title in zip(papers.itertuples(index=False), doi_keys(papers), titles, strict=True):
        details = dict(series="", section="", volume="", pages=np.nan, matched_via="", source="")
        if row.venue == "cav" and re.match(CAVS_DOI, key):
            details.update(series="connected_automated_vehicles_symposium", matched_via="doi_series",
                           source="https://ieeexplore.ieee.org/document/9334558/")
        elif title:
            rec = by_doi.get(key)
            mode = "doi"
            if rec is None or rec.year != row.year or rec.venue != row.venue or (
                SequenceMatcher(None, title, rec.normalized, autojunk=False).ratio() < .90
            ):
                rec = by_title.get((row.venue, row.year, title))
                mode = "title_year"
            if rec is not None:
                details.update(series=rec.series, section=rec.section, volume=rec.volume,
                               pages=rec.pages, matched_via=mode, source=rec.source)
        result.append(details)
    return pd.DataFrame(result, index=papers.index)


def track_features(papers, meta):
    descriptive = []
    for paper, item in zip(papers.itertuples(index=False), meta.itertuples(index=False), strict=True):
        if not item.series:
            descriptive.append({})
            continue
        row = {f"series:{item.series}": 1.0}
        section = item.section.strip().casefold()
        if section:
            row[f"section:{paper.venue}:{section}"] = 1.
            for term in set(re.findall(r"\b[a-z]{4,}\b", section)):
                row[f"topic:{paper.venue}:{term}"] = .50
        if pd.notna(item.pages):
            band = min(int(item.pages) // 4, 8)
            row[f"page-length:{paper.venue}:{band}"] = .65
        descriptive.append(row)
    return descriptive


def shrink_difference(fit_keys, fit_outcomes, query_keys, query_predictions, pseudo_count):
    """Compare label rates with predicted rates after accounting for the shared venue."""
    cols = ["gain", "worthwhile"]
    fit = fit_keys.reset_index(drop=True).join(pd.DataFrame(fit_outcomes, columns=cols))
    query = query_keys.reset_index(drop=True).join(pd.DataFrame(query_predictions, columns=cols))
    group = [col for col in fit_keys if col != "venue"][-1]
    keys = list(fit_keys)
    fit_venue = fit.groupby("venue")[cols].mean()
    query_venue = query.groupby("venue")[cols].mean()
    stats = fit.groupby(keys)[cols].agg(["mean", "size"])
    prediction = query.groupby(keys)[cols].mean()
    source = stats.reindex(prediction.index)
    venue = prediction.index.get_level_values("venue")
    fit_mean = fit_venue.reindex(venue).to_numpy()
    raw_mean = query_venue.reindex(venue).to_numpy()
    differences = np.nan_to_num(source.xs("mean", axis=1, level=1).to_numpy() - fit_mean)
    differences -= prediction.to_numpy() - raw_mean
    size = source[("gain", "size")].fillna(0).to_numpy()
    effects = (size / (size + pseudo_count))[:, None] * differences
    effects[prediction.index.get_level_values(group) == ""] = 0
    return pd.DataFrame(effects, index=prediction.index).reindex(pd.MultiIndex.from_frame(query_keys)).to_numpy()


def fitted_effects(train, test, folds, aux, meta):
    papers = pd.concat((train, test), ignore_index=True)
    title_folds, title, test_title = load_specter(train, test)
    np.testing.assert_array_equal(folds, title_folds)
    embeddings = load_embeddings(papers.id.to_numpy())
    doi = doi_keys(train)
    targets = np.column_stack(((train.Label.to_numpy() - 1) / 4, train.Label.to_numpy() > 1))
    test_rows = np.arange(len(train), len(papers))
    frame = papers[["venue"]].assign(series=meta.series)
    tracks = frame.assign(track=meta.section.str.casefold())
    modes = ("title_kernel", "track_kernel", "series_shift", "track_shift")
    oof = {name: np.full((len(train), 2), np.nan) for name in modes}
    predicted = {name: [] for name in modes}
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds != fold) & ~doi.isin(set(doi.iloc[held]) - {""}).to_numpy())
        query = np.r_[held, test_rows]
        base, cross = kernel_for(train.iloc[fit], papers.iloc[query], embeddings, fit, query)
        public, public_cross = coupling(aux, fit, query)
        raw = np.concatenate((title[held], test_title[fold-1]))
        outputs = {
            "title_kernel": fit_predict(base.copy(), cross, targets[fit]),
            "track_kernel": fit_predict(base + .55 * public, cross + .55 * public_cross, targets[fit]),
            "series_shift": shrink_difference(frame.iloc[fit], targets[fit], frame.iloc[query], raw, 20),
            "track_shift": shrink_difference(tracks.iloc[fit], targets[fit], tracks.iloc[query], raw, 25),
        }
        for key, scores in outputs.items():
            oof[key][held] = scores[:len(held)]
            predicted[key].append(scores[len(held):])
        print(f"Proceedings fold {fold}/5 | labeled records with verified series {frame.series.iloc[fit].ne('').sum()}", flush=True)
    return oof, {key: np.mean(scores, axis=0) for key, scores in predicted.items()}


def policies(existing, scores, matched):
    title, track = scores["title_kernel"], scores["track_kernel"]
    alternatives = {"title_kernel_native": (title[:, 0], title[:, 0]),
                    "track_kernel_native": (track[:, 0], track[:, 0])}
    for name, correction in (("track_kernel", track-title), ("series", scores["series_shift"]),
                             ("series_and_track", scores["series_shift"] + scores["track_shift"])):
        gain, worthwhile = correction.T
        gate_delta = .65 * np.clip(gain + .35 * worthwhile, -.18, .18) * matched
        order_delta = .65 * np.clip(gain, -.18, .18) * matched
        for reference, suffix in ((UPPER, "_upper"), (ABSTRACT, "_abstract")):
            gate, order = existing[reference]
            alternatives[name + suffix] = (gate + gate_delta, order + order_delta)
    return alternatives


def main():
    train, test, folds, original_oof, original_test, held = prepare_grade_prior_policies()
    papers = pd.concat((train, test), ignore_index=True)
    snapshot = INPUT.read_bytes()
    meta = match_records(papers, json.loads(snapshot))
    meta.assign(id=papers.id, dataset=np.where(np.arange(len(papers)) < len(train), "train", "test")).to_csv(
        OUTPUT / "verified_sources.csv", index=False)
    matched = meta.series.ne("").to_numpy()
    features = track_features(papers, meta)
    train_scores, test_scores = fitted_effects(train, test, folds, features, meta)
    oof = {key: original_oof[key] for key in REFERENCES}
    deployed = {key: original_test[key] for key in REFERENCES}
    oof.update(policies(oof, train_scores, matched[:len(train)]))
    deployed.update(policies(deployed, test_scores, matched[len(train):]))
    modes = tuple(name for name in oof if name not in REFERENCES)
    decision = finish_evaluation(train, test, oof, deployed, held, OUTPUT, modes)
    for split, frame in (("train", meta.iloc[:len(train)]), ("test", meta.iloc[len(train):])):
        decision[split + "_series"] = frame.series.value_counts().to_dict()
    usable = matched[:len(train)]
    labels = train.Label.to_numpy()[usable]
    decision["kernel_diagnostic"] = {}
    for name in ("title_kernel", "track_kernel"):
        gain, prob = train_scores[name][usable].T
        decision["kernel_diagnostic"][name] = dict(gain_rmse=mean_squared_error((labels-1)/4, gain)**.5,
                                                    worthwhile_auc=roc_auc_score(labels > 1, prob))
    decision["source_sha256"] = sha256(snapshot).hexdigest()
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
