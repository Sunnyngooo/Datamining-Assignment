"""Stress-test the title distillation branch on held-out calendar-year blocks."""

import json

import numpy as np
import pandas as pd
import torch

from abstract_distillation import MODES, SEEDS, fit_head, teacher_targets, train_scaled_features
from abstract_sections import embed_sections, load_sections
from build_submission import TEST_CSV, TRAIN_CSV, load_embeddings
from citation_graph_ranker import read_graph
from evaluate_consensus_and_authors import HERE
from evaluate_grade_distribution import GAIN
from fetch_openalex_metadata import doi_keys
from shortlist_verifier import make_priority
from specter_adapter_ablation import embed
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score

OUTPUT = HERE.parent / "results" / "abstract_distillation" / "year_block_audit"
YEAR_BLOCKS = ((2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026))


def main():
    train, _ = load_input(TRAIN_CSV)
    # The frozen caches contain both CSVs. Align them to their stored ID order and
    # restrict all audit features, fit rows, and scoring to the labeled train rows.
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    papers = pd.concat((train, test), ignore_index=True)
    available, starts, ends = load_sections(papers)
    abstract = embed_sections(papers, available, starts, ends)[:len(train)]
    graph, _, _, snapshot = read_graph(papers)
    embeddings = (*embed(papers).values(), load_embeddings(papers.id.to_numpy()))
    train_embeddings = tuple(a[:len(train)] for a in embeddings)
    labels = train.Label.to_numpy(dtype=np.int64)
    ids = train.id.to_numpy(dtype=str)
    doi = doi_keys(train)
    titles = normalize_title(train.title)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for fold, (start, end) in enumerate(YEAR_BLOCKS, start=1):
        mask = train.year.between(start, end).to_numpy(dtype=bool, na_value=False)
        held = np.flatnonzero(mask)
        duplicate = doi.isin(set(doi[mask]) - {""}) | titles.isin(set(titles[mask]) - {""})
        fit = np.flatnonzero(~mask & ~duplicate.to_numpy())
        meta = train[["year"]].astype(float).fillna(float(train.year.iloc[fit].median()))
        for venue in sorted(train.venue.iloc[fit].unique()):
            meta["venue_" + venue] = train.venue.eq(venue).astype(float)
        features = train_scaled_features(train_embeddings, meta, fit)
        target = teacher_targets(fit, abstract, available[:len(train)], graph[:len(train)])
        for name in MODES:
            distribution = np.mean([fit_head(features[fit], labels[fit] - 1, features[held], target, name,
                                             seed + 1000 * fold, device) for seed in SEEDS], axis=0)
            score = distribution @ GAIN
            priority = make_priority(ids[held], score, score)
            metrics = compute_competition_score(labels[held], priority, ids[held])
            results.append(dict(start=start, end=end, fit=len(fit), held=len(held), method=name, **metrics))
        print(f"Years {start}-{end} | fit {len(fit)} | held {len(held)}", flush=True)
    scores = pd.DataFrame(results)
    wide = scores.pivot(index=["start", "end"], columns="method", values="score")
    delta = wide.subtract(wide["title_control"], axis="index")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    delta.to_csv(OUTPUT / "delta_vs_control.csv")
    (OUTPUT / "config.json").write_text(json.dumps(dict(year_blocks=YEAR_BLOCKS, seeds=SEEDS, rows=len(train),
                                                        graph_sha256=snapshot), indent=2) + "\n", encoding="utf-8")
    print(wide.round(5).to_string())
    print(delta.round(5).to_string())
    print(delta.mean().round(5).to_string())


if __name__ == "__main__":
    main()
