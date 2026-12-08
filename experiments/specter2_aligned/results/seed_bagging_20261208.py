"""Seed-bag the abstract-teacher MLP behind the 0.67191 champion.

Stage ``train``: refit ``title_control`` and ``with_abstract_teacher`` for many
training seeds with the exact architecture, folds, features and teacher targets
of ``abstract_distillation.py``. Each seed's per-fold predictions are stored so
that the evaluation can form any seed subset without retraining.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import abstract_distillation as distill
from abstract_sections import embed_sections, load_sections
from build_submission import load_embeddings
from calibrate_grade_priors import prepare_grade_prior_policies
from citation_graph_ranker import read_graph
from evaluate_consensus_and_authors import HERE
from fetch_openalex_metadata import doi_keys
from specter_adapter_ablation import ADAPTER_REVISION, BASE_REVISION, OUTPUT as ADAPTER_OUTPUT
from specter_adapter_ablation import MODES as ADAPTER_MODES

OUTPUT = HERE / "seed_bagging_20261208"
MODES = ("title_control", "with_abstract_teacher")


def embed(papers):
    """Read the cached frozen SPECTER2 title embeddings (same cache key as specter_adapter_ablation.embed)."""
    ids = papers.id.to_numpy(dtype=str)
    signature = sha256(papers[["id", "title"]].to_csv(index=False).encode("utf-8")).hexdigest()
    cache = ADAPTER_OUTPUT / f"specter_title_{BASE_REVISION[:10]}_{ADAPTER_REVISION[:10]}_{signature[:12]}.npz"
    with np.load(cache, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ids"], ids)
        return {name: data[name].astype(np.float64) for name in ADAPTER_MODES}


def train_seeds(train, test, folds, seeds, device):
    papers = pd.concat((train, test), ignore_index=True)
    supported, starts, ends = load_sections(papers)
    abstract = embed_sections(papers, supported, starts, ends)
    work, _, _, _ = read_graph(papers)
    title = embed(papers)
    bge = load_embeddings(papers.id.to_numpy())
    meta = pd.get_dummies(papers[["venue", "year"]], columns=["venue"], dtype=float).fillna(0)
    doi = doi_keys(train)
    labels = train.Label.to_numpy(dtype=np.int64) - 1
    test_rows = np.arange(len(train), len(papers))
    # oof[mode]: (seeds, n_train, 5); test[mode]: (seeds, folds, n_test, 5)
    oof = {m: np.full((len(seeds), len(train), 5), np.nan, dtype=np.float32) for m in MODES}
    tst = {m: np.full((len(seeds), 5, len(test), 5), np.nan, dtype=np.float32) for m in MODES}
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds != fold) & ~doi.isin(set(doi.iloc[held]) - {""}).to_numpy())
        query = np.r_[held, test_rows]
        features = distill.train_scaled_features((*title.values(), bge), meta, fit)
        target = distill.teacher_targets(fit, abstract, supported, work)
        start = time.time()
        for s, seed in enumerate(seeds):
            for mode in MODES:
                values = distill.fit_head(features[fit], labels[fit], features[query], target, mode,
                                          seed + 1000 * fold, device)
                oof[mode][s, held] = values[:len(held)]
                tst[mode][s, fold - 1] = values[len(held):]
        print(f"fold {fold}/5 done in {time.time() - start:.0f}s", flush=True)
    return oof, tst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, test, folds, _, _, _ = prepare_grade_prior_policies()
    oof, tst = train_seeds(train, test, folds, args.seeds, device)
    path = OUTPUT / f"seeds_{args.tag}.npz"
    np.savez_compressed(path, seeds=np.array(args.seeds), train_ids=train.id.to_numpy(dtype=str),
                        test_ids=test.id.to_numpy(dtype=str), folds=folds,
                        **{f"oof_{m}": oof[m] for m in MODES}, **{f"test_{m}": tst[m] for m in MODES})
    (OUTPUT / f"seeds_{args.tag}.json").write_text(json.dumps(dict(
        seeds=args.seeds, device=str(device), torch=torch.__version__,
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        distill_sha256=sha256(Path(distill.__file__).read_bytes()).hexdigest()), indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
