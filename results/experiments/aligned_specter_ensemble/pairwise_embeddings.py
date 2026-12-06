"""Independent local comparison: learn pairwise ranking over frozen title embeddings."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

from build_submission import Policy, TEST_CSV, TRAIN_CSV, load_embeddings, load_specter, priority_for
from ordinal_minilm import frozen_embeddings
from residual_ranker import BASELINE_PATH, FRACTION, summary_for
from src.data.data import load_input

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from train_pairwise_deberta import ranking_loss

OUTPUT = Path(__file__).resolve().parent / "pairwise_embeddings"


def fit_folds(train, test, folds, vectors):
    torch.set_num_threads(3)
    papers = pd.concat([train, test], ignore_index=True)
    venue = torch.from_numpy(pd.factorize(papers.venue, sort=True)[0])
    venue_inputs = nn.functional.one_hot(venue).float()
    year = torch.tensor((papers.year.to_numpy(dtype=float) - 2020) / 5, dtype=torch.float32)
    x = torch.cat([torch.from_numpy(vectors).float() * 8, .5 * venue_inputs, year[:, None] * .3], dim=1)
    y = torch.tensor((train.Label.to_numpy() - 1) / 4, dtype=torch.float32)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    oof = np.full(len(train), np.nan)
    by_fold = []
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        held_out_doi = set(doi.iloc[valid]) - {""}
        fit = torch.from_numpy(np.flatnonzero((folds != fold) & ~doi.isin(held_out_doi).to_numpy()))
        validation = []
        test_predictions = []
        for seed in (42, 123, 456):
            torch.manual_seed(seed + fold * 1000)
            model = nn.Sequential(nn.Linear(x.shape[1], 96), nn.GELU(), nn.Dropout(.2), nn.Linear(96, 1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
            model.train()
            for _ in range(16):
                shuffled = fit[torch.randperm(len(fit))]
                for rows in shuffled.split(64):
                    optimizer.zero_grad(set_to_none=True)
                    loss = ranking_loss(model(x[rows]).squeeze(-1), y[rows], venue[rows])
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.inference_mode():
                validation.append(torch.sigmoid(model(x[valid]).squeeze(-1)).numpy())
                test_predictions.append(torch.sigmoid(model(x[len(train):]).squeeze(-1)).numpy())
        oof[valid] = np.mean(validation, axis=0)
        by_fold.append(np.mean(test_predictions, axis=0))
        print(f"Frozen-embedding pairwise fold {fold}/5 complete", flush=True)
    return oof, np.mean(by_fold, axis=0)


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_train, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    papers = pd.concat([train, test], ignore_index=True)
    vectors = np.concatenate([frozen_embeddings(papers), load_embeddings(papers.id.to_numpy())], axis=1)
    local_oof, local_test = fit_folds(train, test, folds, vectors)
    if not np.isfinite(local_oof).all() or not np.isfinite(local_test).all():
        raise ValueError("Missing or nonfinite local pairwise scores")
    scores = {"title_baseline": raw_train, "local_pairwise": local_oof,
              "title75_localpair25": .75 * raw_train + .25 * local_oof}
    summary, tables = summary_for(train, test, folds, scores)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    for scope, table in tables.items():
        table.to_csv(OUTPUT / f"{scope}_scores.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, **scores}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, "title_baseline": raw_test, "local_pairwise": local_test,
                  "title75_localpair25": .75 * raw_test + .25 * local_test}).to_csv(OUTPUT / "test_scores.csv", index=False)
    prior = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(prior.id, test.id)
    np.testing.assert_array_equal(prior.priority, priority_for(Policy(raw_test, raw_test, FRACTION), test.id.to_numpy()))
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
