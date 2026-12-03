"""Fit paired SPECTER2 heads with and without test-venue importance weights."""

import argparse
from functools import partial
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import transformers.utils.import_utils as optional

optional._torchvision_available = False
optional._librosa_available = False
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import train_aligned_oof_specter as aligned

EPOCHS = 3
BATCH_SIZE = 16
TRAINABLE_LAYERS = 2
LOSS_WEIGHT = .20
LEARNING_RATE = 3e-5
MODES = ("unweighted", "venue_weighted")


def importance_weights(fit_venues, test_venues):
    fit_share = fit_venues.value_counts(normalize=True)
    test_share = test_venues.value_counts(normalize=True)
    ratio = test_share.reindex(fit_share.index, fill_value=0) / fit_share
    scale = np.sqrt(ratio).clip(.25, 2.0)
    per_row = fit_venues.map(scale).to_numpy(dtype=np.float32)
    return per_row / per_row.mean()


class WeightedDataset(Dataset):
    def __init__(self, paper_dataset, weights):
        self.paper_dataset = paper_dataset
        self.weights = weights

    def __len__(self):
        return len(self.paper_dataset)

    def __getitem__(self, index):
        return self.paper_dataset[index], self.weights[index]


def collate(rows, tokenizer):
    features, weights = zip(*rows)
    batch = aligned._collate_batch(tokenizer, list(features))
    return batch, torch.tensor(weights, dtype=torch.float32)


def loader(dataset, rows, tokenizer, device, shuffle=False):
    return DataLoader(Subset(dataset, rows.tolist()), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=device.type == "cuda", collate_fn=partial(collate, tokenizer=tokenizer))


class TwoHeadRanker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for layer in encoder.encoder.layer[-TRAINABLE_LAYERS:]:
            layer.requires_grad_(True)
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(encoder.config.hidden_size, 2)

    def forward(self, **batch):
        hidden = self.encoder(**batch).last_hidden_state[:, 0]
        return self.head(self.dropout(hidden))


def weighted_loss(logits, targets, weights):
    logits = logits.float()
    gain_error = (logits[:, 0] - targets[:, 0]).square()
    worthwhile_error = nn.functional.binary_cross_entropy_with_logits(logits[:, 1], targets[:, 1], reduction="none")
    return ((gain_error + LOSS_WEIGHT * worthwhile_error) * weights).mean()


def predict(model, batches, device):
    model.eval()
    parts = []
    with torch.inference_mode():
        for batch, _ in batches:
            batch.pop("targets")
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**batch)
            parts.append(torch.stack([logits[:, 0].float(), logits[:, 1].float().sigmoid()], dim=1).cpu().numpy())
    scores = np.concatenate(parts)
    if not np.isfinite(scores).all():
        raise RuntimeError("Inference returned nonfinite scores")
    return scores


def train_one(train, test, folds, fold, mode, dataset, tokenizer, device, output):
    held = np.flatnonzero(folds == fold)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    held_doi = set(doi.iloc[held]) - {""}
    fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
    weights = np.ones(len(dataset), dtype=np.float32)
    if mode == "venue_weighted":
        weights[fit] = importance_weights(train.venue.iloc[fit], test.venue)
    valid_ids = train.id.iloc[held].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    path = output / f"venue_{mode}_fold{fold}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["valid_ids"], valid_ids)
            np.testing.assert_array_equal(old["test_ids"], test_ids)
            for key, count in (("valid", len(valid_ids)), ("test", len(test_ids))):
                if old[key].shape != (count, 2) or not np.isfinite(old[key]).all():
                    raise ValueError(f"Invalid saved predictions: {path}")
        print(f"Reusing {path.name}", flush=True)
        return
    # Match head initialization and example order between the two weighting modes.
    seed = 42 + 1000 * fold
    aligned._seed_everything(seed)
    wrapped = WeightedDataset(dataset, weights)
    fit_loader = loader(wrapped, fit, tokenizer, device, shuffle=True)
    encoder = AutoModel.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, local_files_only=True)
    model = TwoHeadRanker(encoder).to(device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=.01)
    steps = len(fit_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(.1 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda")
    print(f"{mode} fold {fold}/5, {len(fit)} fit papers, weight range {weights[fit].min():.3f}–{weights[fit].max():.3f}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        model.encoder.embeddings.eval()
        for layer in model.encoder.encoder.layer[:-TRAINABLE_LAYERS]:
            layer.eval()
        total = torch.zeros((), device=device)
        for batch, sample_weight in fit_loader:
            optimizer.zero_grad(set_to_none=True)
            targets = batch.pop("targets").to(device, non_blocking=True)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs)
            loss = weighted_loss(logits, targets, sample_weight.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, 1.)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
            total += loss.detach() * len(targets)
        mean_loss = float(total) / len(fit)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Nonfinite loss for {mode} fold {fold}")
        print(f"{mode} fold {fold}, epoch {epoch}/{EPOCHS}, loss {mean_loss:.5f}", flush=True)

    test_rows = np.arange(len(train), len(train) + len(test))
    valid_scores = predict(model, loader(wrapped, held, tokenizer, device), device)
    test_scores = predict(model, loader(wrapped, test_rows, tokenizer, device), device)
    partial_path = path.with_suffix(".part")
    with partial_path.open("wb") as handle:
        np.savez_compressed(handle, valid_ids=valid_ids, test_ids=test_ids, valid=valid_scores, test=test_scores)
    partial_path.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds) or not set(args.folds) <= set(range(1, 6)):
        parser.error("Folds must be distinct integers from 1 to 5")
    if not torch.cuda.is_available():
        raise RuntimeError("The paired training run requires a GPU")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    project = args.project
    train, test, folds, _, _ = aligned._load_inputs(project / "data/train.csv", project / "data/Test.csv",
        project / "data/abstract_matches.csv", project / "references/bge_oof_folds.csv")
    tokenizer = AutoTokenizer.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, local_files_only=True)
    papers = pd.concat([train, test], ignore_index=True)
    labels = np.zeros((len(papers), 2), dtype=np.float32)
    labels[:len(train), 0] = (train.Label.to_numpy() - 1) / 4
    labels[:len(train), 1] = train.Label.to_numpy() > 1
    texts = [aligned._paper_text(row, tokenizer.sep_token or "[SEP]") for _, row in papers.iterrows()]
    dataset = aligned.PaperDataset(tokenizer, texts, labels, aligned.MAX_LENGTH_TITLE)
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        for mode in MODES:
            train_one(train, test, folds, fold, mode, dataset, tokenizer, device, args.output)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
