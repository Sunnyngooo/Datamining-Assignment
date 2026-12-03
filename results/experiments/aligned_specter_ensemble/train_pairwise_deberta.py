"""Train a distinct encoder with a pairwise ranking loss on the aligned folds."""

import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import math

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

MODEL_NAME = "microsoft/deberta-v3-small"
MODEL_REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
EPOCHS = 3
BATCH = 16
MAX_TOKENS = 96
TRAINABLE_LAYERS = 2
SEED = 42


class Papers(Dataset):
    def __init__(self, tokenizer, papers, labels, venues):
        sep = tokenizer.sep_token or "[SEP]"
        texts = [f"Title: {row.title} {sep} Venue: {row.venue}; Year: {row.year}"
                 for row in papers.itertuples(index=False)]
        self.tokens = tokenizer(texts, truncation=True, max_length=MAX_TOKENS, padding=False)
        self.labels = labels
        self.venues = venues

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {key: values[index] for key, values in self.tokens.items()}, self.labels[index], self.venues[index]


def collate(rows, tokenizer):
    features, labels, venue = zip(*rows)
    encoded = tokenizer.pad(list(features), pad_to_multiple_of=8, return_tensors="pt")
    return encoded, torch.tensor(labels, dtype=torch.float32), torch.tensor(venue, dtype=torch.long)


class PairwiseRanker(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for layer in encoder.encoder.layer[-TRAINABLE_LAYERS:]:
            layer.requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(encoder.config.hidden_size, 1))

    def forward(self, **batch):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.head(pooled).squeeze(-1)


def ranking_loss(logits, gain, venue):
    logits = logits.float()
    pointwise = nn.functional.binary_cross_entropy_with_logits(logits, gain)
    label_delta = gain[:, None] - gain[None, :]
    prediction_delta = logits[:, None] - logits[None, :]
    same_venue = venue[:, None].eq(venue[None, :]).float()
    # Only high-label/low-label pairs enter once. Same-venue pairs get twice the weight.
    pair_weights = label_delta.clamp_min(0) * (1 + same_venue)
    pairwise = (nn.functional.softplus(-prediction_delta) * pair_weights).sum() / pair_weights.sum().clamp_min(1e-8)
    return pointwise + .25 * pairwise


def make_loader(tokenizer, papers, rows, device, shuffle=False):
    return DataLoader(Subset(papers, rows.tolist()), batch_size=BATCH, shuffle=shuffle,
                      num_workers=0, pin_memory=device.type == "cuda",
                      collate_fn=partial(collate, tokenizer=tokenizer))


def amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def predict(model, loader, device):
    model.eval()
    output = []
    with torch.inference_mode():
        for data, _, _ in loader:
            values = {key: tensor.to(device, non_blocking=True) for key, tensor in data.items()}
            with amp(device):
                logits = model(**values)
            output.append(torch.sigmoid(logits.float()).cpu().numpy())
    scores = np.concatenate(output)
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite inference scores")
    return scores


def train_fold(fold, train, test, folds, dataset, tokenizer, device, output):
    valid = np.flatnonzero(folds == fold)
    titles = aligned.normalize_title(train.title)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    held_out_doi = set(doi.iloc[valid]) - {""}
    fit = np.flatnonzero((folds != fold) & ~doi.isin(held_out_doi).to_numpy())
    if (set(titles.iloc[fit]) & set(titles.iloc[valid])) - {""}:
        raise ValueError(f"Nonblank title crosses fold {fold}")
    valid_ids = train.id.iloc[valid].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    path = output / f"pairwise_fold{fold}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["valid_ids"], valid_ids)
            np.testing.assert_array_equal(data["test_ids"], test_ids)
            if str(data["revision"].item()) != MODEL_REVISION or not all(
                len(data[key]) == count and np.isfinite(data[key]).all()
                for key, count in [("valid", len(valid_ids)), ("test", len(test_ids))]
            ):
                raise ValueError(f"Invalid cached fold output: {path}")
        print(f"Reusing completed fold {fold}", flush=True)
        return

    torch.manual_seed(SEED + fold * 1000)
    encoder = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True)
    model = PairwiseRanker(encoder).to(device)
    loader = make_loader(tokenizer, dataset, fit, device, shuffle=True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-5, weight_decay=.01)
    steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(.10 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"Pairwise fold {fold}/5 | train {len(fit)} | OOF {len(valid)} | {len(loader)} batches per epoch", flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Avoid injecting dropout noise in the frozen encoder prefix.
        model.encoder.embeddings.eval()
        for layer in model.encoder.encoder.layer[:-TRAINABLE_LAYERS]:
            layer.eval()
        total = torch.zeros((), device=device)
        for step, (data, targets, venues) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            values = {key: tensor.to(device, non_blocking=True) for key, tensor in data.items()}
            targets, venues = targets.to(device), venues.to(device)
            with amp(device):
                logits = model(**values)
            loss = ranking_loss(logits, targets, venues)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
            total += loss.detach() * len(targets)
            if step % 80 == 0:
                print(f"fold {fold} epoch {epoch} batch {step}/{len(loader)}", flush=True)
        mean_loss = float(total) / len(fit)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Nonfinite training loss in fold {fold}")
        print(f"fold {fold} epoch {epoch}/{EPOCHS}: loss {mean_loss:.5f}", flush=True)

    test_rows = np.arange(len(train), len(train) + len(test))
    validation = predict(model, make_loader(tokenizer, dataset, valid, device), device)
    test_gain = predict(model, make_loader(tokenizer, dataset, test_rows, device), device)
    partial_path = path.with_suffix(".part")
    with partial_path.open("wb") as file:
        np.savez_compressed(file, revision=MODEL_REVISION, valid_ids=valid_ids,
                            test_ids=test_ids, valid=validation, test=test_gain)
    partial_path.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds) or not set(args.folds) <= set(range(1, 6)):
        parser.error("Expected distinct fold numbers between 1 and 5")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU runtime before training")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    project = args.project
    train, test, folds, _, _ = aligned._load_inputs(project / "data/train.csv", project / "data/Test.csv",
        project / "data/abstract_matches.csv", project / "references/bge_oof_folds.csv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=False, local_files_only=True)
    papers = pd.concat([train, test], ignore_index=True)
    labels = np.zeros(len(papers), dtype=np.float32)
    labels[:len(train)] = (train.Label.to_numpy() - 1) / 4
    venue_codes = pd.factorize(papers.venue, sort=True)[0]
    dataset = Papers(tokenizer, papers, labels, venue_codes)
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        train_fold(fold, train, test, folds, dataset, tokenizer, device, args.output)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
