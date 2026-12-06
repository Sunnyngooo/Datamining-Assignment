"""Fine-tune SPECTER2 solely to detect worthwhile papers (Label > 1)."""

import argparse
from functools import partial
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import transformers.utils.import_utils as optional

optional._torchvision_available = False
optional._librosa_available = False
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import train_aligned_oof_specter as aligned

EPOCHS = 3
BATCH = 16
TRAINABLE_LAYERS = 2


class CoverageHead(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        for layer in encoder.encoder.layer[-TRAINABLE_LAYERS:]:
            layer.requires_grad_(True)
        self.classifier = nn.Sequential(nn.Dropout(.1), nn.Linear(encoder.config.hidden_size, 1))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.encoder.embeddings.eval()
            for layer in self.encoder.encoder.layer[:-TRAINABLE_LAYERS]:
                layer.eval()
        return self

    def forward(self, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state[:, 0]
        return self.classifier(hidden).squeeze(-1)


def loader(dataset, rows, tokenizer, device, shuffle=False):
    return DataLoader(Subset(dataset, rows.tolist()), batch_size=BATCH, shuffle=shuffle, num_workers=0,
                      pin_memory=device.type == "cuda", collate_fn=partial(aligned._collate_batch, tokenizer))


def binary_loss(logits, targets):
    return nn.functional.binary_cross_entropy_with_logits(logits.float(), targets[:, 1])


def to_device(batch, device):
    targets = batch.pop("targets").to(device, non_blocking=True)
    inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    return inputs, targets


def predict(model, batches, device):
    model.eval()
    values = []
    with torch.inference_mode():
        for batch in batches:
            inputs, _ = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs)
            values.append(logits.float().sigmoid().cpu().numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite coverage predictions")
    return result


def fit_fold(train, test, fold_ids, fold, dataset, tokenizer, output, device):
    valid = np.flatnonzero(fold_ids == fold)
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    held_doi = set(doi.iloc[valid]) - {""}
    fit = np.flatnonzero((fold_ids != fold) & ~doi.isin(held_doi).to_numpy())
    valid_ids = train.id.iloc[valid].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    path = output / f"coverage_fold{fold}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["valid_ids"], valid_ids)
            np.testing.assert_array_equal(data["test_ids"], test_ids)
            for key, size in (("valid", len(valid)), ("test", len(test))):
                p = data[key]
                if p.shape != (size,) or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
                    raise ValueError(f"Invalid saved data: {path}")
        print(f"Reusing fold {fold}", flush=True)
        return
    aligned._seed_everything(42 + fold * 1000)
    encoder = AutoModel.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, local_files_only=True)
    model = CoverageHead(encoder).to(device)
    batches = loader(dataset, fit, tokenizer, device, shuffle=True)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=.01)
    steps = EPOCHS * len(batches)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(.1 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"Coverage fold {fold}/5 | train {len(fit)} | OOF {len(valid)}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        aggregate = torch.zeros((), device=device)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            inputs, targets = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs)
            loss = binary_loss(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, 1.)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
            aggregate += loss.detach() * len(targets)
        mean_loss = float(aggregate) / len(fit)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Nonfinite loss on coverage fold {fold}")
        print(f"Coverage fold {fold}, epoch {epoch}/{EPOCHS}: BCE {mean_loss:.5f}", flush=True)
    testing = np.arange(len(train), len(train) + len(test))
    valid_p = predict(model, loader(dataset, valid, tokenizer, device), device)
    test_p = predict(model, loader(dataset, testing, tokenizer, device), device)
    temp = path.with_suffix(".part")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, valid_ids=valid_ids, test_ids=test_ids, valid=valid_p, test=test_p)
    temp.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds) or not set(args.folds) <= set(range(1, 6)):
        parser.error("Expected unique folds from 1 to 5")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("Enable GPU runtime for full encoder training")
    torch.set_num_threads(2 if device.type == "cuda" else 6)
    root = args.project
    train, test, folds, _, _ = aligned._load_inputs(root / "data/train.csv", root / "data/Test.csv",
        root / "data/abstract_matches.csv", root / "references/bge_oof_folds.csv")
    papers = pd.concat([train, test], ignore_index=True)
    tokenizer = AutoTokenizer.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, local_files_only=True)
    texts = [aligned._paper_text(row, tokenizer.sep_token or "[SEP]") for _, row in papers.iterrows()]
    targets = np.zeros((len(papers), 2), dtype=np.float32)
    targets[:len(train), 1] = train.Label.gt(1).to_numpy()
    data = aligned.PaperDataset(tokenizer, texts, targets, aligned.MAX_LENGTH_TITLE)
    args.output.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        fit_fold(train, test, folds, fold, data, tokenizer, args.output, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
