"""Train BERT cumulative-label heads on the cached aligned SPECTER2 folds."""

import argparse
from pathlib import Path
import math
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Subset
import transformers.utils.import_utils as optional

optional._torchvision_available = False
optional._librosa_available = False
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import train_aligned_oof_specter as base


class OrdinalSpecter(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(encoder.config.hidden_size, 4)

    def forward(self, **inputs):
        hidden = self.encoder(**inputs).last_hidden_state[:, 0, :]
        return self.head(self.dropout(hidden))


def ordinal_targets(targets):
    labels = (targets[:, :1] * 4 + 1).round().long()
    return (labels > torch.arange(1, 5, device=targets.device)).float()


def ordinal_loss(logits, targets):
    return nn.functional.binary_cross_entropy_with_logits(logits.float(), ordinal_targets(targets))


def use_bf16():
    return torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()


def predict(model, loader, device):
    model.eval()
    scores = []
    dtype = torch.bfloat16 if use_bf16() else torch.float16
    with torch.inference_mode():
        for batch in loader:
            batch.pop("targets")
            values = {key: tensor.to(device) for key, tensor in batch.items()}
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**values)
            scores.append(torch.sigmoid(logits.float()).mean(dim=1).cpu().numpy())
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite ordinal predictions")
    return result


def train_fold(dataset, tokenizer, train, test, folds, fold, output, device):
    fit = np.flatnonzero(folds != fold)
    valid = np.flatnonzero(folds == fold)
    test_rows = np.arange(len(train), len(train) + len(test))
    seed = base.SEED + fold * 1000
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader = base._loader(Subset(dataset, fit.tolist()), tokenizer, base.BATCH_SIZE, True, device)
    valid_loader = base._loader(Subset(dataset, valid.tolist()), tokenizer, base.EVAL_BATCH_SIZE, False, device)
    test_loader = base._loader(Subset(dataset, test_rows.tolist()), tokenizer, base.EVAL_BATCH_SIZE, False, device)

    encoder = AutoModel.from_pretrained(base.MODEL_NAME, revision=base.MODEL_REVISION, local_files_only=True)
    encoder.gradient_checkpointing_enable()
    encoder.config.use_cache = False
    model = OrdinalSpecter(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=base.WEIGHT_DECAY)
    accum = base.GRADIENT_ACCUMULATION_STEPS
    steps = math.ceil(len(loader) / accum) * base.EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(.1 * steps)), steps)
    bf16 = use_bf16()
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)

    for epoch in range(1, base.EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for step, batch in enumerate(loader):
            targets = batch.pop("targets").to(device)
            values = {key: tensor.to(device) for key, tensor in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16):
                logits = model(**values)
            loss = ordinal_loss(logits, targets)
            window = min(accum, len(loader) - step // accum * accum)
            scaler.scale(loss / window).backward()
            loss_sum += loss.detach() * len(targets)
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 250 == 0:
                print(f"fold {fold} epoch {epoch} batch {step + 1}/{len(loader)}", flush=True)
        mean_loss = float(loss_sum) / len(fit)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Nonfinite loss on fold {fold}")
        print(f"fold {fold} epoch {epoch}/{base.EPOCHS} loss {mean_loss:.5f}", flush=True)

    oof_scores = predict(model, valid_loader, device)
    test_scores = predict(model, test_loader, device)
    target = output / f"ordinal_fold{fold}.npz"
    partial = target.with_suffix(".part")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, valid_ids=train.id.iloc[valid].to_numpy(dtype=str),
                            test_ids=test.id.to_numpy(dtype=str), valid=oof_scores, test=test_scores)
    partial.replace(target)
    print(f"fold {fold} saved: {target}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU accelerator before training")
    if not set(args.folds) <= set(range(1, 6)):
        parser.error("folds must be between 1 and 5")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    train, test, folds, _, _ = base._load_inputs(
        args.project / "data/train.csv", args.project / "data/Test.csv",
        args.project / "data/abstract_matches.csv", args.project / "references/bge_oof_folds.csv",
    )
    tokenizer = AutoTokenizer.from_pretrained(base.MODEL_NAME, revision=base.MODEL_REVISION, local_files_only=True)
    papers = pd.concat([train, test], ignore_index=True)
    texts = [base._paper_text(row, tokenizer.sep_token or "[SEP]") for _, row in papers.iterrows()]
    targets = np.zeros((len(papers), 2), dtype=np.float32)
    targets[:len(train), 0] = (train.Label - 1) / 4
    targets[:len(train), 1] = train.Label > 1
    dataset = base.PaperDataset(tokenizer, texts, targets, base.MAX_LENGTH_TITLE)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Training ordinal folds {args.folds} on {torch.cuda.get_device_name(0)}", flush=True)
    for fold in args.folds:
        train_fold(dataset, tokenizer, train, test, folds, fold, args.output, device)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
