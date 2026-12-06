"""Compare DOI-free, within-venue SPECTER2 Hybrid improvements on fixed folds."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Subset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments.specter2_aligned.scripts.train_aligned_oof_specter import (
    LEARNING_RATE, MAX_LENGTH_TITLE, MODEL_NAME, MODEL_REVISION, WEIGHT_DECAY,
    PaperDataset, _loader, _load_inputs, _paper_text, _seed_everything, _sha256,
)
from experiments.specter2_aligned.scripts.train_aligned_oof_specter_hybrid import HybridTwoHead, RANK_LOSS_WEIGHT, RANK_SCALE, paper_text

MODES = {"control": (True, False, 1.), "within_venue": (False, True, 1.),
         "within_venue_iclp35": (False, True, .35)}
SEED, EPOCHS, BATCH, ACCUMULATION = 42, 3, 8, 2


def hybrid_loss(gain, worthwhile, targets, venues, weights, within_venue):
    gain, worthwhile = gain.float(), worthwhile.float()
    point = (gain - targets[:, 0]).square()
    point += .2 * nn.functional.binary_cross_entropy_with_logits(worthwhile, targets[:, 1], reduction="none")
    gap = targets[:, 0, None] - targets[None, :, 0]
    pair_weight = gap.clamp_min(0) * (weights[:, None] * weights[None, :]).sqrt()
    if within_venue:
        pair_weight = pair_weight * venues[:, None].eq(venues[None, :])
    pair_loss = nn.functional.softplus(-RANK_SCALE * (gain[:, None] - gain[None, :]))
    rank = (pair_weight * pair_loss).sum() / pair_weight.sum().clamp_min(1e-8)
    return (point * weights).sum() / weights.sum() + RANK_LOSS_WEIGHT * rank


def predict(model, batches):
    model.eval()
    parts = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch in batches:
            batch.pop("targets")
            batch.pop("group_ids", None)
            gain, worthwhile = model(**{key: value.cuda(non_blocking=True) for key, value in batch.items()})
            parts.append(torch.stack((gain.float(), worthwhile.float().sigmoid()), dim=1).cpu().numpy())
    scores = np.concatenate(parts)
    if not np.isfinite(scores).all():
        raise ValueError("Hybrid predictions contain nonfinite values")
    return scores


class GroupedPapers(PaperDataset):
    def __init__(self, tokenizer, texts, targets, groups):
        super().__init__(tokenizer, texts, targets, MAX_LENGTH_TITLE)
        self.groups = groups

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["group_ids"] = int(self.groups[index])
        return item


def fit_mode(train, test, folds, fold, mode, dataset, tokenizer, output, run_signature, epochs):
    path = output / f"{mode}_fold{fold}.npz"
    valid = np.flatnonzero(folds == fold)
    valid_ids = train.id.iloc[valid].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != run_signature:
                raise ValueError(f"Training signature changed for {path}")
            np.testing.assert_array_equal(saved["valid_ids"], valid_ids)
            np.testing.assert_array_equal(saved["test_ids"], test_ids)
        print(f"Reused {path.name}", flush=True)
        return
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    rows = np.flatnonzero((folds != fold) & ~doi.isin(set(doi.iloc[valid]) - {""}).to_numpy())
    _, intra, iclp = MODES[mode]
    iclp_group = int(dataset.groups[np.flatnonzero(train.venue.eq("iclp"))[0]])
    device = torch.device("cuda")
    _seed_everything(SEED + fold * 1000)
    encoder = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True)
    model = HybridTwoHead(encoder).to(device)
    encoder.gradient_checkpointing_disable()
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    batches = _loader(Subset(dataset, rows.tolist()), tokenizer, BATCH, True, device)
    steps = math.ceil(len(batches) / ACCUMULATION) * epochs
    schedule = get_linear_schedule_with_warmup(opt, max(1, round(.1 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda")
    print(f"Fitting {mode} fold {fold}/5 | {len(rows)} fit papers", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for i, batch in enumerate(batches):
            target = batch.pop("targets").to(device, non_blocking=True)
            group = batch.pop("group_ids").to(device, non_blocking=True)
            weights = torch.where(group == iclp_group, iclp, 1.)
            with torch.autocast("cuda", dtype=torch.float16):
                gain, worthwhile = model(**{key: value.to(device, non_blocking=True) for key, value in batch.items()})
            loss = hybrid_loss(gain, worthwhile, target, group, weights, intra)
            window = min(ACCUMULATION, len(batches) - i // ACCUMULATION * ACCUMULATION)
            scaler.scale(loss / window).backward()
            total += loss.detach() * len(target)
            if (i + 1) % ACCUMULATION == 0 or i + 1 == len(batches):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                opt.zero_grad(set_to_none=True)
        mean_loss = float(total) / len(rows)
        if not math.isfinite(mean_loss):
            raise ValueError(f"Nonfinite loss for {mode} fold {fold}")
        print(f"{mode} fold {fold} epoch {epoch}/{epochs} | loss {mean_loss:.5f}", flush=True)
    valid_batches = _loader(Subset(dataset, valid.tolist()), tokenizer, BATCH, False, device)
    test_batches = _loader(Subset(dataset, range(len(train), len(dataset))), tokenizer, BATCH, False, device)
    partial = path.with_suffix(".part")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, valid_ids=valid_ids, test_ids=test_ids, signature=run_signature,
                            valid=predict(model, valid_batches), test=predict(model, test_batches))
    partial.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if not set(args.folds) <= set(range(1, 6)) or len(set(args.folds)) != len(args.folds) or args.epochs < 1:
        parser.error("Expected unique fold indices and at least one epoch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.set_num_threads(2)
    project = args.project
    train, test, folds, _, _ = _load_inputs(project / "data/train.csv", project / "data/Test.csv",
        project / "data/abstract_matches.csv", project / "references/bge_oof_folds.csv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True)
    papers = pd.concat((train, test), ignore_index=True)
    labels = train.Label.to_numpy()
    targets = np.zeros((len(papers), 2), dtype=np.float32)
    targets[:len(train)] = np.column_stack(((labels - 1) / 4, labels > 1))
    groups = pd.factorize(papers.venue, sort=True)[0]
    datasets = {}
    for doi, builder in ((True, paper_text), (False, _paper_text)):
        texts = [builder(row, tokenizer.sep_token or "[SEP]") for _, row in papers.iterrows()]
        datasets[doi] = GroupedPapers(tokenizer, texts, targets, groups)
    args.output.mkdir(parents=True, exist_ok=True)
    signature = json.dumps({"model": MODEL_NAME, "revision": MODEL_REVISION, "epochs": args.epochs,
                            "batch": BATCH, "seed": SEED, "source": _sha256(Path(__file__)),
                            "train": _sha256(project / "data/train.csv"), "test": _sha256(project / "data/Test.csv")},
                           sort_keys=True)
    for mode in args.modes:
        for fold in args.folds:
            fit_mode(train, test, folds, fold, mode, datasets[MODES[mode][0]], tokenizer, args.output, signature, args.epochs)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
