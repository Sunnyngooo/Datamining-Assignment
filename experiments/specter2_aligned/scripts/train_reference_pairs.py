"""Train SPECTER2 to score a candidate against similar labeled training papers."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

from build_submission import TEST_CSV, TRAIN_CSV, load_embeddings, load_specter
from fetch_openalex_metadata import doi_keys
from src.data.data import load_input
from src.data.text import normalize_title
from train_class_distribution import GradeModel, grade_loss
from scripts import train_aligned_oof_specter as aligned
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "reference_pairs"
EPOCHS = 2
BATCH = 8
TRAINING_SEED = 42


def anchor_indices(papers, embeddings, fit, labels):
    title = normalize_title(papers.title).to_numpy()
    doi = doi_keys(papers).to_numpy()
    venue = papers.venue.to_numpy()
    similarity = embeddings @ embeddings[fit].T + .05 * (venue[:, None] == venue[fit][None, :])
    invalid = (title[:, None] == title[fit][None, :]) | (
        (doi[:, None] != "") & (doi[:, None] == doi[fit][None, :])
    )
    similarity[invalid] = -np.inf
    groups = (labels[fit] == 1, (labels[fit] >= 2) & (labels[fit] <= 3), labels[fit] >= 4)
    result = []
    for group in groups:
        columns = np.flatnonzero(group)
        best = columns[similarity[:, columns].argmax(axis=1)]
        if not np.isfinite(similarity[np.arange(len(papers)), best]).all():
            raise ValueError("Could not find disjoint training references in all three grade groups")
        result.append(fit[best])
    return np.stack(result, axis=1)


class ComparingSPECTER(GradeModel):
    def __init__(self):
        super().__init__(use_adapter=False, full_encoder=False)
        self.relation = nn.Linear(self.encoder.config.hidden_size, 3)

    def forward(self, **inputs):
        feature = self.encoder(**inputs).last_hidden_state[:, 0]
        return self.head(feature), self.relation(feature)


def input_dataset(papers, labels, anchors, tokenizer):
    separator = tokenizer.sep_token or "[SEP]"
    plain = [f"Title: {' '.join(row.title.split()[:44])} {separator} Venue: {row.venue}; Year: {row.year}"
             for row in papers.itertuples(index=False)]
    anchor_titles = [" ".join(title.split()[:24]) for title in papers.title]
    contexts = []
    for block in anchors.T:
        contexts.extend(f"{query} {separator} Reference grade: {labels[idx]}; Reference: {anchor_titles[idx]}"
                        for query, idx in zip(plain, block, strict=True))
    targets = np.column_stack(((np.tile(labels, 4) - 1) / 4, np.r_[np.full(len(papers), -1), labels[anchors.T.ravel()]]))
    return aligned.PaperDataset(tokenizer, plain + contexts, targets, max_length=128)


def read_scores(model, loader, device):
    scores = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for batch in loader:
            target = batch.pop("targets").to(device)
            logits, relative = model(**{key: value.to(device) for key, value in batch.items()})
            distribution = logits.float().softmax(dim=1)
            comparison = (torch.arange(1, 6, device=device)[None, :] - target[:, 1:]).sign().long() + 1
            relation = relative.float().softmax(dim=1).gather(1, comparison)
            updated = distribution * (.65 + relation)
            mixed = .5 * (distribution + updated / updated.sum(dim=1, keepdim=True))
            scores.append(torch.where(target[:, 1:] > 0, mixed, distribution).cpu().numpy())
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite comparison-model predictions")
    return result


def train_fold(train, test, papers, embeddings, folds, fold, signature, output, tokenizer, device):
    path = output / f"graded_fold{fold}_seed42.npz"
    held = np.flatnonzero(folds == fold)
    doi = doi_keys(train)
    fit = np.flatnonzero((folds != fold) & ~doi.isin(set(doi.iloc[held]) - {""}).to_numpy())
    ids = train.id.iloc[held].to_numpy(dtype=str)
    test_ids = test.id.to_numpy(dtype=str)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["valid_ids"], ids)
            np.testing.assert_array_equal(saved["test_ids"], test_ids)
            if saved["signature"].item() != signature:
                raise ValueError(f"Incompatible checkpoint {path}")
        return
    labels = np.r_[train.Label.to_numpy(dtype=int), np.ones(len(test), dtype=int)]
    references = anchor_indices(papers, embeddings, fit, labels)
    dataset = input_dataset(papers, labels, references, tokenizer)
    aligned._seed_everything(TRAINING_SEED + fold * 1000)
    rng = np.random.default_rng(TRAINING_SEED + fold * 1000)
    model = ComparingSPECTER().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=.01)
    steps = EPOCHS * math.ceil(len(fit) / 16)
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(EPOCHS):
        template = rng.choice(4, size=len(fit), p=(.25, .25, .25, .25))
        rows = fit + len(papers) * template
        loader = aligned._loader(Subset(dataset, rows.tolist()), tokenizer, BATCH, True, device)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        loss_total = torch.zeros((), device=device)
        for ix, batch in enumerate(loader, start=1):
            target = batch.pop("targets").to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, relative = model(**{key: value.to(device) for key, value in batch.items()})
            loss = grade_loss(logits, target[:, 0])
            order = (target[:, 0] * 4 + 1 - target[:, 1]).sign().long() + 1
            contextual = target[:, 1].gt(0)
            contrast = F.cross_entropy(relative.float(), order, reduction="none")
            loss = loss + .35 * (contrast * contextual).sum() / contextual.sum().clamp_min(1)
            accumulation = 1 if ix == len(loader) and ix % 2 == 1 else 2
            scaler.scale(loss / accumulation).backward()
            loss_total += loss.detach() * len(target)
            if ix % 2 == 0 or ix == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, 1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
        loss_mean = float(loss_total) / len(fit)
        if not math.isfinite(loss_mean):
            raise ValueError(f"Nonfinite training loss, fold {fold}")
        print(f"Reference comparisons | fold {fold}/5 epoch {epoch+1}/{EPOCHS} | loss {loss_mean:.5f}", flush=True)
    output_values = {}
    for name, rows in (("valid", held), ("test", np.arange(len(train), len(papers)))):
        all_rows = (rows[None, :] + np.arange(4)[:, None] * len(papers)).ravel()
        loader = aligned._loader(Subset(dataset, all_rows.tolist()), tokenizer, 16, False, device)
        values = read_scores(model, loader, device).reshape(4, len(rows), 5)
        output_values[name] = values[0]
        output_values[name + "_context"] = values[1:].mean(axis=0)
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, signature=signature, valid_ids=ids, test_ids=test_ids, **output_values)
    temporary.replace(path)
    print(f"Saved {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Reference comparison training requires CUDA")
    torch.set_num_threads(2)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    papers = pd.concat((train, test), ignore_index=True)
    folds, _, _ = load_specter(train, test)
    embeddings = load_embeddings(papers.id.to_numpy())
    tokenizer = AutoTokenizer.from_pretrained(aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, local_files_only=True)
    config = dict(model=aligned.MODEL_NAME, revision=aligned.MODEL_REVISION, training_seed=TRAINING_SEED, batch=BATCH,
                  epochs=EPOCHS, reference_groups=["1", "2-3", "4-5"], ref_encoder="cached BGE titles",
                  input_sha256=[aligned._sha256(path) for path in (TRAIN_CSV, TEST_CSV)],
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    output = OUTPUT / "graded_results"
    output.mkdir(parents=True, exist_ok=True)
    signature = json.dumps(config, sort_keys=True)
    for fold in args.folds:
        train_fold(train, test, papers, embeddings, folds, fold, signature, output, tokenizer, torch.device("cuda"))


if __name__ == "__main__":
    main()
