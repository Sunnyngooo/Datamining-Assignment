"""Paired SPECTER2 evaluation with train-only abstract targets and held-out years."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import transformers.utils.import_utils as optional

optional._torchvision_available = False
optional._librosa_available = False
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.metrics import compute_competition_score

MODEL = "allenai/specter2_base"
REVISION = "3447645e1def9117997203454fa4495937bfbd83"
YEAR_BLOCKS = ((2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026))
EPOCHS = 3
BATCH = 16
ABSTRACT_DIM = 48
MODES = {"title_control": 0., "abstract_teacher": .45}
COHORT_MODES = {"title_control": 0., "cohort_weighted": 0.}
COHORT_PRIOR_ROWS = 20
COHORT_STRENGTH = 2.
COHORT_LIMITS = (2 / 3, 1.5)
MIXUP_PRIMARY = .75
MIXUP_LOSS_WEIGHT = .25
FRACTION = 358 / 596
SEED = 42


def load_input_bundle(path, include_abstract=True):
    with np.load(path, allow_pickle=False) as bundle:
        columns = {key: bundle[key] for key in ("id", "title", "year", "venue", "title_key", "doi_key", "label")}
        frame = pd.DataFrame(columns)
        vectors = bundle["abstract"].astype(np.float32) if include_abstract else None
        verified = bundle["verified"].astype(bool) if include_abstract else np.zeros(len(frame), dtype=bool)
    if not frame.id.is_unique or not frame.label.isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid labeled training input")
    if include_abstract and (len(verified) != len(frame) or len(vectors) != len(frame) or not np.isfinite(vectors).all()):
        raise ValueError("Invalid abstract embeddings")
    years = np.zeros(len(frame), dtype=int)
    for start, end in YEAR_BLOCKS:
        years += frame.year.between(start, end).to_numpy()
    if not np.all(years == 1):
        raise ValueError("Each labeled paper must belong to exactly one year block")
    return frame, vectors, verified


def fold_rows(frame, start, end):
    held = frame.year.between(start, end)
    duplicated = frame.title_key.isin(set(frame.loc[held, "title_key"]) - {""})
    duplicated |= frame.doi_key.isin(set(frame.loc[held, "doi_key"]) - {""})
    return np.flatnonzero(~held & ~duplicated), np.flatnonzero(held)


class TitleWithTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL, revision=REVISION)
        self.encoder.requires_grad_(False)
        self.encoder.encoder.layer[-4:].requires_grad_(True)
        self.grades = nn.Sequential(nn.Dropout(.1), nn.Linear(self.encoder.config.hidden_size, 5))
        self.abstract = nn.Linear(self.encoder.config.hidden_size, ABSTRACT_DIM)

    def representation(self, **tokens):
        return self.encoder(**tokens).last_hidden_state[:, 0]

    def forward(self, **tokens):
        hidden = self.representation(**tokens)
        return self.grades(hidden), self.abstract(hidden)


def grade_loss(logits, labels, per_paper=False):
    outputs = logits.float()
    cumulative = 1 - outputs.softmax(1).cumsum(1)[:, :-1]
    thresholds = labels[:, None].gt(torch.arange(4, device=labels.device)).float()
    if per_paper:
        ordinal = F.binary_cross_entropy(cumulative.clamp(1e-6, 1-1e-6), thresholds, reduction="none").mean(1)
        return F.cross_entropy(outputs, labels, reduction="none") + .35 * ordinal
    return F.cross_entropy(outputs, labels) + .35 * F.binary_cross_entropy(cumulative.clamp(1e-6, 1-1e-6), thresholds)


def make_batches(tokenizer, encoded, rows, seed, batch_size, shuffle):
    def collate(indices):
        features = [{key: value[i] for key, value in encoded.items()} for i in indices]
        tokens = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        return torch.as_tensor(indices), tokens

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(rows.tolist(), batch_size=batch_size, shuffle=shuffle, generator=generator, collate_fn=collate)


def cohort_weights(loss_by_group, count):
    overall = loss_by_group.sum() / count.sum()
    group_mean = (loss_by_group + COHORT_PRIOR_ROWS * overall) / (count + COHORT_PRIOR_ROWS)
    multiplier = torch.exp(COHORT_STRENGTH * (group_mean - overall))
    return multiplier.clamp(*COHORT_LIMITS)


def venue_mixup(hidden, venues):
    eligible = venues[:, None].eq(venues[None, :])
    eligible.fill_diagonal_(False)
    with torch.no_grad():
        normalized = F.normalize(hidden.detach().float())
        similarity = (normalized @ normalized.T).float().masked_fill(~eligible, -torch.inf)
        partner = similarity.argmax(1)
    return torch.lerp(hidden, hidden[partner], 1 - MIXUP_PRIMARY), partner, eligible.any(1)


def train_pair(tokenizer, encoded, labels, fit, held, target, verified, seed, *, weight, epochs, device,
               cohorts=None, adapt_cohorts=False, mix_venues=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = TitleWithTeacher().to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    loader = make_batches(tokenizer, encoded, fit, seed, BATCH, True)
    optimizer = torch.optim.AdamW(trainable, lr=2e-5, weight_decay=.01)
    steps = len(loader) * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    mixed = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    label_tensor = torch.as_tensor(labels, device=device)
    teacher_tensor = torch.as_tensor(target, device=device)
    mask = torch.as_tensor(verified, dtype=torch.float32, device=device)
    if mix_venues is not None:
        venue_ids = torch.as_tensor(mix_venues, dtype=torch.long, device=device)
    if cohorts is not None:
        group_ids = torch.as_tensor(cohorts, dtype=torch.long, device=device)
        counts = torch.bincount(group_ids[fit], minlength=int(group_ids.max()) + 1).float()
        multipliers = torch.ones_like(counts)
    losses = []
    weight_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        if cohorts is not None:
            totals_by_group = torch.zeros_like(counts)
            weight_history.append(multipliers.detach().cpu().numpy().copy())
        for rows, tokens in loader:
            rows = rows.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed):
                if mix_venues is None:
                    logits, abstract = model(**tokens.to(device))
                else:
                    hidden = model.representation(**tokens.to(device))
                    logits = model.grades(hidden)
                    mixed_hidden, partner, eligible = venue_mixup(hidden, venue_ids[rows])
                    mixed_logits = model.grades(mixed_hidden)
            if mix_venues is not None:
                labels_batch = label_tensor[rows]
                paper_loss = grade_loss(logits, labels_batch, per_paper=True)
                mixed_loss = (MIXUP_PRIMARY * grade_loss(mixed_logits, labels_batch, per_paper=True)
                              + (1 - MIXUP_PRIMARY) * grade_loss(mixed_logits, labels_batch[partner], per_paper=True))
                loss = (paper_loss + MIXUP_LOSS_WEIGHT * eligible * (mixed_loss - paper_loss)).mean()
            elif cohorts is None:
                loss = grade_loss(logits, label_tensor[rows])
            else:
                paper_loss = grade_loss(logits, label_tensor[rows], per_paper=True)
                batch_groups = group_ids[rows]
                weights = multipliers[batch_groups]
                loss = (weights * paper_loss).sum() / weights.sum()
                totals_by_group.index_add_(0, batch_groups, paper_loss.detach())
            if weight:
                error = (abstract.float() - teacher_tensor[rows]).square().mean(1)
                loss = loss + weight * (error * mask[rows]).sum() / mask[rows].sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, 1.)
            was = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= was:
                schedule.step()
            total += loss.detach() * len(rows)
        value = float(total) / len(fit)
        if not np.isfinite(value):
            raise RuntimeError("Training produced a nonfinite loss")
        losses.append(value)
        print(f"Epoch {epoch}/{epochs} | train loss {value:.5f}", flush=True)
        if adapt_cohorts:
            estimate = cohort_weights(totals_by_group, counts)
            multipliers = .5 * multipliers + .5 * estimate

    model.eval()
    chunks = []
    with torch.inference_mode():
        for _, tokens in make_batches(tokenizer, encoded, held, seed, BATCH * 2, False):
            with torch.autocast(device.type, dtype=torch.float16, enabled=mixed):
                logits, _ = model(**tokens.to(device))
            chunks.append(logits.float().softmax(1).cpu().numpy())
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise RuntimeError("Validation produced nonfinite grade probabilities")
    return result, losses, np.asarray(weight_history)


def score_prediction(ids, label, probability):
    gain = probability @ np.linspace(0., 1., 5)
    order = np.lexsort((ids, -gain))[:round(FRACTION * len(ids))]
    priorities = np.zeros(len(ids))
    priorities[order] = np.arange(len(order), 0, -1)
    return compute_competition_score(label, priorities, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Check one small paired fit with a separate output signature")
    parser.add_argument("--cohort-weighted", action="store_true", help="Compare regular and train-cohort weighted losses")
    args = parser.parse_args()
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU T4 hoặc L4 trên Colab trước khi chạy.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    frame, vectors, verified = load_input_bundle(args.input, include_abstract=not args.cohort_weighted)
    labels = frame.label.to_numpy(dtype=np.int64)
    ids = frame.id.to_numpy(dtype=str)
    modes = COHORT_MODES if args.cohort_weighted else MODES
    treatment = "cohort_weighted" if args.cohort_weighted else "abstract_teacher"
    cohorts = None
    cohort_names = None
    if args.cohort_weighted:
        groups = frame.venue + "_" + (2016 + 2 * ((frame.year.clip(upper=2025) - 2016) // 2)).astype(str)
        cohorts, cohort_names = pd.factorize(groups, sort=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    text = [f"Title: {row.title} [SEP] Venue: {row.venue}; Year: {row.year}" for row in frame.itertuples(index=False)]
    encoded = tokenizer(text, max_length=96, truncation=True)
    args.output.mkdir(exist_ok=True, parents=True)
    smoke_epochs = 2 if args.cohort_weighted else 1
    config = dict(model=MODEL, revision=REVISION, modes=modes, batch=BATCH, epochs=smoke_epochs if args.smoke else EPOCHS,
                  year_blocks=YEAR_BLOCKS, seed=SEED, fraction=FRACTION, smoke=args.smoke,
                  data_sha256=sha256(args.input.read_bytes()).hexdigest(),
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if args.cohort_weighted:
        config["cohort_policy"] = dict(keys=["venue", "two-year block"], prior_rows=COHORT_PRIOR_ROWS,
                                       strength=COHORT_STRENGTH, limits=COHORT_LIMITS, update_fraction=.5)
    signature = json.dumps(config, sort_keys=True)
    results = []
    recorded_weights = []
    for block, (start, end) in enumerate(YEAR_BLOCKS, 1):
        fit, held = fold_rows(frame, start, end)
        if args.smoke:
            if args.cohort_weighted:
                fit = fit[np.linspace(0, len(fit) - 1, 80, dtype=int)]
            else:
                fit = np.r_[fit[verified[fit]][:64], fit[~verified[fit]][:16]]
            held = held[:48]
        target = np.zeros((len(frame), ABSTRACT_DIM), dtype=np.float32)
        if not args.cohort_weighted:
            use = fit[verified[fit]]
            target[use] = PCA(n_components=ABSTRACT_DIM, whiten=True, random_state=SEED).fit_transform(vectors[use]).clip(-4, 4)
        for name, weight in modes.items():
            path = args.output / f"{start}-{end}_{name}.npz"
            print(f"Giữ riêng {start}-{end} | {name} | fit {len(fit)} | giữ riêng {len(held)}", flush=True)
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if saved["signature"].item() != signature:
                        raise ValueError(f"Checkpoint khác cấu hình: {path}")
                    np.testing.assert_array_equal(saved["ids"], ids[held])
                    predicted = saved["probabilities"]
                    weights = saved["weights"]
            else:
                predicted, losses, weights = train_pair(
                    tokenizer, encoded, labels - 1, fit, held, target, verified, SEED + 1000 * block,
                    weight=weight, epochs=config["epochs"], device=device,
                    cohorts=cohorts, adapt_cohorts=name == "cohort_weighted",
                )
                with path.with_suffix(".part").open("wb") as file:
                    np.savez_compressed(file, signature=signature, ids=ids[held], probabilities=predicted,
                                        losses=losses, weights=weights)
                path.with_suffix(".part").replace(path)
            if args.cohort_weighted and name == treatment:
                for epoch, values in enumerate(weights, 1):
                    for group in np.unique(cohorts[fit]):
                        recorded_weights.append(dict(start=start, end=end, epoch=epoch,
                                                     cohort=cohort_names[group], weight=float(values[group])))
            results.append(dict(start=start, end=end, model=name, train_rows=len(fit), validation_rows=len(held),
                                **score_prediction(ids[held], labels[held], predicted)))
        if args.smoke:
            break
    table = pd.DataFrame(results)
    paired = table.pivot(index=["start", "end"], columns="model", values="score").reset_index()
    paired["delta"] = paired[treatment] - paired.title_control
    table.to_csv(args.output / "scores.csv", index=False)
    paired.to_csv(args.output / "paired_deltas.csv", index=False)
    if recorded_weights:
        pd.DataFrame(recorded_weights).to_csv(args.output / "cohort_weights.csv", index=False)
    report = dict(config=config, mean_paired_delta=float(paired.delta.mean()), wins=int(paired.delta.gt(0).sum()))
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(paired.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
