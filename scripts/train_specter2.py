"""Fine-tune SPECTER2 and create a grouped-OOF-evaluated priority submission."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.text import normalize_title as _normalize_title
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score


MODEL_NAME = "allenai/specter2_base"
SEED = 42
N_SPLITS = 5
MAX_LENGTH = 128
BATCH_SIZE = 2
EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 8
MAX_EPOCHS = 3
PATIENCE = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
THRESHOLDS = np.linspace(0.0, 1.0, 21)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metadata_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _paper_text(row: pd.Series, separator: str) -> str:
    title = _metadata_text(row.get("title", ""))
    venue = _metadata_text(row.get("venue", ""))
    authors = _metadata_text(row.get("authors", ""))
    year = _metadata_text(row.get("year", ""))
    return (
        f"Title: {title} {separator} "
        f"Venue: {venue}; Year: {year}; Authors: {authors}"
    )


class PaperDataset(Dataset):
    def __init__(
        self,
        tokenizer: Any,
        texts: list[str],
        labels: np.ndarray | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        if self.labels is not None:
            item["labels"] = float(self.labels[index])
        return item


def _collate_batch(tokenizer: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = None
    if "labels" in rows[0]:
        labels = torch.tensor([row["labels"] for row in rows], dtype=torch.float32)
    features = [
        {key: value for key, value in row.items() if key != "labels"}
        for row in rows
    ]
    batch = tokenizer.pad(features, return_tensors="pt")
    if labels is not None:
        batch["labels"] = labels
    return batch


def _make_loader(
    dataset: Dataset,
    tokenizer: Any,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
        collate_fn=lambda rows: _collate_batch(tokenizer, rows),
    )


class SpecterRegressor(nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.gradient_checkpointing_enable()
        self.encoder.config.use_cache = False
        self.dropout = nn.Dropout(0.1)
        self.regression_head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        output = self.encoder(**inputs)
        cls_embedding = output.last_hidden_state[:, 0, :]
        return self.regression_head(self.dropout(cls_embedding)).squeeze(-1)


def _train_epoch(
    model: SpecterRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        labels = batch.pop("labels").to(DEVICE)
        inputs = {key: value.to(DEVICE) for key, value in batch.items()}
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP,
        ):
            predictions = model(**inputs)
            loss = nn.functional.mse_loss(predictions, labels)
            scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS

        scaler.scale(scaled_loss).backward()
        total_loss += float(loss.detach()) * len(labels)
        total_rows += len(labels)
        is_update_step = (
            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            or step + 1 == len(loader)
        )
        if is_update_step:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / max(total_rows, 1)


def _predict(
    model: SpecterRegressor,
    loader: DataLoader,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels", None)
            inputs = {key: value.to(DEVICE) for key, value in batch.items()}
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP,
            ):
                output = model(**inputs)
            predictions.append(output.float().cpu().numpy())
    return np.clip(np.concatenate(predictions), 0.0, 1.0)


def _build_model_and_optimizer(
    train_loader: DataLoader,
    epochs: int,
) -> tuple[SpecterRegressor, torch.optim.Optimizer, Any, Any]:
    model = SpecterRegressor(MODEL_NAME).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    updates_per_epoch = int(
        np.ceil(len(train_loader) / GRADIENT_ACCUMULATION_STEPS)
    )
    total_steps = max(updates_per_epoch * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(int(total_steps * 0.1), 1),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    return model, optimizer, scheduler, scaler


def _train_fold(
    tokenizer: Any,
    train_dataset: PaperDataset,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    train: pd.DataFrame,
    gains: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, int, float]:
    _seed_everything(SEED + fold)
    train_loader = _make_loader(
        Subset(train_dataset, train_indices.tolist()),
        tokenizer,
        BATCH_SIZE,
        shuffle=True,
    )
    valid_loader = _make_loader(
        Subset(train_dataset, valid_indices.tolist()),
        tokenizer,
        EVAL_BATCH_SIZE,
        shuffle=False,
    )
    model, optimizer, scheduler, scaler = _build_model_and_optimizer(
        train_loader,
        MAX_EPOCHS,
    )
    labels = train["Label"].to_numpy(dtype=int)
    best_score = -1.0
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, scheduler, scaler)
        valid_scores = _predict(model, valid_loader)
        valid_priorities = np.maximum(valid_scores, 1e-12)
        valid_metric = compute_competition_score(
            labels[valid_indices],
            valid_priorities,
            train.iloc[valid_indices]["id"].astype(str).tolist(),
        )
        print(
            f"fold={fold} epoch={epoch} train_mse={train_loss:.4f} "
            f"validation_score_all={valid_metric['score']:.4f}"
        )
        if valid_metric["score"] > best_score + 1e-6:
            best_score = valid_metric["score"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint was recorded for fold {fold}.")
    model.load_state_dict(best_state)
    best_scores = _predict(model, valid_loader)
    del model, optimizer, scheduler, scaler, train_loader, valid_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_scores, best_epoch, best_score


def _fit_final_model(
    tokenizer: Any,
    train_dataset: PaperDataset,
    gains: np.ndarray,
    epochs: int,
) -> SpecterRegressor:
    loader = _make_loader(
        train_dataset,
        tokenizer,
        BATCH_SIZE,
        shuffle=True,
    )
    model, optimizer, scheduler, scaler = _build_model_and_optimizer(loader, epochs)
    for epoch in range(1, epochs + 1):
        loss = _train_epoch(model, loader, optimizer, scheduler, scaler)
        print(f"final_epoch={epoch}/{epochs} train_mse={loss:.4f}")
    del optimizer, scheduler, scaler, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def _threshold_results(
    train: pd.DataFrame,
    oof_scores: np.ndarray,
    fold_ids: np.ndarray,
    test_venues: set[str],
) -> pd.DataFrame:
    labels = train["Label"].to_numpy(dtype=int)
    results: list[dict[str, float | int | str]] = []
    for fold in sorted(np.unique(fold_ids)):
        fold_indices = np.flatnonzero(fold_ids == fold)
        fold_frame = train.iloc[fold_indices]
        scopes = {
            "all_validation": np.arange(len(fold_indices)),
            "test_venues": np.flatnonzero(
                fold_frame["venue"].astype(str).isin(test_venues).to_numpy()
            ),
        }
        for scope, positions in scopes.items():
            if len(positions) == 0:
                continue
            indices = fold_indices[positions]
            scores = oof_scores[indices]
            for threshold in THRESHOLDS:
                selected = scores >= threshold
                priorities = np.where(selected, np.maximum(scores, 1e-12), 0.0)
                metric = compute_competition_score(
                    labels[indices],
                    priorities,
                    train.iloc[indices]["id"].astype(str).tolist(),
                )
                results.append(
                    {
                        "fold": int(fold),
                        "scope": scope,
                        "threshold": float(threshold),
                        **metric,
                        "selected_fraction": float(selected.mean()),
                    }
                )
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "submissions"
        / "candidates"
        / "specter2_priority.csv",
    )
    args = parser.parse_args()
    if args.threshold is not None and (
        not np.isfinite(args.threshold) or not 0.0 <= args.threshold <= 1.0
    ):
        parser.error("--threshold must be finite and between 0 and 1.")

    _seed_everything(SEED)
    if DEVICE.type == "cpu":
        print("CUDA not detected; fine-tuning will run on CPU and may be slow.")
    else:
        print(f"Using {torch.cuda.get_device_name(0)} with mixed precision.")

    train_path = PROJECT_ROOT / "data" / "train.csv"
    test_path = PROJECT_ROOT / "data" / "Test.csv"
    train, _ = load_input(train_path, train_flag=True)
    known_venues = set(train["venue"].dropna().astype(str).str.strip()) - {""}
    test, _ = load_input(test_path, known_venues=known_venues, train_flag=False)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    separator = tokenizer.sep_token or "[SEP]"
    train_texts = [_paper_text(row, separator) for _, row in train.iterrows()]
    test_texts = [_paper_text(row, separator) for _, row in test.iterrows()]
    labels = train["Label"].to_numpy(dtype=int)
    gains = (labels - 1.0) / 4.0
    train_dataset = PaperDataset(tokenizer, train_texts, gains)
    test_dataset = PaperDataset(tokenizer, test_texts)
    groups = _normalize_title(train["title"])
    blank_groups = groups.eq("")
    groups.loc[blank_groups] = train.loc[blank_groups, "id"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    splits = list(splitter.split(train, labels, groups=groups))

    oof_scores = np.full(len(train), np.nan, dtype=float)
    fold_ids = np.full(len(train), -1, dtype=int)
    best_epochs: list[int] = []
    for fold, (train_indices, valid_indices) in enumerate(splits, start=1):
        scores, best_epoch, _ = _train_fold(
            tokenizer,
            train_dataset,
            train_indices,
            valid_indices,
            train,
            gains,
            fold,
        )
        oof_scores[valid_indices] = scores
        fold_ids[valid_indices] = fold
        best_epochs.append(best_epoch)

    if not np.isfinite(oof_scores).all() or (fold_ids < 1).any():
        raise RuntimeError("Grouped OOF predictions do not cover every training row.")

    test_venues = set(test["venue"].dropna().astype(str).str.strip()) - {""}
    threshold_results = _threshold_results(
        train,
        oof_scores,
        fold_ids,
        test_venues,
    )
    results_dir = PROJECT_ROOT / "results"
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    (results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    threshold_results.to_csv(
        results_dir / "tables" / "specter2_cv_threshold_sweep.csv",
        index=False,
    )
    oof_frame = train[["id", "venue", "Label"]].copy()
    oof_frame["fold"] = fold_ids
    oof_frame["priority_score"] = oof_scores
    oof_frame.to_csv(
        results_dir / "predictions" / "specter2_oof.csv",
        index=False,
    )

    test_venue_results = threshold_results[
        threshold_results["scope"].eq("test_venues")
    ]
    threshold_summary = (
        test_venue_results.groupby("threshold")
        .agg(
            score=("score", "mean"),
            relevance=("relevance", "mean"),
            coverage=("coverage", "mean"),
            selected_fraction=("selected_fraction", "mean"),
        )
        .reset_index()
        .sort_values(["score", "threshold"], ascending=[False, True])
    )
    print("\nGrouped OOF threshold sweep for test venues:")
    print(threshold_summary.head(5).round(4).to_string(index=False))
    selected_threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(threshold_summary.iloc[0]["threshold"])
    )

    final_epochs = max(1, int(median(best_epochs)))
    print(f"\nTraining final model for {final_epochs} epochs.")
    final_model = _fit_final_model(
        tokenizer,
        train_dataset,
        gains,
        final_epochs,
    )
    test_loader = _make_loader(
        test_dataset,
        tokenizer,
        EVAL_BATCH_SIZE,
        shuffle=False,
    )
    test_scores = _predict(final_model, test_loader)
    priorities = np.where(test_scores >= selected_threshold, test_scores, 0.0)
    if not np.isfinite(priorities).all():
        raise RuntimeError("Submission priorities contain non-finite values.")

    output_path = args.output
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": test["id"].astype(str),
            "priority": priorities,
        }
    ).to_csv(output_path, index=False, float_format="%.12g")
    row_count = validate_submission(output_path, test_path)
    metadata = {
        "model": MODEL_NAME,
        "seed": SEED,
        "n_splits": N_SPLITS,
        "best_epochs": best_epochs,
        "final_epochs": final_epochs,
        "threshold": selected_threshold,
        "recommended_count": int((priorities > 0).sum()),
        "test_count": row_count,
        "device": str(DEVICE),
        "output": str(output_path),
    }
    with (results_dir / "metrics" / "specter2_run.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(f"\nVALID: {row_count} test IDs; columns id,priority.")
    print(
        f"Recommended {metadata['recommended_count']}/{row_count} papers "
        f"at threshold {selected_threshold:.2f}."
    )
    print(f"Submission saved to {output_path}")


if __name__ == "__main__":
    main()
