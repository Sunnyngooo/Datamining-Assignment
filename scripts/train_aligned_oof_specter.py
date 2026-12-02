"""Create leak-controlled, BGE-fold-aligned SPECTER2 OOF predictions."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data import load_input
from src.data.text import normalize_title

MODEL_NAME = "allenai/specter2_base"
MODEL_REVISION = "3447645e1def9117997203454fa4495937bfbd83"
SEED = 42
SEEDS = (42, 123, 456)
N_SPLITS = 5
EPOCHS = 3
MAX_LENGTH_TITLE = 128
MAX_LENGTH_ABSTRACT = 256
BATCH_SIZE = 2
EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
BINARY_LOSS_WEIGHT = 0.2
MINIMUM_ABSTRACT_CHARS = 100
FOLD_SKLEARN_VERSION = "1.6.1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _paper_text(row: pd.Series, separator: str, abstract: str = "") -> str:
    metadata = (
        f"Title: {_clean_text(row.get('title'))} {separator} "
        f"Venue: {_clean_text(row.get('venue'))}; "
        f"Year: {_clean_text(row.get('year'))}; "
        f"Authors: {_clean_text(row.get('authors'))}"
    )
    if abstract:
        return f"{metadata} {separator} Abstract: {abstract}"
    return metadata


def _load_abstract_map(path: Path, paper_ids: set[str]) -> tuple[dict[str, str], dict[str, Any]]:
    matches = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    required = {"id", "abstract", "status", "source", "title_similarity"}
    missing_columns = required - set(matches.columns)
    if missing_columns:
        raise ValueError(f"Abstract file is missing columns: {sorted(missing_columns)}")
    if matches["id"].duplicated().any():
        raise ValueError("Abstract file contains duplicate paper IDs.")
    extra_ids = set(matches["id"].astype(str)) - paper_ids
    missing_ids = paper_ids - set(matches["id"].astype(str))
    if extra_ids or missing_ids:
        raise ValueError(
            "Abstract IDs must match train+test IDs exactly; "
            f"extra={len(extra_ids)}, missing={len(missing_ids)}."
        )

    text = matches["abstract"].astype(str).str.strip()
    eligible = (
        matches["status"].astype(str).str.casefold().eq("matched")
        & text.str.len().ge(MINIMUM_ABSTRACT_CHARS)
    )
    mapping = dict(zip(matches.loc[eligible, "id"], text.loc[eligible]))
    similarity = pd.to_numeric(matches.loc[eligible, "title_similarity"], errors="coerce")
    audit = {
        "rows": int(len(matches)),
        "eligible_abstracts": int(eligible.sum()),
        "eligible_by_source": {
            str(key): int(value)
            for key, value in matches.loc[eligible, "source"].value_counts(dropna=False).items()
        },
        "eligible_title_similarity_min": (
            float(similarity.min()) if similarity.notna().any() else None
        ),
        "eligible_title_similarity_median": (
            float(similarity.median()) if similarity.notna().any() else None
        ),
        "eligible_title_similarity_below_0_95": int((similarity < 0.95).sum()),
    }
    return mapping, audit


def _assign_folds(train: pd.DataFrame) -> np.ndarray:
    if sklearn.__version__ != FOLD_SKLEARN_VERSION:
        raise RuntimeError(
            "Exact BGE fold reproduction requires "
            f"scikit-learn=={FOLD_SKLEARN_VERSION}; found {sklearn.__version__}."
        )
    labels = train["Label"].to_numpy(dtype=int)
    groups = normalize_title(train["title"])
    blank_groups = groups.eq("")
    groups.loc[blank_groups] = train.loc[blank_groups, "id"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    fold_ids = np.full(len(train), -1, dtype=np.int16)
    for fold, (_, valid_indices) in enumerate(
        splitter.split(train, labels, groups=groups), start=1
    ):
        fold_ids[valid_indices] = fold
    if (fold_ids < 1).any():
        raise RuntimeError("Fold assignment did not cover every training row.")
    return fold_ids


def _verify_reference_folds(
    train: pd.DataFrame,
    fold_ids: np.ndarray,
    reference_path: Path,
) -> None:
    reference = pd.read_csv(reference_path, dtype={"id": str})
    if not {"id", "fold"}.issubset(reference.columns):
        raise ValueError("BGE fold reference must contain id and fold columns.")
    if reference["id"].duplicated().any():
        raise ValueError("BGE fold reference contains duplicate IDs.")
    expected = dict(zip(reference["id"].astype(str), reference["fold"].astype(int)))
    actual = dict(zip(train["id"].astype(str), fold_ids.astype(int)))
    if expected.keys() != actual.keys():
        raise ValueError(
            "BGE fold reference IDs do not match training IDs "
            f"(missing={len(actual.keys() - expected.keys())}, "
            f"extra={len(expected.keys() - actual.keys())})."
        )
    mismatches = [paper_id for paper_id in actual if actual[paper_id] != expected[paper_id]]
    if mismatches:
        raise ValueError(
            f"Recreated folds differ from BGE reference for {len(mismatches)} IDs; "
            f"examples={mismatches[:10]}."
        )


def _load_inputs(
    train_path: Path,
    test_path: Path,
    abstract_path: Path,
    reference_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, str], dict[str, Any]]:
    train, _ = load_input(train_path, train_flag=True)
    known_venues = set(train["venue"].dropna().astype(str).str.strip()) - {""}
    test, _ = load_input(test_path, known_venues=known_venues, train_flag=False)
    train["id"] = train["id"].astype(str)
    test["id"] = test["id"].astype(str)
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Train and test IDs overlap.")

    fold_ids = _assign_folds(train)
    _verify_reference_folds(train, fold_ids, reference_path)
    abstract_map, abstract_audit = _load_abstract_map(
        abstract_path,
        set(train["id"]) | set(test["id"]),
    )
    abstract_audit["eligible_train"] = int(train["id"].isin(abstract_map).sum())
    abstract_audit["eligible_test"] = int(test["id"].isin(abstract_map).sum())
    abstract_audit["train_rows"] = int(len(train))
    abstract_audit["test_rows"] = int(len(test))
    return train, test, fold_ids, abstract_map, abstract_audit


class PaperDataset(Dataset):
    def __init__(
        self,
        tokenizer: Any,
        texts: list[str],
        labels: np.ndarray | None,
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        if self.labels is not None:
            item["gain"] = float(self.labels[index, 0])
            item["worthwhile"] = float(self.labels[index, 1])
        return item


def _collate_batch(tokenizer: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = None
    if "gain" in rows[0]:
        targets = torch.tensor(
            [[row["gain"], row["worthwhile"]] for row in rows],
            dtype=torch.float32,
        )
    features = [
        {key: value for key, value in row.items() if key not in {"gain", "worthwhile"}}
        for row in rows
    ]
    batch = tokenizer.pad(features, return_tensors="pt")
    if targets is not None:
        batch["targets"] = targets
    return batch


def _loader(
    dataset: Dataset,
    tokenizer: Any,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=lambda rows: _collate_batch(tokenizer, rows),
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_training(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold_ids: np.ndarray,
    abstract_map: dict[str, str],
    output_dir: Path,
    allow_cpu: bool,
) -> None:
    try:
        from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as error:
        raise RuntimeError(
            "Install transformers>=4.41,<5 before training. "
            "The validate-only mode does not require transformers."
        ) from error

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError(
            "CUDA is not available. Run this notebook with a GPU runtime or pass --allow-cpu."
        )
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA unavailable; proceeding on CPU by explicit request.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)

    class TwoHeadRegressor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                MODEL_NAME,
                revision=MODEL_REVISION,
            )
            self.encoder.gradient_checkpointing_enable()
            self.encoder.config.use_cache = False
            hidden_size = self.encoder.config.hidden_size
            self.dropout = torch.nn.Dropout(0.1)
            self.gain_head = torch.nn.Linear(hidden_size, 1)
            self.worthwhile_head = torch.nn.Linear(hidden_size, 1)

        def forward(self, **inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            output = self.encoder(**inputs)
            pooled = self.dropout(output.last_hidden_state[:, 0, :])
            return (
                self.gain_head(pooled).squeeze(-1),
                self.worthwhile_head(pooled).squeeze(-1),
            )

    separator = tokenizer.sep_token or "[SEP]"
    all_papers = pd.concat([train, test], ignore_index=True)
    abstracts = all_papers["id"].map(abstract_map).fillna("").astype(str).tolist()
    title_texts = [
        _paper_text(row, separator)
        for _, row in all_papers.iterrows()
    ]
    abstract_texts = [
        _paper_text(row, separator, abstract)
        for (_, row), abstract in zip(all_papers.iterrows(), abstracts)
    ]
    labels = train["Label"].to_numpy(dtype=float)
    targets = np.column_stack(((labels - 1.0) / 4.0, (labels > 1).astype(float)))
    train_count = len(train)
    test_count = len(test)
    test_indices = np.arange(train_count, train_count + test_count)
    result_by_view: dict[str, dict[str, np.ndarray]] = {}
    epoch_history: list[dict[str, Any]] = []

    for view, texts, max_length in (
        ("title_multiseed", title_texts, MAX_LENGTH_TITLE),
        ("abstract_multiseed", abstract_texts, MAX_LENGTH_ABSTRACT),
    ):
        print(f"\nPreparing {view}: max_length={max_length}")
        dataset_labels = np.vstack(
            [targets, np.zeros((test_count, 2), dtype=float)]
        )
        dataset = PaperDataset(tokenizer, texts, dataset_labels, max_length)
        oof = np.full((train_count, 2), np.nan, dtype=np.float64)
        test_fold_predictions: list[np.ndarray] = []

        for fold in range(1, N_SPLITS + 1):
            valid_indices = np.flatnonzero(fold_ids == fold)
            fit_indices = np.flatnonzero(fold_ids != fold)
            if not len(valid_indices) or not len(fit_indices):
                raise RuntimeError(f"Fold {fold} has an empty train or validation set.")
            valid_seed_predictions: list[np.ndarray] = []
            test_seed_predictions: list[np.ndarray] = []

            for seed in SEEDS:
                model_seed = seed + fold * 1000
                _seed_everything(model_seed)
                train_loader = _loader(
                    Subset(dataset, fit_indices.tolist()),
                    tokenizer,
                    BATCH_SIZE,
                    shuffle=True,
                    device=device,
                )
                valid_loader = _loader(
                    Subset(dataset, valid_indices.tolist()),
                    tokenizer,
                    EVAL_BATCH_SIZE,
                    shuffle=False,
                    device=device,
                )
                test_loader = _loader(
                    Subset(dataset, test_indices.tolist()),
                    tokenizer,
                    EVAL_BATCH_SIZE,
                    shuffle=False,
                    device=device,
                )

                model = TwoHeadRegressor().to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY,
                )
                update_steps = math.ceil(
                    len(train_loader) / GRADIENT_ACCUMULATION_STEPS
                )
                total_steps = max(update_steps * EPOCHS, 1)
                scheduler = get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=max(int(total_steps * 0.1), 1),
                    num_training_steps=total_steps,
                )
                use_amp = device.type == "cuda"
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
                model.train()
                for epoch in range(1, EPOCHS + 1):
                    optimizer.zero_grad(set_to_none=True)
                    loss_sum = 0.0
                    row_count = 0
                    for step, batch in enumerate(train_loader):
                        batch_targets = batch.pop("targets").to(device)
                        inputs = {key: value.to(device) for key, value in batch.items()}
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.float16,
                            enabled=use_amp,
                        ):
                            gain_logits, worthwhile_logits = model(**inputs)
                            gain_loss = torch.nn.functional.mse_loss(
                                gain_logits,
                                batch_targets[:, 0],
                            )
                            worthwhile_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                                worthwhile_logits,
                                batch_targets[:, 1],
                            )
                            loss = gain_loss + BINARY_LOSS_WEIGHT * worthwhile_loss
                        window_start = (
                            step // GRADIENT_ACCUMULATION_STEPS
                        ) * GRADIENT_ACCUMULATION_STEPS
                        accumulation_count = min(
                            GRADIENT_ACCUMULATION_STEPS,
                            len(train_loader) - window_start,
                        )
                        scaler.scale(loss / accumulation_count).backward()
                        loss_sum += float(loss.detach()) * len(batch_targets)
                        row_count += len(batch_targets)
                        update_step = (
                            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
                            or step + 1 == len(train_loader)
                        )
                        if update_step:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()
                            scheduler.step()
                            optimizer.zero_grad(set_to_none=True)
                    mean_loss = loss_sum / max(row_count, 1)
                    epoch_history.append(
                        {
                            "view": view,
                            "fold": fold,
                            "seed": seed,
                            "epoch": epoch,
                            "train_loss": mean_loss,
                        }
                    )
                    print(
                        f"{view} fold={fold}/{N_SPLITS} seed={seed} "
                        f"epoch={epoch}/{EPOCHS} loss={mean_loss:.5f}"
                    )

                def predict(loader: DataLoader) -> np.ndarray:
                    model.eval()
                    predictions: list[np.ndarray] = []
                    with torch.inference_mode():
                        for batch in loader:
                            batch.pop("targets", None)
                            inputs = {key: value.to(device) for key, value in batch.items()}
                            with torch.autocast(
                                device_type=device.type,
                                dtype=torch.float16,
                                enabled=use_amp,
                            ):
                                gain_logits, worthwhile_logits = model(**inputs)
                            probability = torch.sigmoid(worthwhile_logits.float())
                            values = torch.stack(
                                [gain_logits.float(), probability],
                                dim=1,
                            )
                            predictions.append(values.cpu().numpy())
                    return np.concatenate(predictions, axis=0)

                valid_seed_predictions.append(predict(valid_loader))
                test_seed_predictions.append(predict(test_loader))
                del model, optimizer, scheduler, scaler
                del train_loader, valid_loader, test_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            oof[valid_indices] = np.mean(valid_seed_predictions, axis=0)
            test_fold_predictions.append(
                np.mean(test_seed_predictions, axis=0)
            )
            print(f"Finished {view} outer fold {fold}.")

        if not np.isfinite(oof).all():
            raise RuntimeError(f"{view} OOF predictions do not cover every training row.")
        result_by_view[view] = {
            "oof": oof,
            "test_fold": np.stack(test_fold_predictions, axis=0),
            "test": np.mean(test_fold_predictions, axis=0),
        }
        del dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_frame = pd.DataFrame(
        {
            "id": train["id"].astype(str),
            "fold": fold_ids.astype(int),
            "group": normalize_title(train["title"]).where(
                normalize_title(train["title"]).ne(""),
                train["id"].astype(str),
            ),
        }
    )
    fold_frame.to_csv(output_dir / "folds.csv", index=False)
    for view, values in result_by_view.items():
        oof_frame = train[["id", "venue", "Label"]].copy()
        oof_frame["fold"] = fold_ids.astype(int)
        oof_frame["raw_gain"] = values["oof"][:, 0]
        oof_frame["worthwhile_probability"] = values["oof"][:, 1]
        oof_frame.to_csv(output_dir / f"oof_{view}.csv", index=False)
        test_frame = test[["id", "venue"]].copy()
        test_frame["raw_gain"] = values["test"][:, 0]
        test_frame["worthwhile_probability"] = values["test"][:, 1]
        test_frame.to_csv(output_dir / f"test_raw_{view}.csv", index=False)
        fold_test_frames = []
        for fold, fold_predictions in enumerate(values["test_fold"], start=1):
            fold_frame = test[["id", "venue"]].copy()
            fold_frame["fold"] = fold
            fold_frame["raw_gain"] = fold_predictions[:, 0]
            fold_frame["worthwhile_probability"] = fold_predictions[:, 1]
            fold_test_frames.append(fold_frame)
        pd.concat(fold_test_frames, ignore_index=True).to_csv(
            output_dir / f"test_fold_raw_{view}.csv",
            index=False,
        )
    pd.DataFrame(epoch_history).to_csv(output_dir / "training_history.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT_ROOT / "data" / "train.csv")
    parser.add_argument("--test", type=Path, default=PROJECT_ROOT / "data" / "Test.csv")
    parser.add_argument(
        "--abstract-matches",
        type=Path,
        default=PROJECT_ROOT / "data" / "abstract_matches.csv",
    )
    parser.add_argument(
        "--bge-folds",
        type=Path,
        default=PROJECT_ROOT / "references" / "bge_oof_folds.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "experiments" / "aligned_specter_oof",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate data, abstract coverage and exact BGE fold alignment without training.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow the full fine-tune to run on CPU; this is very slow.",
    )
    args = parser.parse_args()
    required_paths = [args.train, args.test, args.abstract_matches, args.bge_folds]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        parser.error("Required input file(s) not found: " + ", ".join(missing_paths))

    train, test, fold_ids, abstract_map, abstract_audit = _load_inputs(
        args.train,
        args.test,
        args.abstract_matches,
        args.bge_folds,
    )
    print(
        f"Validated {len(train)} train / {len(test)} test IDs; "
        f"recreated all {N_SPLITS} BGE folds exactly."
    )
    print(
        f"Eligible abstracts: {abstract_audit['eligible_train']}/{len(train)} train, "
        f"{abstract_audit['eligible_test']}/{len(test)} test; "
        f"{abstract_audit['eligible_title_similarity_below_0_95']} eligible matches "
        "have title similarity below 0.95."
    )
    if args.validate_only:
        return

    _run_training(
        train,
        test,
        fold_ids,
        abstract_map,
        args.output_dir,
        args.allow_cpu,
    )
    source_path = Path(__file__).resolve()
    manifest = {
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "seed": SEED,
        "seeds": list(SEEDS),
        "n_splits": N_SPLITS,
        "epochs": EPOCHS,
        "selection_policy": "fixed epochs; no validation-label early stopping or threshold selection",
        "loss": {
            "gain_target": "(Label - 1) / 4",
            "worthwhile_target": "Label > 1",
            "binary_loss_weight": BINARY_LOSS_WEIGHT,
        },
        "views": {
            "title_multiseed": {"max_length": MAX_LENGTH_TITLE},
            "abstract_multiseed": {
                "max_length": MAX_LENGTH_ABSTRACT,
                "minimum_abstract_chars": MINIMUM_ABSTRACT_CHARS,
                "missing_abstract_policy": "title and metadata only",
            },
        },
        "folds": "StratifiedGroupKFold(5, shuffle=True, random_state=42), normalized title; blank title grouped by ID",
        "fold_sklearn_version": FOLD_SKLEARN_VERSION,
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "abstract_audit": abstract_audit,
        "data_sha256": {
            "train.csv": _sha256(args.train),
            "Test.csv": _sha256(args.test),
            "abstract_matches.csv": _sha256(args.abstract_matches),
            "bge_oof_folds.csv": _sha256(args.bge_folds),
        },
        "script_sha256": _sha256(source_path),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "outputs": [
            "folds.csv",
            "oof_title_multiseed.csv",
            "oof_abstract_multiseed.csv",
            "test_raw_title_multiseed.csv",
            "test_raw_abstract_multiseed.csv",
            "test_fold_raw_title_multiseed.csv",
            "test_fold_raw_abstract_multiseed.csv",
            "training_history.csv",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nLeak-controlled aligned OOF outputs saved under {args.output_dir}")


if __name__ == "__main__":
    main()
