"""Aligned-fold SPECTER2 OOF with Hybrid MSE+BCE+RankNet loss, multi-sample dropout,
CLS+mean pooling and a DOI-prefix token.

Only the loss, head, input text and batch size differ from
`train_aligned_oof_specter.py`. Folds (BGE-aligned), seeds, fixed 3 epochs, views,
abstract handling and output file names are reused unchanged, so the resulting OOF can be
compared one-to-one with the baseline. No early stopping / threshold selection on labels.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.text import normalize_title
from experiments.specter2_aligned.scripts.train_aligned_oof_specter import (
    BINARY_LOSS_WEIGHT,
    EPOCHS,
    FOLD_SKLEARN_VERSION,
    LEARNING_RATE,
    MAX_LENGTH_ABSTRACT,
    MAX_LENGTH_TITLE,
    MINIMUM_ABSTRACT_CHARS,
    MODEL_NAME,
    MODEL_REVISION,
    N_SPLITS,
    SEEDS,
    WEIGHT_DECAY,
    PaperDataset,
    _clean_text,
    _load_inputs,
    _loader,
    _seed_everything,
    _sha256,
)

# --- Changed hyper-parameters (pre-specified, not tuned on Public/validation) ---
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 1
EVAL_BATCH_SIZE = 32
RANK_LOSS_WEIGHT = 0.1   # weight of RankNet term in the total loss
RANK_SCALE = 4.0         # gain lives in [0, 1]; scale score gaps before the logistic
DROPOUT_RATES = (0.1, 0.2, 0.3, 0.4, 0.5)

_DOI_RE = re.compile(r"10\.\d{4,9}")


def doi_prefix(doi: Any) -> str:
    """Publisher prefix (e.g. 10.1007); 's2' for Semantic Scholar URLs; 'none' otherwise."""
    text = _clean_text(doi).lower()
    match = _DOI_RE.search(text)
    if match:
        return match.group(0)
    if "semanticscholar" in text:
        return "s2"
    return "none"


def paper_text(row: pd.Series, separator: str, abstract: str = "") -> str:
    metadata = (
        f"Title: {_clean_text(row.get('title'))} {separator} "
        f"Venue: {_clean_text(row.get('venue'))}; "
        f"Year: {_clean_text(row.get('year'))}; "
        f"DOI prefix: {doi_prefix(row.get('doi'))}; "
        f"Authors: {_clean_text(row.get('authors'))}"
    )
    if abstract:
        return f"{metadata} {separator} Abstract: {abstract}"
    return metadata


def ranknet_loss(
    scores: torch.Tensor,
    gains: torch.Tensor,
    scale: float = RANK_SCALE,
) -> torch.Tensor:
    """Pairwise RankNet loss inside a mini-batch.

    For every pair with gain_i > gain_j the loss is softplus(-scale*(s_i - s_j)),
    weighted by (gain_i - gain_j) so Label 4-5 vs 1-2 pairs dominate. Returns 0 if the
    batch has no pair with different gains.
    """
    diff_gain = gains.unsqueeze(1) - gains.unsqueeze(0)
    mask = diff_gain > 0
    if not bool(mask.any()):
        return scores.sum() * 0.0
    diff_score = scores.unsqueeze(1) - scores.unsqueeze(0)
    pair_loss = torch.nn.functional.softplus(-scale * diff_score)
    weights = diff_gain[mask]
    return (pair_loss[mask] * weights).sum() / weights.sum()


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class HybridTwoHead(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder.gradient_checkpointing_enable()
        self.encoder.config.use_cache = False
        hidden = self.encoder.config.hidden_size
        self.dropouts = torch.nn.ModuleList(torch.nn.Dropout(p) for p in DROPOUT_RATES)
        self.gain_head = torch.nn.Linear(2 * hidden, 1)
        self.worthwhile_head = torch.nn.Linear(2 * hidden, 1)

    def forward(self, **inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.encoder(**inputs)
        hidden = output.last_hidden_state
        pooled = torch.cat(
            [hidden[:, 0, :], masked_mean_pool(hidden, inputs["attention_mask"])], dim=-1
        )
        if self.training:
            gain = torch.stack(
                [self.gain_head(d(pooled)) for d in self.dropouts]
            ).mean(0)
            worth = torch.stack(
                [self.worthwhile_head(d(pooled)) for d in self.dropouts]
            ).mean(0)
        else:
            gain = self.gain_head(pooled)
            worth = self.worthwhile_head(pooled)
        return gain.squeeze(-1), worth.squeeze(-1)


_LAYER_RE = re.compile(r"encoder\.encoder\.layer\.(\d+)\.")


def build_optimizer_grouped_parameters(
    model: torch.nn.Module,
    base_lr: float,
    weight_decay: float,
    llrd_decay: float = 1.0,
) -> list[dict[str, Any]]:
    """Group parameters with optional Layer-wise LR Decay (LLRD) and no-decay for bias/LayerNorm."""
    if llrd_decay == 1.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "lr": base_lr, "weight_decay": weight_decay}]

    num_layers = getattr(model.encoder.config, "num_hidden_layers", 12)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        if not name.startswith("encoder."):
            lr = base_lr
        elif "encoder.embeddings." in name:
            lr = base_lr * (llrd_decay ** (num_layers + 1))
        else:
            match = _LAYER_RE.search(name)
            if match:
                layer_idx = int(match.group(1))
                lr = base_lr * (llrd_decay ** (num_layers - layer_idx))
            else:
                lr = base_lr * llrd_decay
        groups.setdefault((lr, wd), []).append(param)
    return [{"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in groups.items()]


def run_training(
    train: pd.DataFrame,
    test: pd.DataFrame,
    fold_ids: np.ndarray,
    abstract_map: dict[str, str],
    output_dir: Path,
    views: list[str],
    allow_cpu: bool,
    model_name: str = MODEL_NAME,
    model_revision: str | None = MODEL_REVISION,
    batch_size: int = BATCH_SIZE,
    grad_accum: int = GRADIENT_ACCUMULATION_STEPS,
    learning_rate: float = LEARNING_RATE,
    llrd_decay: float = 1.0,
    no_amp: bool = False,
) -> None:
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("CUDA is not available. Use a GPU runtime or pass --allow-cpu.")
    use_amp = device.type == "cuda" and not no_amp
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    separator = tokenizer.sep_token or "[SEP]"

    all_papers = pd.concat([train, test], ignore_index=True)
    abstracts = all_papers["id"].map(abstract_map).fillna("").astype(str).tolist()
    view_specs = {
        "title_multiseed": (
            [paper_text(r, separator) for _, r in all_papers.iterrows()],
            MAX_LENGTH_TITLE,
        ),
        "abstract_multiseed": (
            [
                paper_text(r, separator, a)
                for (_, r), a in zip(all_papers.iterrows(), abstracts)
            ],
            MAX_LENGTH_ABSTRACT,
        ),
    }

    labels = train["Label"].to_numpy(dtype=float)
    targets = np.column_stack(((labels - 1.0) / 4.0, (labels > 1).astype(float)))
    train_count, test_count = len(train), len(test)
    test_indices = np.arange(train_count, train_count + test_count)
    dataset_labels = np.vstack([targets, np.zeros((test_count, 2))])
    results: dict[str, dict[str, np.ndarray]] = {}
    history: list[dict[str, Any]] = []

    for view in views:
        texts, max_length = view_specs[view]
        print(f"\nPreparing {view}: max_length={max_length}")
        dataset = PaperDataset(tokenizer, texts, dataset_labels, max_length)
        oof = np.full((train_count, 2), np.nan)
        test_folds: list[np.ndarray] = []

        for fold in range(1, N_SPLITS + 1):
            valid_idx = np.flatnonzero(fold_ids == fold)
            fit_idx = np.flatnonzero(fold_ids != fold)
            valid_preds: list[np.ndarray] = []
            test_preds: list[np.ndarray] = []

            for seed in SEEDS:
                _seed_everything(seed + fold * 1000)
                train_loader = _loader(
                    Subset(dataset, fit_idx.tolist()), tokenizer, batch_size, True, device
                )
                valid_loader = _loader(
                    Subset(dataset, valid_idx.tolist()), tokenizer, EVAL_BATCH_SIZE, False, device
                )
                test_loader = _loader(
                    Subset(dataset, test_indices.tolist()), tokenizer, EVAL_BATCH_SIZE, False, device
                )
                model = HybridTwoHead(
                    AutoModel.from_pretrained(model_name, revision=model_revision)
                ).to(device)
                optimizer = torch.optim.AdamW(
                    build_optimizer_grouped_parameters(
                        model, learning_rate, WEIGHT_DECAY, llrd_decay
                    ),
                    lr=learning_rate,
                )
                total_steps = max(
                    math.ceil(len(train_loader) / grad_accum) * EPOCHS, 1
                )
                scheduler = get_linear_schedule_with_warmup(
                    optimizer, max(int(total_steps * 0.1), 1), total_steps
                )
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                for epoch in range(1, EPOCHS + 1):
                    model.train()
                    sums = {"loss": 0.0, "mse": 0.0, "bce": 0.0, "rank": 0.0}
                    rows = 0
                    optimizer.zero_grad(set_to_none=True)
                    for step, batch in enumerate(train_loader):
                        t = batch.pop("targets").to(device)
                        inputs = {k: v.to(device) for k, v in batch.items()}
                        with torch.autocast(
                            device_type=device.type, dtype=torch.float16, enabled=use_amp
                        ):
                            gain_pred, worth_logit = model(**inputs)
                        gain_pred = gain_pred.float()
                        worth_logit = worth_logit.float()
                        mse = torch.nn.functional.mse_loss(gain_pred, t[:, 0])
                        bce = torch.nn.functional.binary_cross_entropy_with_logits(
                            worth_logit, t[:, 1]
                        )
                        rank = ranknet_loss(gain_pred, t[:, 0])
                        loss = mse + BINARY_LOSS_WEIGHT * bce + RANK_LOSS_WEIGHT * rank
                        scaler.scale(loss / grad_accum).backward()
                        n = len(t)
                        rows += n
                        for key, val in (
                            ("loss", loss), ("mse", mse), ("bce", bce), ("rank", rank)
                        ):
                            sums[key] += float(val.detach()) * n
                        if (step + 1) % grad_accum == 0 or step + 1 == len(
                            train_loader
                        ):
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()
                            scheduler.step()
                            optimizer.zero_grad(set_to_none=True)
                    record = {
                        "view": view, "fold": fold, "seed": seed, "epoch": epoch,
                        "train_loss": sums["loss"] / rows,
                        "train_mse": sums["mse"] / rows,
                        "train_bce": sums["bce"] / rows,
                        "train_rank": sums["rank"] / rows,
                    }
                    history.append(record)
                    print(
                        f"{view} fold={fold}/{N_SPLITS} seed={seed} epoch={epoch}/{EPOCHS} "
                        f"loss={record['train_loss']:.5f} mse={record['train_mse']:.5f} "
                        f"rank={record['train_rank']:.5f}"
                    )

                def predict(loader: Any) -> np.ndarray:
                    model.eval()
                    out: list[np.ndarray] = []
                    with torch.inference_mode():
                        for batch in loader:
                            batch.pop("targets", None)
                            inputs = {k: v.to(device) for k, v in batch.items()}
                            with torch.autocast(
                                device_type=device.type, dtype=torch.float16, enabled=use_amp
                            ):
                                g, w = model(**inputs)
                            out.append(
                                torch.stack([g.float(), torch.sigmoid(w.float())], 1).cpu().numpy()
                            )
                    return np.concatenate(out, axis=0)

                valid_preds.append(predict(valid_loader))
                test_preds.append(predict(test_loader))
                del model, optimizer, scheduler, scaler, train_loader, valid_loader, test_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            oof[valid_idx] = np.mean(valid_preds, axis=0)
            test_folds.append(np.mean(test_preds, axis=0))
            print(f"Finished {view} outer fold {fold}.")

        if not np.isfinite(oof).all():
            raise RuntimeError(f"{view} OOF does not cover every training row.")
        results[view] = {
            "oof": oof,
            "test_fold": np.stack(test_folds),
            "test": np.mean(test_folds, axis=0),
        }
        del dataset
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    groups = normalize_title(train["title"])
    groups = groups.where(groups.ne(""), train["id"].astype(str))
    pd.DataFrame(
        {"id": train["id"].astype(str), "fold": fold_ids.astype(int), "group": groups}
    ).to_csv(output_dir / "folds.csv", index=False)
    for view, vals in results.items():
        o = train[["id", "venue", "Label"]].copy()
        o["fold"] = fold_ids.astype(int)
        o["raw_gain"] = vals["oof"][:, 0]
        o["worthwhile_probability"] = vals["oof"][:, 1]
        o.to_csv(output_dir / f"oof_{view}.csv", index=False)
        t = test[["id", "venue"]].copy()
        t["raw_gain"] = vals["test"][:, 0]
        t["worthwhile_probability"] = vals["test"][:, 1]
        t.to_csv(output_dir / f"test_raw_{view}.csv", index=False)
        frames = []
        for fold, p in enumerate(vals["test_fold"], start=1):
            f = test[["id", "venue"]].copy()
            f["fold"] = fold
            f["raw_gain"] = p[:, 0]
            f["worthwhile_probability"] = p[:, 1]
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_csv(
            output_dir / f"test_fold_raw_{view}.csv", index=False
        )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT_ROOT / "data" / "train.csv")
    parser.add_argument("--test", type=Path, default=PROJECT_ROOT / "data" / "Test.csv")
    parser.add_argument(
        "--abstract-matches", type=Path, default=PROJECT_ROOT / "data" / "abstract_matches.csv"
    )
    parser.add_argument(
        "--bge-folds", type=Path, default=PROJECT_ROOT / "references" / "bge_oof_folds.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "experiments" / "aligned_specter_hybrid_oof",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=["title_multiseed", "abstract_multiseed"],
        default=["title_multiseed", "abstract_multiseed"],
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="HF backbone (default allenai/specter2_base; e.g. malteos/scincl).",
    )
    parser.add_argument(
        "--model-revision",
        default=MODEL_REVISION,
        help="HF commit hash, or 'none' for the latest revision.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--llrd-decay", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    model_revision = None if args.model_revision.lower() == "none" else args.model_revision
    missing = [
        str(p)
        for p in (args.train, args.test, args.abstract_matches, args.bge_folds)
        if not p.is_file()
    ]
    if missing:
        parser.error("Required input file(s) not found: " + ", ".join(missing))

    train, test, fold_ids, abstract_map, audit = _load_inputs(
        args.train, args.test, args.abstract_matches, args.bge_folds
    )
    prefixes = pd.concat([train["doi"], test["doi"]]).map(doi_prefix).value_counts()
    print(f"Validated {len(train)} train / {len(test)} test; BGE folds reproduced exactly.")
    print("DOI prefix counts (top 8):", prefixes.head(8).to_dict())
    if args.validate_only:
        return

    run_training(
        train, test, fold_ids, abstract_map, args.output_dir, args.views, args.allow_cpu,
        args.model_name, model_revision,
        args.batch_size, args.grad_accum, args.lr, args.llrd_decay, args.no_amp,
    )
    manifest = {
        "model": args.model_name,
        "model_revision": model_revision,
        "seeds": list(SEEDS),
        "n_splits": N_SPLITS,
        "epochs": EPOCHS,
        "selection_policy": "fixed epochs; no validation-label early stopping or threshold selection",
        "changes_vs_baseline": {
            "loss": "MSE(gain) + 0.2*BCE(worthwhile) + RANK_LOSS_WEIGHT*RankNet(gain diff weighted)",
            "rank_loss_weight": RANK_LOSS_WEIGHT,
            "rank_scale": RANK_SCALE,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.lr,
            "llrd_decay": args.llrd_decay,
            "amp_enabled": not args.no_amp,
            "pooling": "concat(CLS, masked mean)",
            "multi_sample_dropout": list(DROPOUT_RATES),
            "doi_prefix_in_text": True,
            "folds_unchanged": True,
        },
        "views": args.views,
        "abstract_audit": audit,
        "fold_sklearn_version": FOLD_SKLEARN_VERSION,
        "software_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "transformers": importlib.metadata.version("transformers"),
        },
        "data_sha256": {
            "train.csv": _sha256(args.train),
            "Test.csv": _sha256(args.test),
            "abstract_matches.csv": _sha256(args.abstract_matches),
            "bge_oof_folds.csv": _sha256(args.bge_folds),
        },
        "script_sha256": _sha256(Path(__file__).resolve()),
        "outputs": [
            "folds.csv",
            *[f"{p}_{v}.csv" for v in args.views for p in ("oof", "test_raw", "test_fold_raw")],
            "training_history.csv",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()

