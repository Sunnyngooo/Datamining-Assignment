"""Train clean, author-free, multi-backbone scientific encoders with RPS + Abstract Teacher.

Designed to run on Google Colab GPU (T4/L4) on the exact 5 aligned folds,
filtering DOI and normalized-title duplicates from every fold's training set.
No DOI prefix and no author names are ever fed to the encoder, eliminating the
distribution shifts identified in the H1/H2/Hybrid audits.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

BACKBONES = {
    "specter2": "allenai/specter2_base",
    "scincl": "malteos/scincl",
    "scibert": "allenai/scibert_scivocab_uncased",
}
GAIN = np.linspace(0.0, 1.0, 5, dtype=np.float64)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_texts(titles, venues, years):
    out = []
    for t, v, y in zip(titles, venues, years):
        yr = str(int(y)) if (y is not None and not np.isnan(y) and int(y) > 0) else "unknown"
        out.append(f"{str(t).strip()} | Venue: {str(v).strip().upper()} | Year: {yr}")
    return out


class PaperDataset(Dataset):
    def __init__(self, encodings, labels=None, abs_targets=None, abs_mask=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels
        self.abs_targets = abs_targets
        self.abs_mask = abs_mask

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["label"] = self.labels[idx]
            item["abs_target"] = self.abs_targets[idx]
            item["abs_mask"] = self.abs_mask[idx]
        return item


class CleanGradeEncoder(nn.Module):
    def __init__(self, model_name: str, abs_dim: int = 48):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        # Multi-sample dropout on CLS + mean-pooled representation
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.grade_head = nn.Linear(hidden * 2, 5)
        self.abs_head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden * 2, abs_dim))

    def pool(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = out[:, 0]
        mask = attention_mask.unsqueeze(-1).type_as(out)
        mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return torch.cat([cls, mean], dim=-1)

    def forward(self, input_ids, attention_mask, return_abs: bool = False):
        rep = self.pool(input_ids, attention_mask)
        logits = torch.stack([self.grade_head(d(rep)) for d in self.dropouts], dim=0).mean(dim=0)
        if return_abs:
            return logits, self.abs_head(rep)
        return logits


def rps_grade_loss(logits, labels):
    """Ranked Probability Score (2x weight on Label>1 coverage boundary) + CE + Gain MSE."""
    logits = logits.float()
    probs = logits.softmax(dim=1)
    gain_vals = torch.linspace(0.0, 1.0, 5, device=logits.device)
    expected_gain = probs @ gain_vals
    true_gain = labels.float() / 4.0
    gain_mse = F.mse_loss(expected_gain, true_gain)

    threshold = labels[:, None].gt(torch.arange(4, device=logits.device)).float()
    cumulative = 1.0 - probs.cumsum(dim=1)[:, :-1]
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=logits.device)
    rps = ((cumulative - threshold).square() * weights).sum(dim=1).mean() / weights.sum()
    ce = F.cross_entropy(logits, labels)
    return 0.45 * ce + 2.5 * rps + 0.5 * gain_mse


def fit_abstract_pca(abstract_emb, has_abstract, fit_idx, n_components=48):
    """Fit whitened PCA strictly on outer-fold training rows that have verified abstracts."""
    use = has_abstract[fit_idx]
    targets = np.zeros((len(fit_idx), n_components), dtype=np.float32)
    if use.sum() > n_components:
        pca = PCA(n_components=n_components, whiten=True, random_state=42)
        proj = pca.fit_transform(abstract_emb[fit_idx[use]].astype(np.float32))
        targets[use] = np.clip(proj, -4.0, 4.0)
    return targets, use.astype(np.float32)


def train_one_fit(
    model_name,
    tokenizer,
    fit_texts,
    fit_labels,
    fit_abs_targets,
    fit_abs_mask,
    val_texts,
    test_texts,
    *,
    seed,
    epochs,
    batch_size,
    lr,
    abs_weight,
    max_length,
    device,
):
    set_seed(seed)
    fit_enc = tokenizer(fit_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    val_enc = tokenizer(val_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    test_enc = tokenizer(test_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    train_ds = PaperDataset(
        fit_enc,
        torch.as_tensor(fit_labels, dtype=torch.long),
        torch.as_tensor(fit_abs_targets, dtype=torch.float32),
        torch.as_tensor(fit_abs_mask, dtype=torch.float32),
    )
    val_ds = PaperDataset(val_enc)
    test_ds = PaperDataset(test_enc)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = CleanGradeEncoder(model_name, abs_dim=fit_abs_targets.shape[1]).to(device)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            abs_target = batch["abs_target"].to(device, non_blocking=True)
            abs_mask = batch["abs_mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, abs_pred = model(input_ids, attention_mask, return_abs=True)
                loss = rps_grade_loss(logits, labels)
                if abs_weight > 0.0 and abs_mask.sum() > 0:
                    abs_err = (abs_pred.float() - abs_target).square().mean(dim=1)
                    loss = loss + abs_weight * (abs_err * abs_mask).sum() / abs_mask.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    def predict(loader):
        model.eval()
        chunks = []
        with torch.inference_mode():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(input_ids, attention_mask, return_abs=False)
                chunks.append(logits.float().softmax(dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    val_probs = predict(val_loader)
    test_probs = predict(test_loader)
    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_probs, test_probs


class FrozenTeacherHead(nn.Module):
    def __init__(self, in_dim: int, abs_dim: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.grade_head = nn.Linear(128, 5)
        self.abs_head = nn.Linear(128, abs_dim)

    def forward(self, x, return_abs: bool = False):
        h = self.net(x)
        logits = self.grade_head(h)
        if return_abs:
            return logits, self.abs_head(h)
        return logits


def extract_clean_title_embeddings(model_name: str, titles, *, max_length: int = 64, batch_size: int = 64, device):
    """Forward-pass-only CLS+MeanPool embeddings on pure titles (zero author/venue/year leakage)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device).eval()
    texts = [str(t).strip() for t in titles]
    order = np.argsort([len(t) for t in texts], kind="stable")
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = encoder(**enc).last_hidden_state
            cls = out[:, 0]
            mask = enc["attention_mask"].unsqueeze(-1).type_as(out)
            mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            rep = torch.cat([cls, mean], dim=-1).float().cpu().numpy()
            chunks.append(rep)
    packed = np.concatenate(chunks, axis=0)
    embs = np.empty_like(packed, dtype=np.float32)
    embs[order] = packed
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-6)
    del encoder
    return embs


def train_cpu_fast_backbone(
    bb: str,
    model_name: str,
    train_titles,
    test_titles,
    train_venues,
    test_venues,
    train_years,
    test_years,
    train_labels,
    train_doi_keys,
    train_title_keys,
    folds,
    abstract_emb,
    has_abstract,
    *,
    seeds,
    abs_weight: float,
    device,
):
    """Fast CPU-viable path: clean title-only frozen embeddings + multi-seed RPS + Abstract-Teacher MLP."""
    t0 = time.time()
    all_titles = np.concatenate([train_titles, test_titles])
    all_embs = extract_clean_title_embeddings(model_name, all_titles, max_length=64, batch_size=64, device=device)
    print(f"[{bb}] Extracted clean title embeddings {all_embs.shape} in {time.time() - t0:.1f}s", flush=True)

    n_train = len(train_titles)
    tr_emb, te_emb = all_embs[:n_train], all_embs[n_train:]
    all_meta_df = pd.get_dummies(
        pd.DataFrame({
            "venue": np.concatenate([train_venues, test_venues]),
            "year": np.concatenate([train_years, test_years]).astype(float),
        }),
        columns=["venue"],
        dtype=np.float32,
    ).fillna(0.0)
    meta_all = all_meta_df.to_numpy(dtype=np.float32)
    tr_meta, te_meta = meta_all[:n_train], meta_all[n_train:]

    oof_seeds = np.full((len(seeds), n_train, 5), np.nan, dtype=np.float32)
    test_seeds = np.full((len(seeds), 5, len(test_titles), 5), np.nan, dtype=np.float32)

    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        held_dois = set(train_doi_keys[held]) - {""}
        held_titles = set(train_title_keys[held]) - {""}
        dup = np.array(
            [(d in held_dois) or (t in held_titles) for d, t in zip(train_doi_keys, train_title_keys)],
            dtype=bool,
        )
        fit = np.flatnonzero((folds != fold) & ~dup)
        fit_abs, fit_mask = fit_abstract_pca(abstract_emb, has_abstract, fit, n_components=48)

        # Center and scale strictly on outer-fold fit rows
        emb_mean = tr_emb[fit].mean(axis=0, keepdims=True)
        emb_scale = float(np.sqrt(np.mean((tr_emb[fit] - emb_mean) ** 2))) + 1e-6
        meta_mean = tr_meta[fit].mean(axis=0, keepdims=True)
        meta_std = tr_meta[fit].std(axis=0, keepdims=True) + 1e-6

        x_fit = np.column_stack([(tr_emb[fit] - emb_mean) / emb_scale, 2.0 * (tr_meta[fit] - meta_mean) / meta_std]).astype(np.float32)
        x_val = np.column_stack([(tr_emb[held] - emb_mean) / emb_scale, 2.0 * (tr_meta[held] - meta_mean) / meta_std]).astype(np.float32)
        x_tst = np.column_stack([(te_emb - emb_mean) / emb_scale, 2.0 * (te_meta - meta_mean) / meta_std]).astype(np.float32)

        xf_t = torch.as_tensor(x_fit, device=device)
        yf_t = torch.as_tensor(train_labels[fit], dtype=torch.long, device=device)
        af_t = torch.as_tensor(fit_abs, dtype=torch.float32, device=device)
        mf_t = torch.as_tensor(fit_mask, dtype=torch.float32, device=device)
        xv_t = torch.as_tensor(x_val, device=device)
        xt_t = torch.as_tensor(x_tst, device=device)

        for s_idx, seed in enumerate(seeds):
            set_seed(seed + 1000 * fold)
            head = FrozenTeacherHead(x_fit.shape[1], abs_dim=fit_abs.shape[1]).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.02)
            head.train()
            for _ in range(24):
                perm = torch.randperm(len(xf_t), device=device)
                for b_idx in perm.split(96):
                    logits, abs_pred = head(xf_t[b_idx], return_abs=True)
                    loss = rps_grade_loss(logits, yf_t[b_idx])
                    if abs_weight > 0.0 and mf_t[b_idx].sum() > 0:
                        err = (abs_pred - af_t[b_idx]).square().mean(dim=1)
                        loss = loss + abs_weight * (err * mf_t[b_idx]).sum() / mf_t[b_idx].sum().clamp_min(1.0)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            head.eval()
            with torch.inference_mode():
                oof_seeds[s_idx, held] = head(xv_t).softmax(dim=1).cpu().numpy()
                test_seeds[s_idx, fold - 1] = head(xt_t).softmax(dim=1).cpu().numpy()

        fold_gain = oof_seeds[:, held].mean(axis=0) @ GAIN
        fold_auc = roc_auc_score(train_labels[held] > 0, fold_gain)
        print(f"[{bb}-cpu] fold {fold}/5 | fit={len(fit)} val={len(held)} | val_AUC={fold_auc:.4f}", flush=True)

    return oof_seeds, test_seeds, all_embs.astype(np.float16)


def within_vy_pairwise(venues, years, labels, scores):
    df = pd.DataFrame({"venue": venues, "year": years, "y": labels, "s": scores})
    correct = total = 0
    for (_, _), grp in df.groupby(["venue", "year"]):
        if len(grp) < 2:
            continue
        yi = grp.y.to_numpy()
        si = grp.s.to_numpy()
        mask = (yi[:, None] - yi[None, :]) > 0
        if not mask.any():
            continue
        diff_s = si[:, None] - si[None, :]
        correct += (diff_s[mask] > 0).sum() + 0.5 * (diff_s[mask] == 0).sum()
        total += mask.sum()
    return float(correct / total) if total else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", default=["specter2", "scincl", "scibert"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--abs-weight", type=float, default=0.35)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--cpu-fast", action="store_true", help="Fast CPU mode: clean frozen title embeddings + multi-seed RPS Abstract-Teacher MLP")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cpu_fast = args.cpu_fast or (device.type == "cpu")
    if device.type == "cpu":
        import os
        torch.set_num_threads(max(1, os.cpu_count() or 2))
    print(f"Device: {device} | Mode: {'cpu-fast' if use_cpu_fast else 'gpu-full'} | Backbones: {args.backbones} | Seeds: {args.seeds}", flush=True)

    with np.load(args.input, allow_pickle=False) as bundle:
        train_ids = bundle["train_ids"].astype(str)
        train_titles = bundle["train_title"].astype(str)
        train_venues = bundle["train_venue"].astype(str)
        train_years = bundle["train_year"].astype(np.int32)
        train_title_keys = bundle["train_title_key"].astype(str)
        train_doi_keys = bundle["train_doi_key"].astype(str)
        train_labels = bundle["train_label"].astype(np.int64) - 1  # 0..4
        folds = bundle["folds"].astype(np.int32)
        abstract_emb = bundle["abstract_emb"].astype(np.float32)
        has_abstract = bundle["has_abstract"].astype(bool)

        test_ids = bundle["test_ids"].astype(str)
        test_titles = bundle["test_title"].astype(str)
        test_venues = bundle["test_venue"].astype(str)
        test_years = bundle["test_year"].astype(np.int32)

    train_texts = format_texts(train_titles, train_venues, train_years)
    test_texts = format_texts(test_titles, test_venues, test_years)
    tv_mask = np.isin(train_venues, np.unique(test_venues))
    cl_mask = np.isin(train_venues, ["cav", "lics"])

    summary_rows = []
    for bb in args.backbones:
        out_path = args.output / f"{bb}_predictions.npz"
        if out_path.is_file():
            print(f"[{bb}] Already completed at {out_path}, loading summary...", flush=True)
            with np.load(out_path, allow_pickle=False) as saved:
                oof_mean = saved["oof_mean"]
        else:
            model_name = BACKBONES[bb]
            t0 = time.time()
            extra_arrays = {}
            if use_cpu_fast:
                cpu_seeds = list(args.seeds) if len(args.seeds) >= 6 else [42, 123, 456, 789, 1001, 1002, 1003, 1004, 1005, 1006]
                oof_seeds, test_seeds, clean_embs = train_cpu_fast_backbone(
                    bb,
                    model_name,
                    train_titles,
                    test_titles,
                    train_venues,
                    test_venues,
                    train_years,
                    test_years,
                    train_labels,
                    train_doi_keys,
                    train_title_keys,
                    folds,
                    abstract_emb,
                    has_abstract,
                    seeds=cpu_seeds,
                    abs_weight=args.abs_weight,
                    device=device,
                )
                extra_arrays["clean_title_embeddings"] = clean_embs
                used_seeds = cpu_seeds
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                oof_seeds = np.full((len(args.seeds), len(train_ids), 5), np.nan, dtype=np.float32)
                test_seeds = np.full((len(args.seeds), 5, len(test_ids), 5), np.nan, dtype=np.float32)
                for fold in range(1, 6):
                    held = np.flatnonzero(folds == fold)
                    held_dois = set(train_doi_keys[held]) - {""}
                    held_titles = set(train_title_keys[held]) - {""}
                    dup = np.array(
                        [(d in held_dois) or (t in held_titles) for d, t in zip(train_doi_keys, train_title_keys)],
                        dtype=bool,
                    )
                    fit = np.flatnonzero((folds != fold) & ~dup)
                    fit_abs, fit_mask = fit_abstract_pca(abstract_emb, has_abstract, fit, n_components=48)
                    fit_texts = [train_texts[i] for i in fit]
                    val_texts = [train_texts[i] for i in held]
                    f_start = time.time()
                    for s_idx, seed in enumerate(args.seeds):
                        vp, tp = train_one_fit(
                            model_name,
                            tokenizer,
                            fit_texts,
                            train_labels[fit],
                            fit_abs,
                            fit_mask,
                            val_texts,
                            test_texts,
                            seed=seed + 1000 * fold,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            lr=args.lr,
                            abs_weight=args.abs_weight,
                            max_length=args.max_length,
                            device=device,
                        )
                        oof_seeds[s_idx, held] = vp
                        test_seeds[s_idx, fold - 1] = tp
                    fold_gain = oof_seeds[:, held].mean(axis=0) @ GAIN
                    fold_auc = roc_auc_score(train_labels[held] > 0, fold_gain)
                    print(
                        f"[{bb}] fold {fold}/5 | fit={len(fit)} val={len(held)} | "
                        f"val_AUC={fold_auc:.4f} | {time.time() - f_start:.1f}s",
                        flush=True,
                    )
                used_seeds = list(args.seeds)
            oof_mean = oof_seeds.mean(axis=0)
            test_folds_mean = test_seeds.mean(axis=0)  # (5, n_test, 5)
            np.savez_compressed(
                out_path,
                backbone=bb,
                model_name=model_name,
                mode="cpu_fast" if use_cpu_fast else "gpu_full",
                seeds=np.array(used_seeds, dtype=np.int32),
                train_ids=train_ids,
                test_ids=test_ids,
                folds=folds,
                oof_seeds=oof_seeds,
                oof_mean=oof_mean,
                test_folds_mean=test_folds_mean,
                test_mean=test_folds_mean.mean(axis=0),
                **extra_arrays,
            )
            print(f"[{bb}] Saved {out_path} in {(time.time() - t0)/60:.1f}m", flush=True)

        gain = oof_mean @ GAIN
        auc_tv = roc_auc_score(train_labels[tv_mask] > 0, gain[tv_mask])
        vy_tv = within_vy_pairwise(train_venues[tv_mask], train_years[tv_mask], train_labels[tv_mask] + 1, gain[tv_mask])
        vy_cl = within_vy_pairwise(train_venues[cl_mask], train_years[cl_mask], train_labels[cl_mask] + 1, gain[cl_mask])
        row = dict(backbone=bb, auc_tv=auc_tv, vy_pair_tv=vy_tv, vy_pair_cl=vy_cl)
        summary_rows.append(row)
        print(f"[{bb}] SUMMARY: AUC(TV)={auc_tv:.5f} | VY-Pair(TV)={vy_tv:.5f} | VY-Pair(CL)={vy_cl:.5f}", flush=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output / "summary.csv", index=False)
    meta = dict(
        backbones=args.backbones,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        abs_weight=args.abs_weight,
        max_length=args.max_length,
        input_sha256=sha256(args.input.read_bytes()).hexdigest(),
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
