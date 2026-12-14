"""Clean, author-free training of RoBERTa-Large (355M) and BGE-M3 (568M XLM-RoBERTa) with RPS + Abstract Teacher.

Adds Family #9 and #10 for Final-Day 10-Family Consensus on top of Rank #4 0.67723:
- FacebookAI/roberta-large: 355M 24-layer RoBERTa Byte-BPE (3x larger than CS-RoBERTa)
- BAAI/bge-m3: 568M 24-layer XLM-RoBERTa SentencePiece dense retriever (3rd distinct tokenizer family)

Anti-overfit protocol (identical to all 8 previous families):
- max_length=96 (pure Title | Venue | Year, NO authors, NO DOI prefix)
- LLRD 0.92 for 24-layer encoders, RPS (2x at Label > 1) + CE + Gain MSE + Abstract-PCA48 Teacher
- Exact 5 aligned folds, filtering DOI and normalized-title duplicates
- Uses grad_accum=2 with batch=8 for 568M BGE-M3 for safe VRAM on 15-16GB T4/P100 GPUs.
"""

import argparse
from hashlib import sha256
import json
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

MODELS = {
    "roberta_large": {
        "name": "FacebookAI/roberta-large",
        "prefix": "",
        "lr": 1.2e-5,
        "llrd": 0.92,
        "batch": 16,
        "grad_accum": 1,
    },
    "bge_m3": {
        "name": "BAAI/bge-m3",
        "prefix": "",
        "lr": 1.2e-5,
        "llrd": 0.92,
        "batch": 8,
        "grad_accum": 2,
    },
}
GAIN = np.linspace(0.0, 1.0, 5, dtype=np.float64)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_texts(titles, venues, years, prefix=""):
    out = []
    for t, v, y in zip(titles, venues, years):
        yr = str(int(y)) if (y is not None and int(y) > 0) else "unknown"
        out.append(f"{prefix}{str(t).strip()} | Venue: {str(v).strip().upper()} | Year: {yr}")
    return out


class PaperDataset(Dataset):
    def __init__(self, enc, labels=None, abs_t=None, abs_m=None):
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels
        self.abs_t = abs_t
        self.abs_m = abs_m

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
            item["abs_t"] = self.abs_t[idx]
            item["abs_m"] = self.abs_m[idx]
        return item


class CleanTeacherEncoder(nn.Module):
    def __init__(self, model_name: str, abs_dim: int = 48):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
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


def build_llrd_groups(model: CleanTeacherEncoder, base_lr: float, llrd: float, wd: float = 0.01):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    num_layers = model.encoder.config.num_hidden_layers
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        w = 0.0 if any(nd in name for nd in no_decay) else wd
        if name.startswith(("grade_head", "abs_head")):
            lr = base_lr * 3.0
        elif "embeddings" in name:
            lr = base_lr * (llrd ** (num_layers + 1))
        elif ".layer." in name:
            layer_idx = int(name.split(".layer.")[1].split(".")[0])
            lr = base_lr * (llrd ** (num_layers - layer_idx))
        else:
            lr = base_lr
        groups.setdefault((round(lr, 10), w), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": w} for (lr, w), ps in groups.items()]


def rps_loss(logits, labels):
    logits = logits.float()
    probs = logits.softmax(dim=1)
    gain_vals = torch.linspace(0.0, 1.0, 5, device=logits.device)
    gain_mse = F.mse_loss(probs @ gain_vals, labels.float() / 4.0)
    threshold = labels[:, None].gt(torch.arange(4, device=logits.device)).float()
    cumulative = 1.0 - probs.cumsum(dim=1)[:, :-1]
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=logits.device)
    rps = ((cumulative - threshold).square() * weights).sum(dim=1).mean() / weights.sum()
    return 0.45 * F.cross_entropy(logits, labels) + 2.5 * rps + 0.5 * gain_mse


def fit_abs_pca(abstract_emb, has_abstract, fit_idx, n_components=48):
    use = has_abstract[fit_idx]
    targets = np.zeros((len(fit_idx), n_components), dtype=np.float32)
    if use.sum() > n_components:
        proj = PCA(n_components=n_components, whiten=True, random_state=42).fit_transform(
            abstract_emb[fit_idx[use]].astype(np.float32)
        )
        targets[use] = np.clip(proj, -4.0, 4.0)
    return targets, use.astype(np.float32)


def train_one(cfg, tokenizer, fit_txt, fit_y, fit_abs, fit_m, val_txt, test_txt, *, seed, epochs, abs_w, max_len, device):
    set_seed(seed)
    fit_enc = tokenizer(fit_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    val_enc = tokenizer(val_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    test_enc = tokenizer(test_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    gen = torch.Generator()
    gen.manual_seed(seed)
    tr_loader = DataLoader(
        PaperDataset(fit_enc, torch.as_tensor(fit_y, dtype=torch.long), torch.as_tensor(fit_abs), torch.as_tensor(fit_m)),
        batch_size=cfg["batch"], shuffle=True, generator=gen,
    )
    va_loader = DataLoader(PaperDataset(val_enc), batch_size=32, shuffle=False)
    te_loader = DataLoader(PaperDataset(test_enc), batch_size=32, shuffle=False)

    model = CleanTeacherEncoder(cfg["name"], abs_dim=fit_abs.shape[1]).to(device)
    optimizer = torch.optim.AdamW(build_llrd_groups(model, cfg["lr"], cfg["llrd"]))
    accum = cfg.get("grad_accum", 1)
    steps_per_epoch = (len(tr_loader) + accum - 1) // accum
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(tr_loader, 1):
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            at = batch["abs_t"].to(device, non_blocking=True)
            am = batch["abs_m"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits, ap = model(ids, mask, return_abs=True)
                loss = rps_loss(logits, y)
                if abs_w > 0 and am.sum() > 0:
                    err = (ap.float() - at).square().mean(dim=1)
                    loss = loss + abs_w * (err * am).sum() / am.sum().clamp_min(1.0)
                loss = loss / accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if step % accum == 0 or step == len(tr_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

    def predict(loader):
        model.eval()
        out = []
        with torch.inference_mode():
            for batch in loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model(ids, mask, return_abs=False)
                out.append(logits.float().softmax(dim=1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    vp, tp = predict(va_loader), predict(te_loader)
    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return vp, tp


def vy_pair(venues, years, labels, scores):
    df = pd.DataFrame({"venue": venues, "year": years, "y": labels, "s": scores})
    c = t = 0.0
    for (_, _), grp in df.groupby(["venue", "year"]):
        if len(grp) < 2:
            continue
        yi, si = grp.y.to_numpy(), grp.s.to_numpy()
        m = (yi[:, None] - yi[None, :]) > 0
        if not m.any():
            continue
        ds = si[:, None] - si[None, :]
        c += float((ds[m] > 0).sum()) + 0.5 * float((ds[m] == 0).sum())
        t += float(m.sum())
    return c / t if t else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["roberta_large", "bge_m3"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--abs-weight", type=float, default=0.35)
    parser.add_argument("--max-length", type=int, default=96)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU required (Kaggle T4/P100 or Colab L4/T4).")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Models: {args.models} | Seeds: {args.seeds}", flush=True)

    with np.load(args.input, allow_pickle=False) as b:
        tr_ids = b["train_ids"].astype(str)
        tr_titles = b["train_title"].astype(str)
        tr_venues = b["train_venue"].astype(str)
        tr_years = b["train_year"].astype(np.int32)
        tr_tkeys = b["train_title_key"].astype(str)
        tr_dkeys = b["train_doi_key"].astype(str)
        tr_labels = b["train_label"].astype(np.int64) - 1
        folds = b["folds"].astype(np.int32)
        abs_emb = b["abstract_emb"].astype(np.float32)
        has_abs = b["has_abstract"].astype(bool)

        te_ids = b["test_ids"].astype(str)
        te_titles = b["test_title"].astype(str)
        te_venues = b["test_venue"].astype(str)
        te_years = b["test_year"].astype(np.int32)

    tv_mask = np.isin(tr_venues, np.unique(te_venues))
    cl_mask = np.isin(tr_venues, ["cav", "lics"])

    rows = []
    for key in args.models:
        out_path = args.output / f"{key}_predictions.npz"
        if out_path.is_file():
            print(f"[{key}] Already completed, loading...", flush=True)
            with np.load(out_path, allow_pickle=False) as d:
                oof_mean = d["oof_mean"]
        else:
            cfg = MODELS[key]
            tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
            tr_txt = format_texts(tr_titles, tr_venues, tr_years, prefix=cfg["prefix"])
            te_txt = format_texts(te_titles, te_venues, te_years, prefix=cfg["prefix"])
            oof_s = np.full((len(args.seeds), len(tr_ids), 5), np.nan, dtype=np.float32)
            te_s = np.full((len(args.seeds), 5, len(te_ids), 5), np.nan, dtype=np.float32)
            t0 = time.time()
            for fold in range(1, 6):
                held = np.flatnonzero(folds == fold)
                h_d, h_t = set(tr_dkeys[held]) - {""}, set(tr_tkeys[held]) - {""}
                dup = np.array([(d in h_d) or (t in h_t) for d, t in zip(tr_dkeys, tr_tkeys)], dtype=bool)
                fit = np.flatnonzero((folds != fold) & ~dup)
                fit_abs, fit_m = fit_abs_pca(abs_emb, has_abs, fit, n_components=48)
                f_start = time.time()
                for si, seed in enumerate(args.seeds):
                    vp, tp = train_one(
                        cfg, tokenizer, [tr_txt[i] for i in fit], tr_labels[fit], fit_abs, fit_m,
                        [tr_txt[i] for i in held], te_txt,
                        seed=seed + 1000 * fold, epochs=args.epochs, abs_w=args.abs_weight,
                        max_len=args.max_length, device=device,
                    )
                    oof_s[si, held] = vp
                    te_s[si, fold - 1] = tp
                fg = oof_s[:, held].mean(0) @ GAIN
                print(f"[{key}] fold {fold}/5 | fit={len(fit)} val={len(held)} | AUC={roc_auc_score(tr_labels[held] > 0, fg):.4f} | {time.time() - f_start:.1f}s", flush=True)
            oof_mean = oof_s.mean(0)
            te_folds = te_s.mean(0)
            np.savez_compressed(
                out_path, backbone=key, model_name=cfg["name"], seeds=np.array(args.seeds, dtype=np.int32),
                train_ids=tr_ids, test_ids=te_ids, folds=folds, oof_seeds=oof_s, oof_mean=oof_mean,
                test_folds_mean=te_folds, test_mean=te_folds.mean(0),
            )
            print(f"[{key}] Saved {out_path} in {(time.time() - t0)/60:.1f}m", flush=True)

        g = oof_mean @ GAIN
        rows.append(dict(
            model=key,
            auc_tv=roc_auc_score(tr_labels[tv_mask] > 0, g[tv_mask]),
            vy_pair_tv=vy_pair(tr_venues[tv_mask], tr_years[tv_mask], tr_labels[tv_mask] + 1, g[tv_mask]),
            vy_pair_cl=vy_pair(tr_venues[cl_mask], tr_years[cl_mask], tr_labels[cl_mask] + 1, g[cl_mask]),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(args.output / f"summary_{'_'.join(args.models)}.csv", index=False)
    print(df.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
