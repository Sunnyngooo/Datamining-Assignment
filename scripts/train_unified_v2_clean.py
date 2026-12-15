"""Unified End-to-End Scientific Encoders V2 (ZERO post-hoc calibration!).

Trains 3 strongest scientific/CS encoders directly from train.csv on exact 5 aligned folds:
- allenai/specter2_base (110M)
- malteos/scincl (110M)
- allenai/cs_roberta_base (125M, Byte-BPE CS-domain)

Integrates every empirically proven anti-overfit & metric-aligned technique directly inside training:
1. 50% Author Dropout during training (retains missing-author front-matter signal without memorizing names)
2. 50% Full-Abstract Dropout (max_length=224) during training (native dual-view reading, zero zabs hacks)
3. Unified Competition-Aligned Loss:
   0.40 CE + 2.50 RPS(2x at y>1) + 0.60 Gain MSE + 0.25 In-Batch Same-Venue Pairwise Loss + 0.30 Abstract-PCA48 Teacher
4. LLRD 0.95, 5-rate Multi-Sample Dropout, NO DOI prefix, exact DOI & normalized-title duplicate filtering.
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
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

MODELS = {
    "specter2_v2": {"name": "allenai/specter2_base", "lr": 2.0e-5, "llrd": 0.95, "batch": 16},
    "scincl_v2": {"name": "malteos/scincl", "lr": 2.0e-5, "llrd": 0.95, "batch": 16},
    "cs_roberta_v2": {"name": "allenai/cs_roberta_base", "lr": 2.0e-5, "llrd": 0.95, "batch": 16},
}
GAIN = np.linspace(0.0, 1.0, 5, dtype=np.float64)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_text(title: str, venue: str, year: int, authors: str, abstract: str,
              use_auth: bool, use_abs: bool) -> str:
    yr = str(int(year)) if (year is not None and int(year) > 0) else "unknown"
    parts = [f"{str(title).strip()} | Venue: {str(venue).strip().upper()} | Year: {yr}"]
    if use_auth:
        au = str(authors).strip()
        parts.append(f"Authors: {au if au else 'none'}")
    if use_abs:
        ab = str(abstract).strip()
        if ab:
            parts.append(f"Abstract: {ab}")
    return " | ".join(parts)


class DynamicPaperDataset(Dataset):
    """Applies dynamic 50% author dropout and 50% abstract dropout on every epoch during training."""

    def __init__(self, titles, venues, years, authors, abstracts, has_abs,
                 venue_ids=None, labels=None, abs_t=None, abs_m=None,
                 train_mode=False, auth_drop=0.5, abs_drop=0.5,
                 eval_use_auth=False, eval_use_abs=False):
        self.titles = titles
        self.venues = venues
        self.years = years
        self.authors = authors
        self.abstracts = abstracts
        self.has_abs = has_abs
        self.venue_ids = venue_ids
        self.labels = labels
        self.abs_t = abs_t
        self.abs_m = abs_m
        self.train_mode = train_mode
        self.auth_drop = auth_drop
        self.abs_drop = abs_drop
        self.eval_use_auth = eval_use_auth
        self.eval_use_abs = eval_use_abs

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, idx):
        if self.train_mode:
            use_auth = random.random() >= self.auth_drop
            use_abs = bool(self.has_abs[idx]) and (random.random() >= self.abs_drop)
        else:
            use_auth = self.eval_use_auth
            use_abs = bool(self.has_abs[idx]) and self.eval_use_abs
        txt = make_text(
            self.titles[idx], self.venues[idx], self.years[idx],
            self.authors[idx], self.abstracts[idx], use_auth=use_auth, use_abs=use_abs,
        )
        item = {"text": txt}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
            item["venue_id"] = int(self.venue_ids[idx])
            item["abs_t"] = self.abs_t[idx]
            item["abs_m"] = float(self.abs_m[idx])
        return item


def make_collate(tokenizer, max_len: int):
    def collate(batch):
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True, truncation=True, max_length=max_len, return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["label"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
            enc["venue_id"] = torch.tensor([b["venue_id"] for b in batch], dtype=torch.long)
            enc["abs_t"] = torch.as_tensor(np.stack([b["abs_t"] for b in batch], axis=0), dtype=torch.float32)
            enc["abs_m"] = torch.tensor([b["abs_m"] for b in batch], dtype=torch.float32)
        return enc
    return collate


class UnifiedEncoderV2(nn.Module):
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


def build_llrd_groups(model: UnifiedEncoderV2, base_lr: float, llrd: float, wd: float = 0.01):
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


def unified_loss(logits, labels, venue_ids):
    logits = logits.float()
    probs = logits.softmax(dim=1)
    gain_vals = torch.linspace(0.0, 1.0, 5, device=logits.device)
    pred_g = probs @ gain_vals
    true_g = labels.float() / 4.0

    # 1. Cross-entropy + Gain MSE
    ce = F.cross_entropy(logits, labels)
    gain_mse = F.mse_loss(pred_g, true_g)

    # 2. Weighted Ranked Probability Score (2x weight on y > 1 coverage boundary)
    threshold = labels[:, None].gt(torch.arange(4, device=logits.device)).float()
    cumulative = 1.0 - probs.cumsum(dim=1)[:, :-1]
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=logits.device)
    rps = ((cumulative - threshold).square() * weights).sum(dim=1).mean() / weights.sum()

    # 3. In-Batch Same-Venue Pairwise Margin Loss (upweights y=0 vs y>=1 boundary pairs)
    same_v = venue_ids[:, None].eq(venue_ids[None, :])
    higher = labels[:, None].gt(labels[None, :])
    pair_mask = same_v & higher
    if pair_mask.any():
        diff_g = pred_g[:, None] - pred_g[None, :]
        margin = (true_g[:, None] - true_g[None, :]) * 0.5
        pair_w = torch.where(labels[None, :].eq(0), 2.0, 1.0).expand_as(diff_g)
        pair_loss = (F.softplus((margin - diff_g) * 6.0) * pair_w)[pair_mask].mean()
    else:
        pair_loss = logits.new_tensor(0.0)

    return 0.40 * ce + 2.50 * rps + 0.60 * gain_mse + 0.25 * pair_loss


def fit_abs_pca(abstract_emb, has_abstract, fit_idx, n_components=48):
    use = has_abstract[fit_idx]
    targets = np.zeros((len(fit_idx), n_components), dtype=np.float32)
    if use.sum() > n_components:
        proj = PCA(n_components=n_components, whiten=True, random_state=42).fit_transform(
            abstract_emb[fit_idx[use]].astype(np.float32)
        )
        targets[use] = np.clip(proj, -4.0, 4.0)
    return targets, use.astype(np.float32)


def train_one(cfg, tokenizer, fit_ds, eval_val_dss, eval_test_dss, *, seed, epochs, abs_w, max_len, device):
    set_seed(seed)
    collate = make_collate(tokenizer, max_len)
    gen = torch.Generator()
    gen.manual_seed(seed)
    tr_loader = DataLoader(fit_ds, batch_size=cfg["batch"], shuffle=True, generator=gen, collate_fn=collate)

    model = UnifiedEncoderV2(cfg["name"], abs_dim=fit_ds.abs_t.shape[1]).to(device)
    optimizer = torch.optim.AdamW(build_llrd_groups(model, cfg["lr"], cfg["llrd"]))
    total_steps = len(tr_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    for _ in range(epochs):
        for batch in tr_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            vid = batch["venue_id"].to(device, non_blocking=True)
            at = batch["abs_t"].to(device, non_blocking=True)
            am = batch["abs_m"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits, ap = model(ids, mask, return_abs=True)
                loss = unified_loss(logits, y, vid)
                if abs_w > 0 and am.sum() > 0:
                    err = (ap.float() - at).square().mean(dim=1)
                    loss = loss + abs_w * (err * am).sum() / am.sum().clamp_min(1.0)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

    def predict(ds):
        model.eval()
        loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
        out = []
        with torch.inference_mode():
            for batch in loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model(ids, mask, return_abs=False)
                out.append(logits.float().softmax(dim=1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    val_preds = {k: predict(ds) for k, ds in eval_val_dss.items()}
    test_preds = {k: predict(ds) for k, ds in eval_test_dss.items()}
    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_preds, test_preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["specter2_v2", "scincl_v2", "cs_roberta_v2"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--abs-weight", type=float, default=0.30)
    parser.add_argument("--max-length", type=int, default=224)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU required.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Models: {args.models} | Seeds: {args.seeds} | Epochs: {args.epochs}", flush=True)

    with np.load(args.input, allow_pickle=False) as b:
        tr_ids = b["train_ids"].astype(str)
        tr_titles = b["train_title"].astype(str)
        tr_venues = b["train_venue"].astype(str)
        tr_years = b["train_year"].astype(np.int32)
        tr_authors = b["train_authors"].astype(str)
        tr_abstracts = b["train_abstract"].astype(str)
        tr_has_abs = b["train_has_abs"].astype(bool)
        tr_tkeys = b["train_title_key"].astype(str)
        tr_dkeys = b["train_doi_key"].astype(str)
        tr_labels = b["train_label"].astype(np.int64) - 1
        folds = b["folds"].astype(np.int32)
        abs_emb = b["abstract_emb"].astype(np.float32)
        has_abs_emb = b["has_abstract"].astype(bool)

        te_ids = b["test_ids"].astype(str)
        te_titles = b["test_title"].astype(str)
        te_venues = b["test_venue"].astype(str)
        te_years = b["test_year"].astype(np.int32)
        te_authors = b["test_authors"].astype(str)
        te_abstracts = b["test_abstract"].astype(str)
        te_has_abs = b["test_has_abs"].astype(bool)

    uniq_v = sorted(set(tr_venues))
    v_to_id = {v: i for i, v in enumerate(uniq_v)}
    tr_vids = np.array([v_to_id[v] for v in tr_venues], dtype=np.int64)
    tv_mask = np.isin(tr_venues, np.unique(te_venues))

    views = [
        ("t_noauth", False, False),
        ("t_auth", True, False),
        ("d_noauth", False, True),
        ("d_auth", True, True),
    ]

    rows = []
    for key in args.models:
        out_path = args.output / f"{key}_unified.npz"
        if out_path.is_file():
            print(f"[{key}] Already completed, loading...", flush=True)
            with np.load(out_path, allow_pickle=False) as d:
                oof_d = {v: d[f"oof_{v}"] for v, _, _ in views}
        else:
            cfg = MODELS[key]
            tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
            oof_s = {v: np.full((len(args.seeds), len(tr_ids), 5), np.nan, dtype=np.float32) for v, _, _ in views}
            te_s = {v: np.full((len(args.seeds), 5, len(te_ids), 5), np.nan, dtype=np.float32) for v, _, _ in views}
            eval_test_dss = {
                v: DynamicPaperDataset(te_titles, te_venues, te_years, te_authors, te_abstracts, te_has_abs,
                                       train_mode=False, eval_use_auth=ua, eval_use_abs=ub)
                for v, ua, ub in views
            }
            t0 = time.time()
            for fold in range(1, 6):
                held = np.flatnonzero(folds == fold)
                h_d, h_t = set(tr_dkeys[held]) - {""}, set(tr_tkeys[held]) - {""}
                dup = np.array([(d in h_d) or (t in h_t) for d, t in zip(tr_dkeys, tr_tkeys)], dtype=bool)
                fit = np.flatnonzero((folds != fold) & ~dup)
                fit_abs, fit_m = fit_abs_pca(abs_emb, has_abs_emb, fit, n_components=48)
                fit_ds = DynamicPaperDataset(
                    tr_titles[fit], tr_venues[fit], tr_years[fit], tr_authors[fit], tr_abstracts[fit], tr_has_abs[fit],
                    venue_ids=tr_vids[fit], labels=tr_labels[fit], abs_t=fit_abs, abs_m=fit_m,
                    train_mode=True, auth_drop=0.5, abs_drop=0.5,
                )
                eval_val_dss = {
                    v: DynamicPaperDataset(tr_titles[held], tr_venues[held], tr_years[held], tr_authors[held],
                                           tr_abstracts[held], tr_has_abs[held],
                                           train_mode=False, eval_use_auth=ua, eval_use_abs=ub)
                    for v, ua, ub in views
                }
                f_start = time.time()
                for si, seed in enumerate(args.seeds):
                    vp, tp = train_one(
                        cfg, tokenizer, fit_ds, eval_val_dss, eval_test_dss,
                        seed=seed + 1000 * fold, epochs=args.epochs, abs_w=args.abs_weight,
                        max_len=args.max_length, device=device,
                    )
                    for v, _, _ in views:
                        oof_s[v][si, held] = vp[v]
                        te_s[v][si, fold - 1] = tp[v]
                auc_t = roc_auc_score(tr_labels[held] > 0, oof_s["t_auth"][:, held].mean(0) @ GAIN)
                auc_d = roc_auc_score(tr_labels[held] > 0, oof_s["d_auth"][:, held].mean(0) @ GAIN)
                print(f"[{key}] fold {fold}/5 | fit={len(fit)} val={len(held)} | AUC(t_auth)={auc_t:.4f} AUC(d_auth)={auc_d:.4f} | {time.time() - f_start:.1f}s", flush=True)

            oof_d = {v: oof_s[v].mean(0) for v, _, _ in views}
            save_dict = dict(
                backbone=key, model_name=cfg["name"], seeds=np.array(args.seeds, dtype=np.int32),
                train_ids=tr_ids, test_ids=te_ids, folds=folds,
                train_has_abs=tr_has_abs, test_has_abs=te_has_abs,
            )
            for v, _, _ in views:
                save_dict[f"oof_{v}"] = oof_d[v]
                save_dict[f"test_{v}"] = te_s[v].mean(0).mean(0)
            np.savez_compressed(out_path, **save_dict)
            print(f"[{key}] Saved {out_path} in {(time.time() - t0)/60:.1f}m", flush=True)

        row = {"model": key}
        for v, _, _ in views:
            row[f"auc_{v}"] = roc_auc_score(tr_labels[tv_mask] > 0, (oof_d[v] @ GAIN)[tv_mask])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.output / f"summary_{'_'.join(args.models)}.csv", index=False)
    print(df.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
