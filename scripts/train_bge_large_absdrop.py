"""Direction B: Full-Abstract (256-token) Dual-View Fine-Tuning with 50% Abstract Dropout + RPS.

Trains two complementary backbones on the exact 5 aligned folds (filtering DOI and
normalized-title duplicates, with ZERO author names and ZERO DOI prefix):
  1. BAAI/bge-large-en-v1.5 (335M, 24 layers, LLRD 0.92, gradient checkpointing)
  2. allenai/specter2_base  (110M, 12 layers, full 256-token abstract)

During training, papers with verified abstracts receive Title+Abstract 50% of the time
and Title-only 50% of the time. At inference, every paper is scored on BOTH:
  - title_view: Title | Venue | Year (uniform across 100% of train/test)
  - abs_view:   Title | Venue | Year | Abstract: ... (identical to title_view when no verified abstract)
This yields both a strong 335M clean title model AND a zero-shift same-model full-abstract delta.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODELS = {
    "bge_large": {"name": "BAAI/bge-large-en-v1.5", "lr": 1.5e-5, "llrd": 0.92, "micro_batch": 8, "accum": 2},
    "specter2_fullabs": {"name": "allenai/specter2_base", "lr": 2.0e-5, "llrd": 0.95, "micro_batch": 16, "accum": 1},
}
GAIN = np.linspace(0.0, 1.0, 5, dtype=np.float64)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_title_texts(titles, venues, years):
    out = []
    for t, v, y in zip(titles, venues, years):
        yr = str(int(y)) if (y is not None and int(y) > 0) else "unknown"
        out.append(f"{str(t).strip()} | Venue: {str(v).strip().upper()} | Year: {yr}")
    return out


def make_abs_texts(title_texts, abstracts, has_abs):
    out = []
    for base, ab, ok in zip(title_texts, abstracts, has_abs):
        if bool(ok) and str(ab).strip():
            out.append(f"{base} | Abstract: {str(ab).strip()}")
        else:
            out.append(base)
    return out


class DualViewTrainDataset(Dataset):
    def __init__(self, title_texts, abs_texts, has_abs, labels, drop_prob=0.5):
        self.title_texts = title_texts
        self.abs_texts = abs_texts
        self.has_abs = has_abs
        self.labels = labels
        self.drop_prob = drop_prob

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        use_abs = bool(self.has_abs[idx]) and (random.random() >= self.drop_prob)
        text = self.abs_texts[idx] if use_abs else self.title_texts[idx]
        return text, int(self.labels[idx])


class InferenceDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]


class DualViewGradeEncoder(nn.Module):
    def __init__(self, model_name: str, grad_checkpoint: bool = True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        if grad_checkpoint and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(hidden * 2, 5)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = out[:, 0]
        mask = attention_mask.unsqueeze(-1).type_as(out)
        mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        rep = torch.cat([cls, mean], dim=-1)
        return torch.stack([self.head(d(rep)) for d in self.dropouts], dim=0).mean(dim=0)


def build_llrd_param_groups(model: DualViewGradeEncoder, base_lr: float, llrd: float, weight_decay: float = 0.01):
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    num_layers = model.encoder.config.num_hidden_layers
    groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        if name.startswith("head"):
            lr = base_lr * 3.0
        elif "embeddings" in name:
            lr = base_lr * (llrd ** (num_layers + 1))
        elif "encoder.layer." in name:
            layer_idx = int(name.split("encoder.layer.")[1].split(".")[0])
            lr = base_lr * (llrd ** (num_layers - layer_idx))
        else:
            lr = base_lr
        key = (round(lr, 10), wd)
        groups.setdefault(key, []).append(param)

    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def rps_grade_loss(logits, labels):
    logits = logits.float()
    probs = logits.softmax(dim=1)
    gain_vals = torch.linspace(0.0, 1.0, 5, device=logits.device)
    gain_mse = F.mse_loss(probs @ gain_vals, labels.float() / 4.0)
    threshold = labels[:, None].gt(torch.arange(4, device=logits.device)).float()
    cumulative = 1.0 - probs.cumsum(dim=1)[:, :-1]
    weights = torch.tensor([2.0, 1.0, 1.0, 1.0], device=logits.device)
    rps = ((cumulative - threshold).square() * weights).sum(dim=1).mean() / weights.sum()
    return 0.45 * F.cross_entropy(logits, labels) + 2.5 * rps + 0.5 * gain_mse


def train_and_predict_fit(
    cfg,
    tokenizer,
    fit_t,
    fit_a,
    fit_has,
    fit_y,
    val_t,
    val_a,
    test_t,
    test_a,
    *,
    seed,
    epochs,
    max_length,
    device,
):
    set_seed(seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    def collate_train(batch):
        texts, ys = zip(*batch)
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(ys, dtype=torch.long)
        return enc

    def collate_eval(texts):
        return tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    train_ds = DualViewTrainDataset(fit_t, fit_a, fit_has, fit_y, drop_prob=0.5)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["micro_batch"], shuffle=True, generator=gen, collate_fn=collate_train)

    model = DualViewGradeEncoder(cfg["name"], grad_checkpoint=use_amp).to(device)
    param_groups = build_llrd_param_groups(model, cfg["lr"], cfg["llrd"])
    optimizer = torch.optim.AdamW(param_groups)
    accum = cfg["accum"]
    opt_steps = ((len(train_loader) + accum - 1) // accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * opt_steps), opt_steps)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(input_ids, attention_mask)
                loss = rps_grade_loss(logits, labels) / accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if step % accum == 0 or step == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

    def predict_texts(texts):
        model.eval()
        loader = DataLoader(InferenceDataset(texts), batch_size=32, shuffle=False, collate_fn=collate_eval)
        chunks = []
        with torch.inference_mode():
            for batch in loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    logits = model(input_ids, attention_mask)
                chunks.append(logits.float().softmax(dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32)

    val_t_p = predict_texts(val_t)
    val_a_p = predict_texts(val_a)
    test_t_p = predict_texts(test_t)
    test_a_p = predict_texts(test_a)

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_t_p, val_a_p, test_t_p, test_a_p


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
    parser.add_argument("--models", nargs="+", default=["bge_large", "specter2_fullabs"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Direction B requires a Colab GPU (T4/L4/A100).")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Models: {args.models} | Seeds: {args.seeds} | MaxLen: {args.max_length}", flush=True)

    with np.load(args.input, allow_pickle=False) as b:
        tr_ids = b["train_ids"].astype(str)
        tr_titles = b["train_title"].astype(str)
        tr_venues = b["train_venue"].astype(str)
        tr_years = b["train_year"].astype(np.int32)
        tr_tkeys = b["train_title_key"].astype(str)
        tr_dkeys = b["train_doi_key"].astype(str)
        tr_labels = b["train_label"].astype(np.int64) - 1
        tr_abs = b["train_abstract"].astype(str)
        tr_has = b["train_has_abs"].astype(bool)
        folds = b["folds"].astype(np.int32)

        te_ids = b["test_ids"].astype(str)
        te_titles = b["test_title"].astype(str)
        te_venues = b["test_venue"].astype(str)
        te_years = b["test_year"].astype(np.int32)
        te_abs = b["test_abstract"].astype(str)
        te_has = b["test_has_abs"].astype(bool)

    tr_t_txt = make_title_texts(tr_titles, tr_venues, tr_years)
    tr_a_txt = make_abs_texts(tr_t_txt, tr_abs, tr_has)
    te_t_txt = make_title_texts(te_titles, te_venues, te_years)
    te_a_txt = make_abs_texts(te_t_txt, te_abs, te_has)

    tv_mask = np.isin(tr_venues, np.unique(te_venues))
    cl_mask = np.isin(tr_venues, ["cav", "lics"])

    summary_rows = []
    for key in args.models:
        out_path = args.output / f"{key}_dual.npz"
        if out_path.is_file():
            print(f"[{key}] Already done at {out_path}, loading summary...", flush=True)
            with np.load(out_path, allow_pickle=False) as d:
                oof_t, oof_a = d["oof_title"], d["oof_abs"]
        else:
            cfg = MODELS[key]
            tokenizer = AutoTokenizer.from_pretrained(cfg["name"])
            oof_t_s = np.full((len(args.seeds), len(tr_ids), 5), np.nan, dtype=np.float32)
            oof_a_s = np.full((len(args.seeds), len(tr_ids), 5), np.nan, dtype=np.float32)
            te_t_s = np.full((len(args.seeds), 5, len(te_ids), 5), np.nan, dtype=np.float32)
            te_a_s = np.full((len(args.seeds), 5, len(te_ids), 5), np.nan, dtype=np.float32)
            t0 = time.time()

            for fold in range(1, 6):
                held = np.flatnonzero(folds == fold)
                h_d = set(tr_dkeys[held]) - {""}
                h_t = set(tr_tkeys[held]) - {""}
                dup = np.array([(d in h_d) or (t in h_t) for d, t in zip(tr_dkeys, tr_tkeys)], dtype=bool)
                fit = np.flatnonzero((folds != fold) & ~dup)
                f_start = time.time()
                for s_i, seed in enumerate(args.seeds):
                    vt, va, tt, ta = train_and_predict_fit(
                        cfg,
                        tokenizer,
                        [tr_t_txt[i] for i in fit],
                        [tr_a_txt[i] for i in fit],
                        tr_has[fit],
                        tr_labels[fit],
                        [tr_t_txt[i] for i in held],
                        [tr_a_txt[i] for i in held],
                        te_t_txt,
                        te_a_txt,
                        seed=seed + 1000 * fold,
                        epochs=args.epochs,
                        max_length=args.max_length,
                        device=device,
                    )
                    oof_t_s[s_i, held] = vt
                    oof_a_s[s_i, held] = va
                    te_t_s[s_i, fold - 1] = tt
                    te_a_s[s_i, fold - 1] = ta
                fg_t = oof_t_s[:, held].mean(0) @ GAIN
                fg_a = oof_a_s[:, held].mean(0) @ GAIN
                print(
                    f"[{key}] fold {fold}/5 | fit={len(fit)} val={len(held)} | "
                    f"AUC(title)={roc_auc_score(tr_labels[held] > 0, fg_t):.4f} "
                    f"AUC(abs)={roc_auc_score(tr_labels[held] > 0, fg_a):.4f} | {time.time() - f_start:.1f}s",
                    flush=True,
                )

            oof_t = oof_t_s.mean(0)
            oof_a = oof_a_s.mean(0)
            np.savez_compressed(
                out_path,
                model_key=key,
                model_name=cfg["name"],
                seeds=np.array(args.seeds, dtype=np.int32),
                train_ids=tr_ids,
                test_ids=te_ids,
                folds=folds,
                train_has_abs=tr_has,
                test_has_abs=te_has,
                oof_title=oof_t,
                oof_abs=oof_a,
                test_title=te_t_s.mean((0, 1)),
                test_abs=te_a_s.mean((0, 1)),
                oof_title_seeds=oof_t_s,
                oof_abs_seeds=oof_a_s,
            )
            print(f"[{key}] Saved {out_path} in {(time.time() - t0)/60:.1f}m", flush=True)

        for view, arr in (("title", oof_t), ("abs", oof_a)):
            g = arr @ GAIN
            # Zero-shift calibrated dual-view score for summary check
            summary_rows.append(dict(
                model=key,
                view=view,
                auc_tv=roc_auc_score(tr_labels[tv_mask] > 0, g[tv_mask]),
                vy_pair_tv=vy_pair(tr_venues[tv_mask], tr_years[tv_mask], tr_labels[tv_mask] + 1, g[tv_mask]),
                vy_pair_cl=vy_pair(tr_venues[cl_mask], tr_years[cl_mask], tr_labels[cl_mask] + 1, g[cl_mask]),
                auc_has_abs=roc_auc_score(tr_labels[tv_mask & tr_has] > 0, g[tv_mask & tr_has]),
            ))

    df = pd.DataFrame(summary_rows)
    df.to_csv(args.output / "summary.csv", index=False)
    (args.output / "manifest.json").write_text(
        json.dumps(
            dict(
                models=args.models,
                seeds=args.seeds,
                epochs=args.epochs,
                max_length=args.max_length,
                input_sha256=sha256(args.input.read_bytes()).hexdigest(),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
