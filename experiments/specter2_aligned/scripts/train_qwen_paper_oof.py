"""Train a 4-bit Qwen paper classifier with or without fold-local labeled neighbors."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

MODEL = "Qwen/Qwen2.5-3B"
REVISION = "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
MODES = ("qwen_title", "qwen_neighbors", "knn")
MAX_LENGTH = 192


def normalized_doi(papers):
    return papers.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True).to_numpy()


def nearest_papers(papers, fit_rows, title_groups, k=3):
    """Return fit-only neighbors, excluding exact title groups, DOIs, and IDs."""
    title = papers.title.fillna("")
    similarities = []
    for analyzer, grams, weight in (("word", (1, 2), .65), ("char_wb", (3, 5), .35)):
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=grams, min_df=1,
                                     sublinear_tf=True, dtype=np.float32)
        fit = vectorizer.fit_transform(title.iloc[fit_rows])
        similarities.append(weight * (vectorizer.transform(title) @ fit.T).toarray())
    scores = similarities[0] + similarities[1]
    doi = normalized_doi(papers)
    forbidden = title_groups[:, None] == title_groups[fit_rows][None, :]
    forbidden |= (doi[:, None] != "") & (doi[:, None] == doi[fit_rows][None, :])
    forbidden[fit_rows, np.arange(len(fit_rows))] = True
    scores[forbidden] = -np.inf
    # Fit rows are in canonical order. Stable sorting also makes zero-similarity ties deterministic.
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    affinity = np.take_along_axis(scores, order, axis=1)
    if order.shape[1] != k or not np.isfinite(affinity).all():
        raise ValueError("Too few nonduplicate fit neighbors")
    return fit_rows[order], affinity


def prompts(papers, fit_labels, neighbors, use_neighbors):
    records = papers.to_dict("records")
    result = []
    for index, paper in enumerate(records):
        message = (f"Predict the reading priority grade from 1 to 5.\nTitle: {paper['title']}\n"
                   f"Venue: {paper['venue']}\nYear: {paper['year']}")
        if use_neighbors:
            examples = []
            for row in neighbors[index]:
                quoted = " ".join(records[row]["title"].split()[:18])
                examples.append(f"{quoted} | venue {records[row]['venue']} | grade {fit_labels[row]}")
            message += "\nRelated labeled examples:\n" + "\n".join(examples)
        result.append(message + "\nGrade:")
    return result


def fit_qwen(text, train_labels, fit, valid, test_rows, args, fold):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(42 + fold * 1000)
    torch.set_num_threads(2)
    device = torch.device("cuda", 0)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision, token=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    vectors = tokenizer(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]
    print(f"Qwen length p50/p95: {np.percentile([len(x) for x in vectors], [50,95]).astype(int).tolist()}", flush=True)

    def batches(rows, shuffle):
        def collate(indices):
            inputs = tokenizer.pad({"input_ids": [vectors[i] for i in indices]}, padding=True, pad_to_multiple_of=8,
                                   return_tensors="pt")
            return inputs.to(device), torch.as_tensor(train_labels[indices], dtype=torch.long, device=device)
        return DataLoader(rows.tolist(), batch_size=args.batch, shuffle=shuffle, collate_fn=collate)

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
                                      bnb_4bit_quant_storage=torch.uint8)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=args.revision, token=False,
        num_labels=5, pad_token_id=tokenizer.pad_token_id, quantization_config=quantization,
        device_map={"": 0}, torch_dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.checkpointing,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    if torch.cuda.get_device_properties(device).total_memory <= 5 * 2**30:
        # The embedding matrix is frozen. Keeping it in compute precision saves
        # memory while retaining float32 normalization and adapter parameters.
        model.get_input_embeddings().to(dtype=dtype)
    last = model.config.num_hidden_layers
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=.05,
        target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(last - 12, last)), layers_pattern="layers"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=.01)
    train_loader = batches(fit, True)
    accumulation = 16 // args.batch
    steps = math.ceil(len(train_loader) / accumulation) * args.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, round(.1 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, (inputs, labels) in enumerate(train_loader, 1):
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, labels)
            window = min(accumulation, len(train_loader) - (step - 1) // accumulation * accumulation)
            scaler.scale(loss / window).backward()
            if step % accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 100 == 0 or step == len(train_loader):
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError("Qwen loss is nonfinite")
                gib = torch.cuda.max_memory_allocated() / 2**30
                print(f"Fold {fold} | epoch {epoch+1} | batch {step}/{len(train_loader)} | loss {value:.4f} | peak {gib:.2f} GiB", flush=True)

    model.eval()
    output = []
    for rows in (valid, test_rows):
        scores = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            for batch, _ in batches(rows, False):
                scores.append(model(**batch).logits.float().softmax(dim=1).cpu().numpy())
        output.append(np.concatenate(scores))
    return output


def main():
    from experiments.specter2_aligned.scripts.train_aligned_oof_specter import _load_inputs, _sha256, normalize_title

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args()
    if not set(args.folds) <= {1, 2, 3, 4, 5} or len(args.folds) != len(set(args.folds)) or args.epochs < 1:
        parser.error("Expected distinct folds in 1–5 and positive epochs")
    project = args.project
    train, test, folds, _, _ = _load_inputs(project / "data/train.csv", project / "data/Test.csv",
        project / "data/abstract_matches.csv", project / "references/bge_oof_folds.csv")
    papers = pd.concat((train, test), ignore_index=True)
    groups = normalize_title(papers.title).where(lambda s: s.ne(""), papers.id).to_numpy()
    doi = normalized_doi(papers)
    label = np.r_[train.Label.to_numpy(dtype=int) - 1, np.full(len(test), -1)]
    test_rows = np.arange(len(train), len(papers))
    args.output.mkdir(exist_ok=True, parents=True)
    signature = json.dumps({"model": MODEL, "revision": args.revision, "epochs": args.epochs, "batch": args.batch,
                            "max_length": MAX_LENGTH, "source": _sha256(Path(__file__)),
                            "train": _sha256(project / "data/train.csv"), "test": _sha256(project / "data/Test.csv")}, sort_keys=True)
    for fold in args.folds:
        held = np.flatnonzero(folds == fold)
        clean = ~np.isin(doi[:len(train)], list(set(doi[held]) - {""}))
        fit = np.flatnonzero((folds != fold) & clean)
        neighbors, affinity = nearest_papers(papers, fit, groups)
        assert (label[neighbors] >= 0).all()
        for mode in args.modes:
            path = args.output / f"{mode}_fold{fold}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if saved["signature"].item() != signature:
                        raise ValueError(f"Existing prediction signature differs: {path}")
                    np.testing.assert_array_equal(saved["valid_ids"], train.id.iloc[held])
                    np.testing.assert_array_equal(saved["test_ids"], test.id)
                continue
            print(f"{mode} fold {fold}/5 | {len(fit)} fit rows", flush=True)
            if mode == "knn":
                weights = np.exp((affinity - affinity.max(axis=1, keepdims=True)) / .12)
                weights /= weights.sum(axis=1, keepdims=True)
                grade = (np.eye(5)[label[neighbors]] * weights[:, :, None]).sum(axis=1)
                valid, predicted = grade[held], grade[test_rows]
            else:
                text = prompts(papers, label + 1, neighbors, mode == "qwen_neighbors")
                valid, predicted = fit_qwen(text, label, fit, held, test_rows, args, fold)
                import torch
                torch.cuda.empty_cache()
            if not np.isfinite(valid).all() or not np.isfinite(predicted).all():
                raise ValueError(f"Nonfinite predictions for {mode} fold {fold}")
            part = path.with_suffix(".part")
            with part.open("wb") as handle:
                np.savez_compressed(handle, signature=signature, valid_ids=papers.id.iloc[held].to_numpy(dtype=str),
                    test_ids=test.id.to_numpy(dtype=str), valid=valid, test=predicted)
            part.replace(path)
            print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
