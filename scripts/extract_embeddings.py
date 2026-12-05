"""Extract frozen text embeddings for all 3,090 papers (train then test order).

No labels are read. Each model/view is saved as
``<out-dir>/<model>__<view>.npy`` (float32, L2-normalised) together with
``ids.csv`` and ``manifest.json`` so train_fusion_ridge.py can verify order.

Views:
  title           paper title only
  title_abstract  title + verified abstract (title only when none verified)

Examples:
  python scripts/extract_embeddings.py --models minilm specter2 bge_large qwen3_06b
  python scripts/extract_embeddings.py --models qwen3_06b --views title --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import load_abstracts, load_papers, sha256_bytes  # noqa: E402

MODELS = {
    # key: (hf id, backend, max_length)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "st", 256),
    "specter2": ("allenai/specter2_base", "cls", 512),
    "bge_large": ("BAAI/bge-large-en-v1.5", "st", 512),
    "qwen3_06b": ("Qwen/Qwen3-Embedding-0.6B", "st", 512),
    "qwen3_4b": ("Qwen/Qwen3-Embedding-4B", "st", 512),
}
VIEWS = ("title", "title_abstract")


def build_texts(frame: pd.DataFrame, abstracts: pd.Series, view: str, sep: str) -> list[str]:
    titles = frame["title"].tolist()
    if view == "title":
        return titles
    return [f"{t}{sep}{a}" if a else t for t, a in zip(titles, abstracts.tolist())]


def encode_cls(hf_id: str, texts: list[str], max_length: int, batch_size: int, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()
    if device == "cuda":
        model = model.half()
    out = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start:start + batch_size], padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            out.append(model(**batch).last_hidden_state[:, 0].float().cpu().numpy())
    revision = getattr(model.config, "_commit_hash", None)
    return np.vstack(out), tokenizer.sep_token, revision


def encode_st(hf_id: str, texts: list[str], max_length: int, batch_size: int, device: str):
    import torch
    from sentence_transformers import SentenceTransformer

    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    model = SentenceTransformer(hf_id, device=device, **kwargs)
    model.max_seq_length = max_length
    vectors = model.encode(
        texts, batch_size=batch_size, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=False,
    )
    revision = getattr(model[0].auto_model.config, "_commit_hash", None)
    return vectors.astype(np.float32), revision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["minilm", "specter2", "bge_large", "qwen3_06b"], choices=MODELS)
    parser.add_argument("--views", nargs="+", default=list(VIEWS), choices=VIEWS)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "features" / "embeddings")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train, test = load_papers()
    papers = pd.concat([train.drop(columns="Label"), test], ignore_index=True)
    abstracts, audit = load_abstracts(papers["id"])
    ids_csv = papers[["id"]].to_csv(index=False, lineterminator="\n").encode()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids_path = args.out_dir / "ids.csv"
    if ids_path.exists() and ids_path.read_bytes() != ids_csv:
        raise RuntimeError(f"{ids_path} exists with a different paper order; use a new --out-dir.")
    ids_path.write_bytes(ids_csv)

    manifest_path = args.out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({"ids_sha256": sha256_bytes(ids_csv), "n_train": len(train), "n_test": len(test), "abstracts": audit})
    manifest.setdefault("arrays", {})

    for key in args.models:
        hf_id, backend, max_length = MODELS[key]
        for view in args.views:
            target = args.out_dir / f"{key}__{view}.npy"
            if target.exists() and not args.overwrite:
                print(f"skip {target.name} (exists)")
                continue
            started = time.time()
            if backend == "cls":
                # Separator token is needed to build the text, so load tokenizer first.
                from transformers import AutoTokenizer

                sep = AutoTokenizer.from_pretrained(hf_id).sep_token
                texts = build_texts(papers, abstracts, view, sep)
                vectors, _, revision = encode_cls(hf_id, texts, max_length, args.batch_size, device)
            else:
                texts = build_texts(papers, abstracts, view, ". ")
                vectors, revision = encode_st(hf_id, texts, max_length, args.batch_size, device)
            if not np.isfinite(vectors).all():
                raise RuntimeError(f"Non-finite values in {key}/{view}.")
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
            np.save(target, vectors.astype(np.float32))
            manifest["arrays"][target.name] = {
                "model": hf_id, "revision": revision, "view": view, "dim": int(vectors.shape[1]),
                "max_length": max_length, "device": device, "seconds": round(time.time() - started, 1),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(f"saved {target.name} {vectors.shape} in {time.time() - started:.0f}s")
            if device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
