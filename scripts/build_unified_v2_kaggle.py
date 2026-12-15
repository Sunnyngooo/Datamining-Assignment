"""Build Unified V2 input bundle (with cleaned authors + full abstracts + PCA48 abstract embeddings)
and self-contained Kaggle GPU kernel for SPECTER2-V2, SciNCL-V2, and CS-RoBERTa-V2.
"""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.data import load_input

CLEAN_NPZ = ROOT / "results/experiments/co3029_multibackbone_clean_input.npz"
FULLABS_NPZ = ROOT / "results/experiments/co3029_direction_b_fullabs_input.npz"
DS_DIR = ROOT / "kaggle_kernels/unified_v2_ds"
OUT_BUNDLE = DS_DIR / "co3029_unified_v2_input.npz"
KAGGLE_DIR = ROOT / "kaggle_kernels/unified_v2_clean"
TRAIN_SCRIPT = ROOT / "scripts/train_unified_v2_clean.py"
NOTEBOOK = KAGGLE_DIR / "train_unified_v2_kaggle.ipynb"
META = KAGGLE_DIR / "kernel-metadata.json"


def build():
    DS_DIR.mkdir(parents=True, exist_ok=True)
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)

    train_df, _ = load_input(ROOT / "data/train.csv", train_flag=True)
    test_df, _ = load_input(ROOT / "data/Test.csv", known_venues=set(train_df["venue"]) - {""}, train_flag=False)
    train_df["id"] = train_df["id"].astype(str)
    test_df["id"] = test_df["id"].astype(str)
    tr_auth_map = train_df.set_index("id")["authors"].fillna("").astype(str)
    te_auth_map = test_df.set_index("id")["authors"].fillna("").astype(str)

    with np.load(CLEAN_NPZ, allow_pickle=False) as c, np.load(FULLABS_NPZ, allow_pickle=False) as f:
        tr_ids = c["train_ids"].astype(str)
        te_ids = c["test_ids"].astype(str)
        assert np.array_equal(tr_ids, f["train_ids"].astype(str)), "train_ids mismatch"
        assert np.array_equal(te_ids, f["test_ids"].astype(str)), "test_ids mismatch"
        tr_authors = tr_auth_map.loc[tr_ids].to_numpy(dtype=str)
        te_authors = te_auth_map.loc[te_ids].to_numpy(dtype=str)

        np.savez_compressed(
            OUT_BUNDLE,
            train_ids=tr_ids,
            train_title=c["train_title"],
            train_venue=c["train_venue"],
            train_year=c["train_year"],
            train_authors=tr_authors,
            train_abstract=f["train_abstract"],
            train_has_abs=f["train_has_abs"],
            train_title_key=c["train_title_key"],
            train_doi_key=c["train_doi_key"],
            train_label=c["train_label"],
            folds=c["folds"],
            abstract_emb=c["abstract_emb"],
            has_abstract=c["has_abstract"],
            test_ids=te_ids,
            test_title=c["test_title"],
            test_venue=c["test_venue"],
            test_year=c["test_year"],
            test_authors=te_authors,
            test_abstract=f["test_abstract"],
            test_has_abs=f["test_has_abs"],
        )

    bundle_sha = sha256(OUT_BUNDLE.read_bytes()).hexdigest()
    (DS_DIR / "dataset-metadata.json").write_text(
        json.dumps({
            "title": "CO3029 Unified V2 Bundle",
            "id": "lancheese1906/co3029-unified-v2-bundle",
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    blocks = [
        f"""from hashlib import sha256
from pathlib import Path
import torch

n_gpu = torch.cuda.device_count()
assert n_gpu >= 1, "Need GPU enabled on Kaggle!"
for i in range(n_gpu):
    print(f"GPU {{i}}: {{torch.cuda.get_device_name(i)}} | VRAM: {{torch.cuda.get_device_properties(i).total_memory / 2**30:.1f}} GiB")

work = Path("/kaggle/working")
matches = list(Path("/kaggle/input").rglob({OUT_BUNDLE.name!r}))
assert matches, "Missing input bundle in /kaggle/input!"
input_path = matches[0]
expected_sha256 = {bundle_sha!r}
assert sha256(input_path.read_bytes()).hexdigest() == expected_sha256, "SHA-256 mismatch"

script_path = work / "train_unified_v2_clean.py"
script_path.write_text({source!r}, encoding="utf-8")
print("Ready! Input:", input_path, "| SHA-256:", expected_sha256[:16])
""",
        """import os
import subprocess
import sys
import pandas as pd

base_env = dict(os.environ, TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
common = [
    sys.executable, "-u", str(script_path),
    "--input", str(input_path),
    "--output", str(work),
    "--seeds", "42", "123",
    "--epochs", "4",
    "--abs-weight", "0.30",
    "--max-length", "224",
]

if n_gpu >= 2:
    print("Detected 2 GPUs! Running specter2_v2 + scincl_v2 on GPU 0 and cs_roberta_v2 on GPU 1 IN PARALLEL...", flush=True)
    p0 = subprocess.Popen(common + ["--models", "specter2_v2", "scincl_v2"], env=dict(base_env, CUDA_VISIBLE_DEVICES="0"))
    p1 = subprocess.Popen(common + ["--models", "cs_roberta_v2"], env=dict(base_env, CUDA_VISIBLE_DEVICES="1"))
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 or rc1:
        raise RuntimeError(f"Parallel run failed: rc0={rc0}, rc1={rc1}")
else:
    print("Running sequentially on 1 GPU...", flush=True)
    subprocess.run(common + ["--models", "specter2_v2", "scincl_v2", "cs_roberta_v2"], env=base_env, check=True)

dfs = [pd.read_csv(p) for p in sorted(work.glob("summary_*.csv"))]
summary = pd.concat(dfs, ignore_index=True)
summary.to_csv(work / "summary.csv", index=False)
print("\\n=== FINAL UNIFIED V2 SUMMARY ===")
print(summary.round(5).to_string(index=False))
for fname in ("specter2_v2_unified.npz", "scincl_v2_unified.npz", "cs_roberta_v2_unified.npz", "summary.csv"):
    p = work / fname
    assert p.is_file(), f"Missing {fname}"
    print(f"VERIFIED: {fname} ({p.stat().st_size / 1e3:.1f} KB)")
""",
    ]

    cells = []
    for block in blocks:
        ast.parse(block)
        cells.append(dict(cell_type="code", metadata={}, source=block.splitlines(keepends=True),
                          execution_count=None, outputs=[]))

    nb = dict(
        cells=cells,
        nbformat=4,
        nbformat_minor=4,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    meta = {
        "id": "lancheese1906/co3029-unified-v2-clean",
        "title": "CO3029 Unified V2 Clean",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["lancheese1906/co3029-unified-v2-bundle"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built bundle: {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1e6:.2f} MB) | SHA-256: {bundle_sha[:16]}")
    print(f"Built kernel: {KAGGLE_DIR} ({NOTEBOOK.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    build()
