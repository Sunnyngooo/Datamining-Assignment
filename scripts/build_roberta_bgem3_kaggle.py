"""Build self-contained Kaggle GPU kernel for Family #9 (RoBERTa-Large 355M) & Family #10 (BGE-M3 568M).

Automatically runs both models IN PARALLEL on 2 GPUs if Kaggle assigns T4x2, or sequentially on 1 GPU (P100/T4).
"""

import ast
import base64
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results/experiments/co3029_multibackbone_clean_input.npz"
TRAIN_SCRIPT = ROOT / "scripts/train_roberta_bgem3_clean.py"
KAGGLE_DIR = ROOT / "kaggle_kernels/roberta_bgem3_clean"
NOTEBOOK = KAGGLE_DIR / "train_roberta_bgem3_kaggle.ipynb"
META = KAGGLE_DIR / "kernel-metadata.json"


def build():
    if not BUNDLE.is_file():
        raise FileNotFoundError(f"Missing {BUNDLE}")
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    bundle_bytes = BUNDLE.read_bytes()
    bundle_sha = sha256(bundle_bytes).hexdigest()
    bundle_b64 = base64.b64encode(bundle_bytes).decode("ascii")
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
matches = list(Path("/kaggle/input").rglob({BUNDLE.name!r}))
assert matches, "Missing input bundle in /kaggle/input!"
input_path = matches[0]
expected_sha256 = {bundle_sha!r}
assert sha256(input_path.read_bytes()).hexdigest() == expected_sha256, "SHA-256 mismatch"

script_path = work / "train_roberta_bgem3_clean.py"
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
    "--epochs", "3",
    "--abs-weight", "0.35",
    "--max-length", "96",
]

if n_gpu >= 2:
    print("Detected 2 GPUs! Running roberta_large on GPU 0 and bge_m3 on GPU 1 IN PARALLEL...", flush=True)
    p0 = subprocess.Popen(common + ["--models", "roberta_large"], env=dict(base_env, CUDA_VISIBLE_DEVICES="0"))
    p1 = subprocess.Popen(common + ["--models", "bge_m3"], env=dict(base_env, CUDA_VISIBLE_DEVICES="1"))
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 or rc1:
        raise RuntimeError(f"Parallel run failed: rc0={rc0}, rc1={rc1}")
else:
    print("Running sequentially on 1 GPU...", flush=True)
    subprocess.run(common + ["--models", "roberta_large", "bge_m3"], env=base_env, check=True)

# Merge summaries and verify outputs
dfs = [pd.read_csv(work / f"summary_{m}.csv") for m in ("roberta_large", "bge_m3") if (work / f"summary_{m}.csv").is_file()]
if (work / "summary_roberta_large_bge_m3.csv").is_file():
    dfs = [pd.read_csv(work / "summary_roberta_large_bge_m3.csv")]
summary = pd.concat(dfs, ignore_index=True)
summary.to_csv(work / "summary.csv", index=False)
print("\\n=== FINAL SUMMARY ===")
print(summary.round(5).to_string(index=False))
for fname in ("roberta_large_predictions.npz", "bge_m3_predictions.npz", "summary.csv"):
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
        "id": "lancheese1906/co3029-roberta-large-bgem3-clean",
        "title": "CO3029 RoBERTa Large BGEM3 Clean",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": ["lancheese1906/co3029-clean-bundle"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Built Kaggle kernel: {KAGGLE_DIR} | Notebook: {NOTEBOOK.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    build()
