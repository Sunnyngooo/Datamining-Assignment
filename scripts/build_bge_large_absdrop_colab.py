"""Build self-contained Colab GPU notebook & verified full-abstract bundle for Direction B."""

import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_EXP = ROOT / "experiments/specter2_aligned/scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS_EXP))

from build_submission import TEST_CSV, TRAIN_CSV, load_specter
from fetch_openalex_metadata import previous_matches
from src.data.data import load_input
from src.data.text import normalize_title

BUNDLE = ROOT / "results/experiments/co3029_direction_b_fullabs_input.npz"
NOTEBOOK = ROOT / "notebooks/train_bge_large_absdrop_colab.ipynb"
TRAIN_SCRIPT = ROOT / "scripts/train_bge_large_absdrop.py"


def build_bundle():
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, _, _ = load_specter(train, test)

    match = previous_matches().set_index("id")
    eligible = match.status.eq("matched") & match.title_similarity.ge(0.95) & match.abstract.fillna("").str.len().ge(100)
    tr_has = eligible.loc[train.id].to_numpy(dtype=bool)
    te_has = eligible.loc[test.id].to_numpy(dtype=bool)
    tr_abs = np.where(tr_has, match.loc[train.id, "abstract"].fillna("").to_numpy(dtype=str), "")
    te_abs = np.where(te_has, match.loc[test.id, "abstract"].fillna("").to_numpy(dtype=str), "")

    doi = train.doi.fillna("").str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)

    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        BUNDLE,
        train_ids=train.id.to_numpy(dtype=str),
        train_title=train.title.to_numpy(dtype=str),
        train_venue=train.venue.to_numpy(dtype=str),
        train_year=train.year.fillna(0).astype(np.int16).to_numpy(),
        train_title_key=normalize_title(train.title).to_numpy(dtype=str),
        train_doi_key=doi.to_numpy(dtype=str),
        train_label=train.Label.to_numpy(dtype=np.int8),
        train_abstract=tr_abs.astype(str),
        train_has_abs=tr_has,
        folds=folds.astype(np.int8),
        test_ids=test.id.to_numpy(dtype=str),
        test_title=test.title.to_numpy(dtype=str),
        test_venue=test.venue.to_numpy(dtype=str),
        test_year=test.year.fillna(0).astype(np.int16).to_numpy(),
        test_abstract=te_abs.astype(str),
        test_has_abs=te_has,
    )
    digest = sha256(BUNDLE.read_bytes()).hexdigest()
    return digest, len(train), len(test), int(tr_has.sum()), int(te_has.sum())


def build_notebook(bundle_sha: str, n_tr: int, n_te: int, n_tr_abs: int, n_te_abs: int) -> Path:
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    bundle_b64 = base64.b64encode(BUNDLE.read_bytes()).decode("ascii")
    bundle_name = BUNDLE.name
    run_name = "co3029_direction_b_fullabs"

    intro = f"""# CO3029 — Direction B: BGE-Large (335M) & SPECTER2 Full-Abstract Dual-View (Colab GPU)

Huấn luyện 2 mô hình đọc **full abstract (256 token)** với **50% Abstract Dropout + RPS loss (`2×` tại `Label > 1`)** trên đúng 5 fold aligned (lọc trùng DOI & tiêu đề, **không tác giả**, **không DOI prefix**):
1. **`BAAI/bge-large-en-v1.5`** (335M tham số, 24 lớp, LLRD 0.92 — gấp 3× kích thước SPECTER2 và hoàn toàn khác họ mô hình).
2. **`allenai/specter2_base`** (110M, 256 token full abstract, 2 seeds).

Khi suy luận, mỗi checkpoint xuất cả 2 view (`title_view` và `abs_view`) cho {n_tr_abs:,}/{n_tr:,} bài train và {n_te_abs:,}/{n_te:,} bài test có abstract xác minh, giúp khử hoàn toàn lệch thang đo giữa bài có và bài thiếu abstract!

### Cách chạy (đã nhúng sẵn gói dữ liệu — không cần upload thêm)
1. Chọn **Runtime → Change runtime type → L4 GPU** (hoặc T4/A100). Tổng thời gian ~12–15 phút trên L4 (~20–25 phút trên T4).
2. Bấm **Runtime → Run all**. Cuối cùng tải file `co3029_direction_b_fullabs_results.zip` về gửi lại để chấm 7 cổng chống overfit!
"""
    blocks = [
        """from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Direction B cần Colab GPU (L4/T4/A100). Hãy chọn Runtime -> Change runtime type -> L4/T4 GPU rồi chạy lại.")
print("GPU:", torch.cuda.get_device_name(0), f"| VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB | BF16: {torch.cuda.is_bf16_supported()}")
""",
        f"""import base64
from hashlib import sha256

PERSIST_TO_DRIVE = False
if PERSIST_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive") / {run_name!r}
else:
    root = Path("/content") / {run_name!r}
root.mkdir(parents=True, exist_ok=True)

input_path = root / {bundle_name!r}
expected_sha256 = {bundle_sha!r}
if not input_path.is_file() or sha256(input_path.read_bytes()).hexdigest() != expected_sha256:
    raw = base64.b64decode({bundle_b64!r})
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Embedded bundle SHA-256 mismatch")
    input_path.write_bytes(raw)
print("OK! Đã giải nén & xác thực SHA-256:", expected_sha256[:16])
""",
        f"""import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                "transformers>=4.45,<5", "scikit-learn==1.6.1"], check=True)

script_path = root / "train_bge_large_absdrop.py"
script_path.write_text({source!r}, encoding="utf-8")

output_dir = root / "outputs"
cmd = [
    sys.executable, "-u", str(script_path),
    "--input", str(input_path),
    "--output", str(output_dir),
    "--models", "bge_large", "specter2_fullabs",
    "--seeds", "42", "123",
    "--epochs", "3",
    "--max-length", "256",
]
env = dict(os.environ, TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)
""",
        f"""from zipfile import ZIP_DEFLATED, ZipFile
from google.colab import files
import pandas as pd

summary = pd.read_csv(output_dir / "summary.csv")
display(summary)
expected = ["bge_large_dual.npz", "specter2_fullabs_dual.npz", "summary.csv", "manifest.json"]
missing = [f for f in expected if not (output_dir / f).is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu file kết quả: {{missing}}")

result_zip = root / "{run_name}_results.zip"
with ZipFile(result_zip, "w", compression=ZIP_DEFLATED) as zf:
    for name in expected:
        zf.write(output_dir / name, name)
print("Đã đóng gói:", result_zip, f"({{result_zip.stat().st_size / 1e6:.2f}} MB)")
files.download(str(result_zip))
""",
    ]

    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(keepends=True))]
    for block in blocks:
        ast.parse(block)
        cells.append(dict(cell_type="code", metadata={}, source=block.splitlines(keepends=True),
                          execution_count=None, outputs=[]))

    nb = dict(
        cells=cells,
        nbformat=4,
        nbformat_minor=4,
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "name": NOTEBOOK.name},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
    )
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return NOTEBOOK


if __name__ == "__main__":
    sha, n_tr, n_te, n_tr_a, n_te_a = build_bundle()
    nb_path = build_notebook(sha, n_tr, n_te, n_tr_a, n_te_a)
    print(f"Bundle:   {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.2f} MB) | SHA-256: {sha}")
    print(f"Notebook: {nb_path} ({nb_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Counts:   train={n_tr} (abs={n_tr_a}), test={n_te} (abs={n_te_a})")
