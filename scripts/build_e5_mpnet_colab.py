"""Build self-contained fast (~10-12 min T4 / ~5 min L4) Colab GPU notebook for E5-Large + MPNet."""

import ast
import base64
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results/experiments/co3029_multibackbone_clean_input.npz"
NOTEBOOK = ROOT / "notebooks/train_e5_mpnet_clean_colab.ipynb"
TRAIN_SCRIPT = ROOT / "scripts/train_e5_mpnet_clean.py"


def build():
    if not BUNDLE.is_file():
        raise FileNotFoundError(f"Missing {BUNDLE}; run scripts/build_multibackbone_colab.py first")
    bundle_bytes = BUNDLE.read_bytes()
    bundle_sha = sha256(bundle_bytes).hexdigest()
    bundle_b64 = base64.b64encode(bundle_bytes).decode("ascii")
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    bundle_name = BUNDLE.name
    run_name = "co3029_e5_mpnet_clean"

    intro = """# CO3029 — E5-Large (335M) & MPNet Clean Training (Fast Colab GPU)

Huấn luyện thêm **2 họ mô hình hoàn toàn mới** để mở rộng bộ **Unanimous Consensus** (từ 4 họ lên **6 họ độc lập**: `SPECTER2 + SciNCL + SciBERT + BGE-Large + E5-Large + MPNet`):
1. **`intfloat/e5-large-v2`** (335M, 24 lớp, LLRD `0.92`, prefix `query: `).
2. **`sentence-transformers/all-mpnet-base-v2`** (110M, kiến trúc **MPNet** khác hoàn toàn BERT).

**Tối ưu tốc độ (nhanh gấp 5× so với bản 256-token):** `max_length=96`, tắt gradient checkpointing, không tác giả, không DOI prefix, loss `RPS (2× tại Label > 1) + CE + Gain MSE + Abstract-PCA48 Teacher`.
- Thời gian dự kiến: **~10–12 phút trên T4** (hoặc **~5 phút trên L4**).
- Gói dữ liệu đã nhúng sẵn trong notebook — chỉ cần chọn **Runtime → T4/L4 GPU** và bấm **Run all**!
"""
    blocks = [
        """from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Hãy chọn Runtime -> Change runtime type -> T4 hoặc L4 GPU rồi chạy lại.")
print("GPU:", torch.cuda.get_device_name(0), f"| VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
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

script_path = root / "train_e5_mpnet_clean.py"
script_path.write_text({source!r}, encoding="utf-8")

output_dir = root / "outputs"
cmd = [
    sys.executable, "-u", str(script_path),
    "--input", str(input_path),
    "--output", str(output_dir),
    "--models", "e5_large", "mpnet",
    "--seeds", "42", "123",
    "--epochs", "3",
    "--abs-weight", "0.35",
    "--max-length", "96",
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
expected = ["e5_large_predictions.npz", "mpnet_predictions.npz", "summary.csv", "manifest.json"]
missing = [f for f in expected if not (output_dir / f).is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu file: {{missing}}")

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
            "colab": {"gpuType": "T4", "name": NOTEBOOK.name},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
    )
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Notebook: {NOTEBOOK} ({NOTEBOOK.stat().st_size / 1e6:.2f} MB) | Bundle SHA-256: {bundle_sha[:16]}")


if __name__ == "__main__":
    build()
