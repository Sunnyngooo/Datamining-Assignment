"""Build the self-contained Google Colab notebook and verified input bundle for multi-backbone clean training."""

import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/experiments/aligned_specter_ensemble"))

from build_submission import TEST_CSV, TRAIN_CSV, load_specter
from src.data.data import load_input
from src.data.text import normalize_title

CACHE = ROOT / "results/experiments/aligned_specter_ensemble/abstract_sections/abstract_sections_7e57edfba15d3b30.npz"
BUNDLE = ROOT / "results/experiments/co3029_multibackbone_clean_input.npz"
NOTEBOOK = ROOT / "notebooks/train_multibackbone_clean_colab.ipynb"
TRAIN_SCRIPT = ROOT / "scripts/train_multibackbone_clean.py"


def build_bundle() -> tuple[str, int, int, int]:
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, _, _ = load_specter(train, test)

    with np.load(CACHE, allow_pickle=False) as cache:
        idx_map = {str(i): pos for pos, i in enumerate(cache["ids"].astype(str))}
        rows = np.array([idx_map[str(i)] for i in train.id])
        abstract_emb = cache["embedding"][rows].astype(np.float16)
        has_abstract = cache["reliable"][rows].astype(bool)

    doi = train.doi.fillna("").str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    train_year = train.year.fillna(0).astype(np.int16).to_numpy()
    test_year = test.year.fillna(0).astype(np.int16).to_numpy()

    np.savez_compressed(
        BUNDLE,
        train_ids=train.id.to_numpy(dtype=str),
        train_title=train.title.to_numpy(dtype=str),
        train_venue=train.venue.to_numpy(dtype=str),
        train_year=train_year,
        train_title_key=normalize_title(train.title).to_numpy(dtype=str),
        train_doi_key=doi.to_numpy(dtype=str),
        train_label=train.Label.to_numpy(dtype=np.int8),
        folds=folds.astype(np.int8),
        abstract_emb=abstract_emb,
        has_abstract=has_abstract,
        test_ids=test.id.to_numpy(dtype=str),
        test_title=test.title.to_numpy(dtype=str),
        test_venue=test.venue.to_numpy(dtype=str),
        test_year=test_year,
    )
    digest = sha256(BUNDLE.read_bytes()).hexdigest()
    return digest, len(train), len(test), int(has_abstract.sum())


def build_notebook(bundle_sha: str, n_train: int, n_test: int, n_abs: int) -> Path:
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    bundle_b64 = base64.b64encode(BUNDLE.read_bytes()).decode("ascii")
    bundle_name = BUNDLE.name
    run_name = "co3029_multibackbone_clean"
    intro = f"""# CO3029 — Multi-Backbone Clean Training (Colab GPU — Self-Contained)

Huấn luyện 3 backbone khoa học độc lập (`allenai/specter2_base`, `malteos/scincl`, `allenai/scibert_scivocab_uncased`) trên **cùng 5 fold aligned** (3 seed mỗi backbone, full fine-tune 3 epoch):
- **Chống overfit tuyệt đối:** Không đưa tên tác giả, không đưa DOI prefix vào encoder; loại trùng cả `doi_key` và `title_key` khỏi tập fit mỗi fold.
- **Hàm loss tối ưu metric:** Ranked Probability Score (trọng số 2× tại ngưỡng `Label > 1` cho coverage) + Cross-Entropy + Gain MSE.
- **Privileged Abstract Teacher:** Dùng 48 thành phần PCA của abstract đã xác minh ({n_abs:,}/{n_train:,} bài train, fit riêng trong từng tập fit) làm mục tiêu phụ lúc train; lúc suy luận mọi bài train/test đều chấm đồng nhất từ `Title | Venue | Year`.

Gói dữ liệu `{bundle_name}` đã được nhúng sẵn trong notebook và kiểm tra SHA-256 — chỉ cần mở notebook trên Colab GPU và chạy tất cả các ô!
"""
    blocks = [
        """import os
from pathlib import Path
import torch

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), f"| VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB | Mode: GPU Full Fine-Tune")
else:
    print(f"CPU mode ({os.cpu_count()} cores) | Mode: CPU-Fast (trích xuất clean title embeddings + 10-seed RPS Abstract-Teacher MLP, ~5-7 phút)")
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

script_path = root / "train_multibackbone_clean.py"
script_path.write_text({source!r}, encoding="utf-8")

output_dir = root / "outputs"
cmd = [
    sys.executable, "-u", str(script_path),
    "--input", str(input_path),
    "--output", str(output_dir),
    "--backbones", "specter2", "scincl", "scibert",
    "--seeds", "42", "123", "456",
    "--epochs", "3",
    "--batch-size", "16",
    "--lr", "2e-5",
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
expected_files = ["specter2_predictions.npz", "scincl_predictions.npz", "scibert_predictions.npz", "summary.csv", "manifest.json"]
missing = [f for f in expected_files if not (output_dir / f).is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu file kết quả: {{missing}}")

result_zip = root / "{run_name}_results.zip"
with ZipFile(result_zip, "w", compression=ZIP_DEFLATED) as zf:
    for name in expected_files:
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
    return NOTEBOOK


if __name__ == "__main__":
    sha, n_tr, n_te, n_ab = build_bundle()
    nb_path = build_notebook(sha, n_tr, n_te, n_ab)
    print(f"Bundle:   {BUNDLE} ({BUNDLE.stat().st_size / 1e6:.2f} MB) | SHA-256: {sha}")
    print(f"Notebook: {nb_path}")
    print(f"Counts:   train={n_tr}, test={n_te}, verified_abstracts={n_ab}")
