"""Write the Colab notebook and its train-only input from the verified embedding cache."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.data.data import load_input
from src.data.text import normalize_title

ROOT = Path(__file__).resolve().parents[1]
NAME = "train_abstract_teacher_year_blocks_colab.ipynb"
BUNDLE = "co3029_train_only_abstract_teacher.npz"
CACHE = ROOT / "results/experiments/aligned_specter_ensemble/abstract_sections/abstract_sections_7e57edfba15d3b30.npz"
COHORT_NAME = "train_cohort_weighted_year_blocks_colab.ipynb"
COHORT_BUNDLE = "co3029_train_only_title_cohorts.npz"


def write_bundle(destination, include_abstract=True):
    train, _ = load_input(ROOT / "data/train.csv")
    if train.year.isna().any():
        raise ValueError("Year-holdout data requires known publication years")
    extra = {}
    if include_abstract:
        with np.load(CACHE, allow_pickle=False) as cache:
            indexes = {id_: pos for pos, id_ in enumerate(cache["ids"].astype(str))}
            rows = np.array([indexes[id_] for id_ in train.id])
            extra = dict(abstract=cache["embedding"][rows].astype(np.float16), verified=cache["reliable"][rows])
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    np.savez_compressed(
        destination, id=train.id.to_numpy(dtype=str), title=train.title.to_numpy(dtype=str),
        venue=train.venue.to_numpy(dtype=str), title_key=normalize_title(train.title).to_numpy(dtype=str),
        doi_key=doi.to_numpy(dtype=str), year=train.year.to_numpy(dtype=np.int16),
        label=train.Label.to_numpy(dtype=np.int8), **extra,
    )
    return sha256(destination.read_bytes()).hexdigest(), len(train), int(np.count_nonzero(extra.get("verified", [])))


def write_notebook(bundle_hash, rows, verified, *, cohort_weighted=False):
    source = (ROOT / "scripts/train_abstract_teacher_year_blocks.py").read_text(encoding="utf-8")
    metric = (ROOT / "src/metrics.py").read_text(encoding="utf-8")
    name = COHORT_NAME if cohort_weighted else NAME
    bundle_name = COHORT_BUNDLE if cohort_weighted else BUNDLE
    run_name = "co3029_cohort_weighted_year_blocks" if cohort_weighted else "co3029_abstract_teacher_year_blocks"
    train_flags = ["--cohort-weighted"] if cohort_weighted else []
    if cohort_weighted:
        intro = f"""# SPECTER2 cân trọng số theo nhóm hội nghị và năm

So sánh hai lượt fit trong từng cụm năm giữ riêng, cùng seed, mô hình và dữ liệu. Nhánh thử điều chỉnh nhẹ trọng số theo loss của các nhóm venue và năm ở epoch train trước. Mỗi epoch dùng cùng một trọng số cho mọi bài trong một nhóm.

Chọn GPU T4 hoặc L4 và tải `{bundle_name}` khi được nhắc. Gói chứa {rows:,} bài train đã gán nhãn. Notebook xuất ZIP điểm theo cụm năm và trọng số nhóm đã áp dụng.
"""
    else:
        intro = f"""# SPECTER2 đối chứng abstract theo cụm năm

Notebook chạy chung một cấu hình SPECTER2 trên năm cụm năm giữ riêng. Mỗi cụm so hai model cùng seed, số epoch và dữ liệu fit. Nhánh thử thêm mục tiêu phụ dự đoán embedding abstract khi train, rồi cả hai nhánh đều chấm bằng title, venue và năm.

Chọn GPU T4 hoặc L4. Chạy các ô theo thứ tự và tải `{bundle_name}` khi được nhắc. Gói chứa {rows:,} bài train, trong đó {verified:,} bài có embedding abstract đã xác minh. Notebook chấm kết quả trên các cụm train giữ riêng và tải ZIP đánh giá để so với đối chứng.
"""
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(keepends=True))]
    blocks = [
        '''from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Colab chưa cấp GPU. Hãy kết nối lại runtime T4 hoặc L4, sau đó chạy lại ô này.")
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
''',
        f'''from hashlib import sha256
from google.colab import files

PERSIST_TO_DRIVE = False
if PERSIST_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive") / {run_name!r}
else:
    root = Path("/content") / {run_name!r}
root.mkdir(parents=True, exist_ok=True)

input_path = root / {bundle_name!r}
expected_sha256 = {bundle_hash!r}
if not input_path.is_file() or sha256(input_path.read_bytes()).hexdigest() != expected_sha256:
    picked = files.upload()
    matched = [data for data in picked.values() if sha256(data).hexdigest() == expected_sha256]
    if len(matched) != 1:
        raise ValueError("Chọn đúng gói {bundle_name}.")
    input_path.write_bytes(matched[0])
print("Đã kiểm tra SHA-256 của gói train.")
''',
        f'''import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                "transformers==4.45.2", "scikit-learn==1.6.1"], check=True)
(root / "scripts").mkdir(exist_ok=True)
(root / "src").mkdir(exist_ok=True)
(root / "src/__init__.py").touch()
(root / "src/metrics.py").write_text({metric!r}, encoding="utf-8")
(root / "scripts/train_abstract_teacher_year_blocks.py").write_text({source!r}, encoding="utf-8")
output = root / "paired_year_results"
command = [sys.executable, "-u", "-m", "scripts.train_abstract_teacher_year_blocks",
           "--input", str(input_path), "--output", str(output), *{train_flags!r}]
env = dict(os.environ, TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0")
with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, bufsize=1) as training:
    for line in training.stdout:
        print(line, end="", flush=True)
    status = training.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)
''',
        f'''from zipfile import ZIP_DEFLATED, ZipFile
import pandas as pd

summary = pd.read_csv(output / "paired_deltas.csv")
checks = list(output.glob("*.npz"))
if len(summary) != 5 or len(checks) != 10:
    raise ValueError("Cần kết quả của cả 5 cặp fold.")
display(summary)
print(f"Delta trung bình {{summary.delta.mean():+.5f}}, thắng {{(summary.delta > 0).sum()}}/5 cụm năm.")
result_zip = root / {f"{run_name}_results.zip"!r}
with ZipFile(result_zip, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(output.iterdir()):
        if path.suffix in {{".npz", ".csv", ".json"}}:
            archive.write(path, path.name)
files.download(str(result_zip))
''',
    ]
    for block in blocks:
        ast.parse(block)
        cells.append(dict(cell_type="code", metadata={}, source=block.splitlines(keepends=True),
                          execution_count=None, outputs=[]))
    notebook = dict(cells=cells, nbformat=4, nbformat_minor=4, metadata={
        "accelerator": "GPU", "colab": {"gpuType": "T4", "name": name},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    })
    path = ROOT / "notebooks" / name
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-weighted", action="store_true")
    args = parser.parse_args()
    bundle = ROOT / "results/experiments" / (COHORT_BUNDLE if args.cohort_weighted else BUNDLE)
    notebook = write_notebook(*write_bundle(bundle, include_abstract=not args.cohort_weighted),
                              cohort_weighted=args.cohort_weighted)
    print(notebook)
    print(bundle)
