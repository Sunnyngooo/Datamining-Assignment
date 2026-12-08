"""Build a Kaggle GPU notebook for the SPECTER2 coverage classifier."""

import ast
from pathlib import Path
import json
import tempfile

import nbformat

from evaluate import ROOT

FILENAME = "train_aligned_specter_coverage_kaggle.ipynb"
SLUG = "lancheese1906/co3029-specter-coverage"


def main():
    source = Path(__file__).with_name("train_specter_coverage.py").read_text(encoding="utf-8")
    nb = nbformat.read(ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration/train_aligned_specter_ordinal_kaggle.ipynb", as_version=4)
    nb.cells[0].source = """# SPECTER2 specialised for selecting worthwhile papers

Fine-tune the last two SPECTER2 layers with the binary target `Label > 1`. Use the same bundle and 5 folds as the title submission, drop DOIs that also appear in validation from the fit set, and train for 3 epochs. The output is the OOF and test probability of each fold, so the selection step can be scored apart from the ranking step.
"""
    nb.cells[4].source = """from pathlib import Path
import os, subprocess, sys
import torch

output = Path('/kaggle/working/coverage_results')
output.mkdir(exist_ok=True)
script = script_path.with_name('train_specter_coverage.py')
script.write_text(""" + repr(source) + """, encoding='utf-8')
prefetch = '''from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import sys
sys.path.insert(0, sys.argv[1])
import train_aligned_oof_specter as base
AutoTokenizer.from_pretrained(base.MODEL_NAME, revision=base.MODEL_REVISION)
for name in ('config.json', 'pytorch_model.bin'):
    hf_hub_download(base.MODEL_NAME, name, revision=base.MODEL_REVISION)
print('Pinned SPECTER2 weights and tokenizer cached', flush=True)
'''
subprocess.run([sys.executable, '-u', '-c', prefetch, str(script.parent)], check=True)
"""
    nb.cells[-1].source = """import json
import numpy as np

files = sorted(output.glob('coverage_fold*.npz'))
assert {p.name for p in files} == {f'coverage_fold{fold}.npz' for fold in range(1, 6)}
for path in files:
    with np.load(path, allow_pickle=False) as data:
        for key, n in [('test', 596), ('valid', len(data['valid_ids']))]:
            p = data[key]
            assert p.shape == (n,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
(output/'manifest.json').write_text(json.dumps({
    'model': 'allenai/specter2_base', 'revision': '3447645e1def9117997203454fa4495937bfbd83',
    'folds': 5, 'epochs': 3, 'trainable_encoder_layers': 2, 'target': 'Label > 1',
    'files': [p.name for p in files],
}, indent=2))
print('Complete: 5 folds and all test forecasts.', flush=True)
"""
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            cell.outputs = []
            cell.execution_count = None
    nbformat.validate(nb)
    path = ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration" / FILENAME
    nbformat.write(nb, path)
    stage = Path(tempfile.gettempdir()) / "codex_specter_coverage"
    stage.mkdir(exist_ok=True)
    (stage / FILENAME).write_bytes(path.read_bytes())
    metadata = {"id": SLUG, "title": "CO3029 SPECTER Coverage", "code_file": FILENAME,
                "language": "python", "kernel_type": "notebook", "is_private": "true",
                "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": ["lancheese1906/co3029-aligned-specter-gpu-input"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(path)
    print(stage)


if __name__ == "__main__":
    main()
