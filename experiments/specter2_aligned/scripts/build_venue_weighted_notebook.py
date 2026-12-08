"""Package the paired venue-weighted SPECTER2 experiment for Kaggle GPU."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import nbformat

from evaluate import ROOT

FILENAME = "train_aligned_specter_venue_weighted_kaggle.ipynb"
SLUG = "lancheese1906/co3029-specter-venue-weighted"


def main():
    source = Path(__file__).with_name("train_venue_weighted_specter.py").read_text(encoding="utf-8")
    nb = nbformat.read(ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration/train_aligned_specter_ordinal_kaggle.ipynb", as_version=4)
    nb.cells[0].source = """# SPECTER2 with venue loss weights

Each fold runs two passes from the same model revision and seed. Both passes use the same title and metadata, the same loss and 3 epochs. Only one pass weights the loss by the square root of the test venue rate divided by the fit-fold venue rate.

Fine-tune the last two layers and both heads. The notebook keeps the OOF and test predictions of both passes in the Output directory `venue_results` so they can be compared with the 0.66879 reranked submission on a local machine.
"""
    nb.cells[4].source = """from pathlib import Path
import os, subprocess, sys
import torch

output = Path('/kaggle/working/venue_results')
output.mkdir(exist_ok=True)
script = script_path.with_name('train_venue_weighted_specter.py')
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

files = sorted(output.glob('venue_*_fold*.npz'))
expected = {f'venue_{mode}_fold{fold}.npz' for fold in range(1, 6)
            for mode in ('unweighted', 'venue_weighted')}
if {p.name for p in files} != expected:
    raise RuntimeError('Expected both weight modes for all five folds')
for path in files:
    with np.load(path, allow_pickle=False) as data:
        assert data['test'].shape == (596, 2)
        assert data['valid'].shape == (len(data['valid_ids']), 2)
        assert np.isfinite(data['valid']).all() and np.isfinite(data['test']).all()
(output/'manifest.json').write_text(json.dumps({
    'model': 'allenai/specter2_base', 'revision': '3447645e1def9117997203454fa4495937bfbd83',
    'folds': 5, 'epochs': 3, 'trainable_encoder_layers': 2, 'files': sorted(expected),
}, indent=2))
print('Complete: 5 paired folds.', flush=True)
"""
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            cell.outputs = []
            cell.execution_count = None
    nbformat.validate(nb)
    path = ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration" / FILENAME
    nbformat.write(nb, path)
    stage = Path(tempfile.gettempdir()) / "codex_specter_venue_weighted"
    stage.mkdir(exist_ok=True)
    notebook_bytes = path.read_bytes()
    (stage / FILENAME).write_bytes(notebook_bytes)
    metadata = {"id": SLUG, "title": "CO3029 SPECTER Venue Weighted", "code_file": FILENAME,
                "language": "python", "kernel_type": "notebook", "is_private": "true",
                "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": ["lancheese1906/co3029-aligned-specter-gpu-input"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(path, len(notebook_bytes), sha256(notebook_bytes).hexdigest())
    print(stage)


if __name__ == "__main__":
    main()
