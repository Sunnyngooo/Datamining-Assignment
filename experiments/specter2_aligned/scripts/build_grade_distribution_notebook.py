"""Package the SPECTER2 grade distribution experiment for a private GPU run."""

import argparse
import ast
import json
from pathlib import Path
import tempfile

import nbformat

from evaluate import ROOT

FILENAME = "train_aligned_specter_grade_distribution_kaggle.ipynb"
SLUG = "lancheese1906/co3029-specter-grade-distribution"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-pairs", action="store_true")
    args = parser.parse_args()
    filename, slug, title, stage_name = FILENAME, SLUG, "CO3029 SPECTER Grade Distribution", "codex_specter_grade_distribution"
    if args.hard_pairs:
        filename = "train_aligned_specter_hard_pairs_kaggle.ipynb"
        slug = "lancheese1906/co3029-specter-hard-pairs"
        title = "CO3029 SPECTER Hard Pairs"
        stage_name = "codex_specter_hard_pairs"
    source = Path(__file__).with_name("train_class_distribution.py").read_text(encoding="utf-8")
    nb = nbformat.read(ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration/train_aligned_specter_ordinal_kaggle.ipynb", as_version=4)
    nb.cells[0].source = """# SPECTER2 predicts the five-label distribution

Fine-tune the classification adapter and the last four encoder layers. A softmax head predicts all five labels at once. The loss is cross-entropy plus an auxiliary loss on the four ordinal thresholds. Run 5 folds × 3 epochs, one seed per fold. The output is the OOF and test label distribution for each fold.
"""
    setup = nb.cells[3].source
    nb.cells[3].source = setup.replace("'transformers==4.46.3'", "'transformers==4.45.2', 'adapters==1.0.1'")
    nb.cells[4].source = """from pathlib import Path
import os, subprocess, sys
import torch

output = Path('/kaggle/working/graded_results')
output.mkdir(exist_ok=True)
script = script_path.with_name('train_class_distribution.py')
script.write_text(""" + repr(source) + """, encoding='utf-8')
prefetch = '''from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import sys
sys.path.insert(0, sys.argv[1])
import train_aligned_oof_specter as base
AutoTokenizer.from_pretrained(base.MODEL_NAME, revision=base.MODEL_REVISION, token=False)
for name in ('config.json', 'pytorch_model.bin'):
    hf_hub_download(base.MODEL_NAME, name, revision=base.MODEL_REVISION, token=False)
for name in ('adapter_config.json', 'pytorch_adapter.bin'):
    hf_hub_download('allenai/specter2_classification', name,
                    revision='d843816b414a856d9a5268d5865f188bb589e6e1', token=False)
print('Pinned encoder and adapter cached', flush=True)
'''
subprocess.run([sys.executable, '-u', '-c', prefetch, str(script.parent)], check=True)
"""
    nb.cells[-1].source = """import json
import numpy as np
files = sorted(output.glob('graded_fold*_seed42.npz'))
assert {p.name for p in files} == {f'graded_fold{i}_seed42.npz' for i in range(1, 6)}
signatures = set()
for path in files:
    with np.load(path, allow_pickle=False) as data:
        signatures.add(data['signature'].item())
        for key, n in [('test', 596), ('valid', len(data['valid_ids']))]:
            x = data[key]
            assert x.shape == (n, 5) and np.isfinite(x).all() and (x >= 0).all()
            np.testing.assert_allclose(x.sum(axis=1), 1, atol=1e-6)
assert len(signatures) == 1
(output/'manifest.json').write_text(json.dumps({'config': json.loads(signatures.pop()),
     'files': [p.name for p in files]}, indent=2))
print('Complete: five validated grade distributions.', flush=True)
"""
    if args.hard_pairs:
        nb.cells[0].source = """# SPECTER2 learns from nearby titles with different labels

Fine-tune all of SPECTER2 for 5 folds × 3 epochs. Build pairs inside the fit set by title TF-IDF cosine, the same venue, and a label-1 paper opposite a paper with label 3 or higher. The model learns the five-label distribution and adds a pairwise ranking loss for the paired papers. The OOF and test files keep the full distribution for each fold.
"""
        worker = nb.cells[5]
        assert "    proc = subprocess.Popen" in worker.source
        worker.source = worker.source.replace("    proc = subprocess.Popen", "    command.append('--hard-pairs')\n    proc = subprocess.Popen")
    for cell in nb.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
            cell.outputs = []
            cell.execution_count = None
    nbformat.validate(nb)
    output = ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration" / filename
    nbformat.write(nb, output)
    stage = Path(tempfile.gettempdir()) / stage_name
    stage.mkdir(exist_ok=True)
    (stage / filename).write_bytes(output.read_bytes())
    metadata = {"id": slug, "title": title, "code_file": filename,
                "language": "python", "kernel_type": "notebook", "is_private": "true",
                "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": ["lancheese1906/co3029-aligned-specter-gpu-input"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(output, stage)


if __name__ == "__main__":
    main()
