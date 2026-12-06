"""Build a private Kaggle run for paired DeBERTa training and held-out evaluation."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import nbformat

from build_ordinal_notebook import make_notebook
from evaluate import ROOT

FILENAME = "train_aligned_deberta_pairwise_kaggle.ipynb"
HERE = Path(__file__).resolve().parent


def build():
    notebook = make_notebook()
    script = (HERE / "train_pairwise_deberta.py").read_text(encoding="utf-8")
    notebook.cells[0].source = """# DeBERTa pairwise on 5 folds

Each paper is encoded on its own from title, venue and year. During training the loss learns the order between papers with different labels and prefers same-venue pairs. At prediction time the model scores one paper at a time.

The last two DeBERTa layers are fine-tuned for 3 epochs. The folds share one data bundle and keep records that share a DOI with validation out of the fit set. The final result compares the standalone model with a blend of 75% SPECTER2 title score + 25% DeBERTa, both selecting 358 papers. See `pairwise_decision.json` in Output.
"""
    # Kaggle torch remains in place. Hugging Face's DeBERTa tokenizer reads SentencePiece.
    setup = notebook.cells[3]
    assert "'huggingface-hub>=0.23.2,<1', 'numpy', 'pandas'" in setup.source
    setup.source = setup.source.replace("'huggingface-hub>=0.23.2,<1', 'numpy', 'pandas'",
                                        "'huggingface-hub>=0.23.2,<1', 'sentencepiece', 'numpy', 'pandas'")
    notebook.cells[4].source = """from pathlib import Path
import os, subprocess, sys
import torch

output = Path('/kaggle/working/pairwise_results')
output.mkdir(exist_ok=True)
script = script_path.with_name('train_pairwise_deberta.py')
script.write_text(""" + repr(script) + """, encoding='utf-8')

prefetch = '''from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
import sys
sys.path.insert(0, sys.argv[1])
from train_pairwise_deberta import MODEL_NAME, MODEL_REVISION
snapshot_download(MODEL_NAME, revision=MODEL_REVISION,
                  allow_patterns=['config.json', 'pytorch_model.bin', 'spm.model', 'tokenizer_config.json'])
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=False, local_files_only=True)
assert len(tokenizer('Title: Example paper')['input_ids']) > 2
print('Pinned DeBERTa files and SentencePiece tokenizer ready', flush=True)
'''
subprocess.run([sys.executable, '-u', '-c', prefetch, str(script.parent)], check=True)
"""
    report = notebook.cells[-1].source
    changes = {
        "ordinal = np.full(len(train), np.nan)": "pairwise = np.full(len(train), np.nan)",
        "ordinal_fold{fold}.npz": "pairwise_fold{fold}.npz",
        "ordinal[mask] = data['valid']": "pairwise[mask] = data['valid']",
        "ordinal_test = np.mean(predictions, axis=0)": "pairwise_test = np.mean(predictions, axis=0)",
        "np.isfinite(ordinal).all() and np.isfinite(ordinal_test).all()":
            "np.isfinite(pairwise).all() and np.isfinite(pairwise_test).all()",
        "mixed = .80*gain + .20*ordinal": "mixed = .75*gain + .25*pairwise",
        "mixed_test = .80*test_gain + .20*ordinal_test": "mixed_test = .75*test_gain + .25*pairwise_test",
        "'ordinal': ordinal, 'title80_ordinal20'": "'pairwise': pairwise, 'title75_pairwise25'",
        "'ordinal_summary.csv'": "'pairwise_summary.csv'",
        "ordinal_gain=ordinal, mixed_gain=mixed": "pairwise_gain=pairwise, mixed_gain=mixed",
        "ordinal_gain=ordinal_test, mixed_gain=mixed_test": "pairwise_gain=pairwise_test, mixed_gain=mixed_test",
        "'ordinal_oof.csv'": "'pairwise_oof.csv'",
        "'ordinal_test.csv'": "'pairwise_test.csv'",
        "'title80_ordinal20'": "'title75_pairwise25'",
        "'aligned_specter80_ordinal20_top358.csv'": "'aligned_specter75_deberta_pairwise25_top358.csv'",
        "'ordinal_decision.json'": "'pairwise_decision.json'",
    }
    for old, new in changes.items():
        assert old in report, old
        report = report.replace(old, new)
    notebook.cells[-1].source = report
    for cell in notebook.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbformat.validate(notebook)
    return notebook


def main():
    path = ROOT / "experiments/specter2_aligned/notebooks/other_encoders" / FILENAME
    nbformat.write(build(), path)
    stage = Path(tempfile.gettempdir()) / "codex_deberta_pairwise_kaggle"
    stage.mkdir(exist_ok=True)
    raw = path.read_bytes()
    assert len(raw) < 900_000
    (stage / FILENAME).write_bytes(raw)
    metadata = {
        "id": "lancheese1906/co3029-deberta-pairwise", "title": "CO3029 DeBERTa Pairwise",
        "code_file": FILENAME, "language": "python", "kernel_type": "notebook", "is_private": "true",
        "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["lancheese1906/co3029-aligned-specter-gpu-input"],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(path, len(raw), sha256(raw).hexdigest())
    print(stage)


if __name__ == "__main__":
    main()
