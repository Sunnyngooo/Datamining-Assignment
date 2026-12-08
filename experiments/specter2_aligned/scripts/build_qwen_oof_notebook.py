"""Package the Qwen OOF runner for the team's private Kaggle input dataset."""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NAME = "train_aligned_qwen3b_qlora_kaggle.ipynb"
STAGE = ROOT / "experiments/specter2_aligned/results/qwen_kaggle_stage"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    source = ROOT.joinpath("experiments/specter2_aligned/scripts/train_qwen_paper_oof.py").read_text(encoding="utf-8")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# Qwen2.5-3B QLoRA — 5 fold CO3029\n",
        "Compare the title, three labelled neighbours from the fit set, and a standalone kNN. The files store probabilities for all five labels.\n"]}]
    blocks = [
        '''from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import os, subprocess, sys
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'

mount = Path('/kaggle/input')
bundle = next(iter(mount.rglob('aligned_specter_gpu_input.bundle')), None)
if bundle is None:
    bundle = next(iter(mount.rglob('aligned_specter_gpu_input.zip')), None)
if bundle is None:
    raise FileNotFoundError('Attach co3029-aligned-specter-gpu-input')
assert sha256(bundle.read_bytes()).hexdigest() == '481ecb5ca0131afea386173eee2a773259826c0713db9ce64b0c9529f0cd124a'
working = Path('/kaggle/working')
with ZipFile(bundle) as archive:
    archive.extractall(working)
project = working / 'project'
output = working / 'qwen_predictions'
output.mkdir(exist_ok=True)
''',
        '''subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
                'scikit-learn==1.6.1', 'transformers==4.53.3', 'peft==0.16.0', 'bitsandbytes==0.49.0'], check=True)
''' + f"(project / 'scripts/train_qwen_paper_oof.py').write_text({source!r}, encoding='utf-8')\n",
        '''import torch
import bitsandbytes as bnb
assert torch.cuda.is_available(), 'Select a Kaggle GPU accelerator'
for device in range(torch.cuda.device_count()):
    print(device, torch.cuda.get_device_name(device), round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2), 'GiB', flush=True)
encoded, state = bnb.functional.quantize_4bit(torch.randn(64, 64, device='cuda', dtype=torch.float16), quant_type='nf4')
assert torch.isfinite(bnb.functional.dequantize_4bit(encoded, state)).all(), 'The runtime failed the CUDA NF4 check'
del encoded, state
prefetch = (
    'from huggingface_hub import snapshot_download; '
    'from scripts.experiments.train_qwen_paper_oof import MODEL, REVISION; '
    'snapshot_download(MODEL, revision=REVISION, token=False, allow_patterns=["*.safetensors","*.json","*.txt"])'
)
subprocess.run([sys.executable, '-u', '-c', prefetch], cwd=project, check=True)
''',
        f"folds = {[args.pilot_fold] if args.pilot_fold else list(range(1, 6))!r}\n" + '''def start(device, assigned, modes):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), HF_HUB_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    command = [sys.executable, '-u', '-m', 'scripts.train_qwen_paper_oof', '--project', str(project),
               '--output', str(output), '--folds', *map(str, assigned), '--batch', '8', '--epochs', '1', '--modes', *modes]
    return subprocess.Popen(command, cwd=project, env=env)

workers = min(torch.cuda.device_count(), 2)
if len(folds) == 1 and workers == 2:
    processes = [start(0, folds, ['qwen_title', 'knn']), start(1, folds, ['qwen_neighbors'])]
else:
    processes = [start(device, folds[device::workers], ['qwen_title', 'qwen_neighbors', 'knn']) for device in range(workers)]
returns = [p.wait() for p in processes]
assert all(code == 0 for code in returns), returns
''',
        '''import json, numpy as np
from zipfile import ZIP_DEFLATED
files = sorted(output.glob('*.npz'))
assert len(files) == 3 * len(folds)
signatures = set()
for path in files:
    with np.load(path, allow_pickle=False) as data:
        signatures.add(data['signature'].item())
        assert data['valid'].shape == (len(data['valid_ids']), 5)
        assert data['test'].shape == (596, 5)
        for key in ('valid', 'test'):
            if not np.isfinite(data[key]).all():
                raise ValueError(path.name)
            np.testing.assert_allclose(data[key].sum(axis=1), 1, atol=1e-6)
assert len(signatures) == 1
(output/'manifest.json').write_text(json.dumps({'config': json.loads(signatures.pop()),
                                              'files': [p.name for p in files]}, indent=2))
with ZipFile(working/'qwen_paper_oof_results.zip', 'w', compression=ZIP_DEFLATED) as archive:
    for path in [*files, output/'manifest.json']:
        archive.write(path, path.name)
print('Saved qwen_paper_oof_results.zip')
''',
    ]
    for block in blocks:
        ast.parse(block)
        cells.append({"cell_type": "code", "metadata": {}, "source": block.splitlines(keepends=True),
                      "execution_count": None, "outputs": []})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
    encoded = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    if args.pilot_fold is None:
        ROOT.joinpath("experiments", "specter2_aligned", "notebooks", "other_encoders", NAME).write_text(encoded, encoding="utf-8")
    STAGE.mkdir(parents=True, exist_ok=True)
    STAGE.joinpath(NAME).write_text(encoded, encoding="utf-8")
    metadata = dict(id="lancheese1906/co3029-qwen3b-retrieval-oof", title="CO3029 Qwen3B Retrieval OOF", code_file=NAME,
                    language="python", kernel_type="notebook", is_private="true", enable_gpu="true", enable_internet="true",
                    machine_shape="NvidiaTeslaT4", dataset_sources=["lancheese1906/co3029-aligned-specter-gpu-input"],
                    competition_sources=[], kernel_sources=[], model_sources=[])
    STAGE.joinpath("kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(STAGE)


if __name__ == "__main__":
    main()
