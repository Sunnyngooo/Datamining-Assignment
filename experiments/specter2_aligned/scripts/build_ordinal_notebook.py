"""Bundle the ordinal training source and comparison baseline into a Kaggle notebook."""

import ast
import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import inspect
import json
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat

from build_submission import Policy, SPECTER_ZIP, priority_for, score_rows
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, matching_venue_counts, summary_for
from src.metrics import compute_competition_score

HERE = Path(__file__).resolve().parent
FILENAME = "train_aligned_specter_ordinal_kaggle.ipynb"
SLUG = "lancheese1906/co3029-specter-ordinal-oof"


def make_notebook():
    gpu = nbformat.read(ROOT / "experiments/specter2_aligned/notebooks/core/train_aligned_oof_specter_kaggle.ipynb", as_version=4)
    data = BytesIO()
    with ZipFile(SPECTER_ZIP) as source, ZipFile(data, mode="w", compression=ZIP_DEFLATED) as target:
        for name in ("oof_title_multiseed.csv", "test_raw_title_multiseed.csv", "test_fold_raw_title_multiseed.csv"):
            target.writestr(name, source.read(name))
        target.writestr("baseline_submission.csv", BASELINE_PATH.read_bytes())
    payload = base64.b64encode(data.getvalue()).decode("ascii")
    model_source = (HERE / "train_ordinal_gpu.py").read_text(encoding="utf-8")
    helpers = "\n\n".join(inspect.getsource(function) for function in (
        Policy, priority_for, score_rows, matching_venue_counts, summary_for, compute_competition_score,
    ))
    cell = nbformat.v4.new_code_cell
    nb = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
        "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    })
    nb.cells = [
        nbformat.v4.new_markdown_cell("""# SPECTER2 ordinal with 5 folds

Predict four probabilities of crossing the label thresholds from 1 to 4, then average them to rank by expected gain. Each fold runs three epochs with one seed. Data and folds come from the verified bundle.

The comparison uses 80% SPECTER2 title score and 20% ordinal score, and both select 358 papers. The notebook compares them on OOF and writes a CSV when the preset bar is cleared on both sampling methods and at least four folds. See `ordinal_decision.json` in Output.
"""),
        gpu.cells[1],
        gpu.cells[2],
        gpu.cells[3],
        cell("""from pathlib import Path
import os, subprocess, sys
import torch

output = Path('/kaggle/working/ordinal_results')
output.mkdir(exist_ok=True)
script = script_path.with_name('train_ordinal_gpu.py')
script.write_text(""" + repr(model_source) + """, encoding='utf-8')

prefetch = '''from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import sys
sys.path.insert(0, sys.argv[1])
import train_aligned_oof_specter as base
AutoTokenizer.from_pretrained(base.MODEL_NAME, revision=base.MODEL_REVISION)
for name in ('config.json', 'pytorch_model.bin'):
    hf_hub_download(base.MODEL_NAME, name, revision=base.MODEL_REVISION)
print('SPECTER2 files cached', flush=True)
'''
subprocess.run([sys.executable, '-u', '-c', prefetch, str(script.parent)], check=True)
"""),
        cell("""import queue, threading, time

worker_count = min(2, torch.cuda.device_count())
messages = queue.Queue()
workers = []

def stream_worker(worker, process):
    for line in process.stdout:
        messages.put((worker, line))
    messages.put((worker, None))

for worker in range(worker_count):
    folds = [str(fold) for fold in range(1, 6) if (fold-1) % worker_count == worker]
    env = os.environ.copy()
    configured = env.get('CUDA_VISIBLE_DEVICES', '').split(',')
    env['CUDA_VISIBLE_DEVICES'] = configured[worker] if len(configured) >= worker_count and configured[worker] else str(worker)
    env['TOKENIZERS_PARALLELISM'] = 'false'
    command = [sys.executable, '-u', str(script), '--project', str(project_root),
               '--output', str(output), '--folds', *folds]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    workers.append(proc)
    threading.Thread(target=stream_worker, args=(worker, proc), daemon=True).start()

remaining = worker_count
started = time.monotonic()
try:
    with (output/'training.log').open('w', encoding='utf-8') as log:
        while remaining:
            try:
                worker, line = messages.get(timeout=45)
            except queue.Empty:
                print(f'Training processes active after {(time.monotonic()-started)/60:.1f} min', flush=True)
                continue
            if line is None:
                remaining -= 1
                if workers[worker].wait():
                    raise RuntimeError(f'GPU worker {worker} failed; see training.log')
                continue
            message = f'[GPU {worker}] {line}'
            print(message, end='', flush=True)
            log.write(message)
            log.flush()
finally:
    for proc in workers:
        if proc.poll() is None:
            proc.terminate()
"""),
        cell("""import base64, io, json, numpy as np, pandas as pd
from dataclasses import dataclass
from zipfile import ZipFile
FRACTION = .60

""" + helpers + """

reference_zip = base64.b64decode(""" + repr(payload) + """)
with ZipFile(io.BytesIO(reference_zip)) as ref:
    train = pd.read_csv(ref.open('oof_title_multiseed.csv'), dtype={'id':str})
    test = pd.read_csv(ref.open('test_raw_title_multiseed.csv'), dtype={'id':str})
    title_folds = pd.read_csv(ref.open('test_fold_raw_title_multiseed.csv'), dtype={'id':str})
    prior = pd.read_csv(ref.open('baseline_submission.csv'), dtype={'id':str})
fold_ids = train.fold.to_numpy()
ordinal = np.full(len(train), np.nan)
predictions = []
for fold in range(1, 6):
    mask = fold_ids == fold
    with np.load(output/f'ordinal_fold{fold}.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['valid_ids'], train.id[mask])
        np.testing.assert_array_equal(data['test_ids'], test.id)
        ordinal[mask] = data['valid']
        predictions.append(data['test'])
ordinal_test = np.mean(predictions, axis=0)
assert np.isfinite(ordinal).all() and np.isfinite(ordinal_test).all()
gain = train.raw_gain.to_numpy()
test_gain = np.stack([title_folds.loc[title_folds.fold == fold].set_index('id')
                     .loc[test.id, 'raw_gain'].to_numpy(dtype=float) for fold in range(1, 6)]).mean(axis=0)
np.testing.assert_allclose(test_gain, test.raw_gain, atol=1e-8, rtol=1e-6)
mixed = .80*gain + .20*ordinal
mixed_test = .80*test_gain + .20*ordinal_test
summary, metrics = summary_for(train, test, fold_ids, {'title_baseline': gain, 'ordinal': ordinal, 'title80_ordinal20': mixed})
summary.to_csv(output/'ordinal_summary.csv', index=False)
for scope, table in metrics.items():
    table.to_csv(output/f'{scope}_scores.csv', index=False)
train.assign(ordinal_gain=ordinal, mixed_gain=mixed).to_csv(output/'ordinal_oof.csv', index=False)
test.assign(ordinal_gain=ordinal_test, mixed_gain=mixed_test).to_csv(output/'ordinal_test.csv', index=False)
margin = summary.loc[summary.policy.eq('title80_ordinal20')].set_index('scope')
draws = margin.loc[['venue_matched', 'unstratified']]
pass_rule = bool((draws.mean_delta.ge(.005) & draws.win_fraction.ge(.70)).all() and margin.loc['fold', 'wins'] >= 4)
ids = test.id.to_numpy()
np.testing.assert_array_equal(prior.id, ids)
np.testing.assert_array_equal(prior.priority, priority_for(Policy(test_gain, test_gain, FRACTION), ids))
candidate = None
if pass_rule:
    priority = priority_for(Policy(mixed_test, mixed_test, FRACTION), ids)
    assert pd.Index(ids).is_unique and len(ids) == 596 and np.count_nonzero(priority) == 358
    assert not np.array_equal(priority, prior.priority)
    candidate = 'aligned_specter80_ordinal20_top358.csv'
    pd.DataFrame({'id': ids, 'priority': priority}).to_csv(output/candidate, index=False)
decision = {'candidate': candidate, 'selected': 358, 'baseline_public_reference': .66859,
            'criteria': '+0.005 and >=70% paired wins in both sample mixes, >=4/5 fold wins'}
(output/'ordinal_decision.json').write_text(json.dumps(decision, indent=2))
print(summary.round(5).to_string(index=False))
print(decision)
"""),
    ]
    for entry in nb.cells:
        if entry.cell_type == "code":
            ast.parse(entry.source)
            entry.outputs = []
            entry.execution_count = None
    nbformat.validate(nb)
    return nb


def main():
    path = ROOT / "experiments/specter2_aligned/notebooks/losses_and_calibration" / FILENAME
    nbformat.write(make_notebook(), path)
    staging = Path(tempfile.gettempdir()) / "codex_specter_ordinal_kaggle"
    staging.mkdir(exist_ok=True)
    source = path.read_bytes()
    assert len(source) < 900_000
    (staging / FILENAME).write_bytes(source)
    metadata = {"id": SLUG, "title": "CO3029 SPECTER Ordinal OOF", "code_file": FILENAME,
                "language": "python", "kernel_type": "notebook", "is_private": "true",
                "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": ["lancheese1906/co3029-aligned-specter-gpu-input"],
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (staging / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(path, len(source), sha256(source).hexdigest())
    print(staging)


if __name__ == "__main__":
    main()
