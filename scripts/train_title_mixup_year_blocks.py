"""Evaluate venue-constrained representation mixup on the paired year blocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from scripts.train_abstract_teacher_year_blocks import (
    ABSTRACT_DIM, BATCH, EPOCHS, FRACTION, MIXUP_LOSS_WEIGHT, MIXUP_PRIMARY,
    MODEL, REVISION, SEED, YEAR_BLOCKS, fold_rows, load_input_bundle, score_prediction, train_pair,
)


def load_control(directory, bundle_hash):
    config = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["config"]
    expected = dict(data_sha256=bundle_hash, model=MODEL, revision=REVISION, batch=BATCH, epochs=EPOCHS,
                    fraction=FRACTION, seed=SEED, year_blocks=[list(block) for block in YEAR_BLOCKS], smoke=False)
    if any(config.get(key) != value for key, value in expected.items()) or config["modes"].get("title_control") != 0:
        raise ValueError("Cached title controls use a different evaluation protocol")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("This experiment requires CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    frame, _, verified = load_input_bundle(args.input, include_abstract=False)
    labels = frame.label.to_numpy(dtype=np.int64)
    ids = frame.id.to_numpy(dtype=str)
    venues = pd.factorize(frame.venue, sort=True)[0]
    target = np.zeros((len(frame), ABSTRACT_DIM), dtype=np.float32)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    text = [f"Title: {paper.title} [SEP] Venue: {paper.venue}; Year: {paper.year}" for paper in frame.itertuples(index=False)]
    tokens = tokenizer(text, max_length=96, truncation=True)
    data_hash = sha256(args.input.read_bytes()).hexdigest()
    control_config = load_control(args.control, data_hash)
    epochs = 1 if args.smoke else EPOCHS
    config = dict(model=MODEL, revision=REVISION, seed=SEED, batch=BATCH, epochs=epochs, fraction=FRACTION,
                  year_blocks=YEAR_BLOCKS, data_sha256=data_hash, smoke=args.smoke,
                  control_code_sha256=control_config["code_sha256"],
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  trainer_sha256=sha256(Path(train_pair.__code__.co_filename).read_bytes()).hexdigest(),
                  augmentation=dict(neighbor="nearest in current batch within venue by cosine",
                                    main_fraction=MIXUP_PRIMARY, loss_fraction=MIXUP_LOSS_WEIGHT))
    signature = json.dumps(config, sort_keys=True)
    args.output.mkdir(exist_ok=True, parents=True)
    results = []
    for index, (start, end) in enumerate(YEAR_BLOCKS, 1):
        fit, held = fold_rows(frame, start, end)
        if args.smoke:
            fit = fit[np.linspace(0, len(fit) - 1, 80, dtype=int)]
            held = held[:48]
        seed = SEED + 1000 * index
        print(f"{start}-{end} | mixup | fit {len(fit)} | held out {len(held)}", flush=True)
        path = args.output / f"{start}-{end}_mixup.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved["signature"].item() != signature:
                    raise ValueError(f"Incompatible checkpoint {path}")
                np.testing.assert_array_equal(saved["ids"], ids[held])
                mixed = saved["probabilities"]
        else:
            mixed, losses, _ = train_pair(tokenizer, tokens, labels - 1, fit, held, target, verified, seed,
                                          weight=0., epochs=epochs, device=device, mix_venues=venues)
            with path.with_suffix(".part").open("wb") as file:
                np.savez_compressed(file, signature=signature, ids=ids[held], probabilities=mixed, losses=losses)
            path.with_suffix(".part").replace(path)
        with np.load(args.control / f"{start}-{end}_title_control.npz", allow_pickle=False) as cached:
            if json.loads(cached["signature"].item()) != control_config:
                raise ValueError("Cached controls contain mixed training configurations")
            if args.smoke:
                np.testing.assert_array_equal(cached["ids"][:len(held)], ids[held])
                baseline = cached["probabilities"][:len(held)]
            else:
                np.testing.assert_array_equal(cached["ids"], ids[held])
                baseline = cached["probabilities"]
        for name, scores in (("title_control", baseline), ("mixup", mixed)):
            results.append(dict(start=start, end=end, method=name, **score_prediction(ids[held], labels[held], scores)))
        if args.smoke:
            break
    table = pd.DataFrame(results)
    paired = table.pivot(index=["start", "end"], columns="method", values="score").reset_index()
    paired["delta"] = paired.mixup - paired.title_control
    table.to_csv(args.output / "scores.csv", index=False)
    paired.to_csv(args.output / "paired_deltas.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps(
        dict(config=config, mean_paired_delta=float(paired.delta.mean()), wins=int(paired.delta.gt(0).sum())),
        indent=2) + "\n", encoding="utf-8")
    print(paired.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
