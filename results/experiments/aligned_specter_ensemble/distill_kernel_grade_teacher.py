"""Distill regularized, cross-fitted title-plus-abstract kernel predictions."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from sklearn.metrics import log_loss
from sklearn.preprocessing import normalize
import torch

from train_privileged_abstract import (OUTPUT, SEEDS, YEAR_BLOCKS, fit_student, remove_duplicates,
                                      train_scaled_features, validate_probabilities)
from abstract_sections import embed_sections, load_sections
from build_submission import TEST_CSV, TRAIN_CSV, load_embeddings, load_specter
from evaluate_grade_distribution import GAIN
from fetch_openalex_metadata import doi_keys
from shortlist_verifier import make_priority
from specter_adapter_ablation import embed
from src.data.data import load_input
from src.data.text import normalize_title
from src.metrics import compute_competition_score


def cosine_kernel(values):
    unit = normalize(values.astype(np.float32))
    cosine = (unit @ unit.T).clip(-1, 1)
    return np.exp(-3 * (1 - cosine))


def fit_predict(matrix, targets, fit, held):
    values = matrix[np.ix_(fit, fit)].astype(np.float64)
    values.flat[::len(fit) + 1] += 1.
    prior = targets[fit].mean(0)
    coefficients = cho_solve(cho_factor(values, overwrite_a=True), targets[fit] - prior)
    estimate = matrix[np.ix_(held, fit)] @ coefficients + prior
    estimate = estimate.clip(.005, 1.)
    return estimate / estimate.sum(1, keepdims=True)


def crossfit(fit, folds, titles, dois, kernels, supported, labels):
    matched = fit[supported[fit]]
    probabilities = [np.zeros((len(labels), 5), dtype=np.float32) for _ in kernels]
    one_hot = np.eye(5)[labels]
    for fold in np.unique(folds[matched]):
        held = matched[folds[matched] == fold]
        other = remove_duplicates(matched[folds[matched] != fold], held, titles, dois)
        for target, kernel in zip(probabilities, kernels):
            target[held] = fit_predict(kernel, one_hot, other, held)
    for values in probabilities:
        validate_probabilities(values[matched], len(matched))
    loss = [log_loss(labels[matched], values[matched], labels=np.arange(5)) for values in probabilities]
    return probabilities[1][fit], loss


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, _, _ = load_specter(train, test)
    labels = train.Label.to_numpy(dtype=int) - 1
    ids = train.id.to_numpy(dtype=str)
    rows = np.arange(len(train))
    test_rows = np.arange(len(train), len(train) + len(test))
    titles, dois = normalize_title(train.title), doi_keys(train)
    papers = pd.concat((train, test), ignore_index=True)
    raw = (*embed(papers).values(), load_embeddings(papers.id.to_numpy()))
    metadata = pd.get_dummies(papers[["venue", "year"]], columns=["venue"], dtype=float).fillna(0)
    supported, starts, ends = load_sections(papers)
    abstract = embed_sections(papers, supported, starts, ends)
    title_kernel = sum(cosine_kernel(values[:len(train)]) for values in raw) / len(raw)
    venues = train.venue.to_numpy(dtype=str)
    title_kernel += .10 * (venues[:, None] == venues[None, :])
    kernels = title_kernel, title_kernel + .50 * cosine_kernel(abstract[:len(train)])
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros((len(train), 5), dtype=np.float32)
    predicted, records = [], []
    splits = [("grouped_oof", str(index), index, folds == index) for index in range(1, 6)]
    splits += [("held_year", f"{start}-{end}", index, train.year.between(start, end).to_numpy(dtype=bool))
               for index, (start, end) in enumerate(YEAR_BLOCKS, 1)]
    for scope, name, seed_offset, mask in splits:
        held = rows[mask]
        fit = remove_duplicates(rows[~mask], held, titles, dois)
        query = np.r_[held, test_rows] if scope == "grouped_oof" else held
        matched = supported[fit]
        semantics = np.zeros((len(fit), 48), dtype=np.float32)
        semantics[matched] = PCA(n_components=48, whiten=True, random_state=42).fit_transform(abstract[fit[matched]]).clip(-4, 4)
        soft, losses = crossfit(fit, folds, titles, dois, kernels, supported, labels)
        features = train_scaled_features(raw, metadata, fit)
        scores = np.mean([fit_student(features[fit], features[query], labels[fit], semantics, matched, soft,
                                      "soft_grade_teacher", seed + 1000 * seed_offset, device) for seed in SEEDS], axis=0)
        validate_probabilities(scores, len(query))
        if scope == "grouped_oof":
            oof[held] = scores[:len(held)]
            predicted.append(scores[len(held):])
        gain = scores[:len(held)] @ GAIN
        priority = make_priority(ids[held], gain, gain)
        metrics = compute_competition_score(labels[held] + 1, priority, ids[held])
        records.append(dict(scope=scope, block=name, title_logloss=losses[0], abstract_logloss=losses[1], **metrics))
        print(f"Kernel teacher {scope} {name} | logloss {losses[0]:.5f} -> {losses[1]:.5f} | score {metrics['score']:.5f}", flush=True)
    save = OUTPUT / "kernel_grade_predictions.npz"
    with save.with_suffix(".tmp").open("wb") as output:
        np.savez_compressed(output, ids=ids, test_ids=test.id.to_numpy(dtype=str), folds=folds,
                            oof=oof, test=np.stack(predicted).mean(0), test_folds=np.stack(predicted))
    save.with_suffix(".tmp").replace(save)
    pd.DataFrame(records).to_csv(OUTPUT / "kernel_teacher_scores.csv", index=False)
    (OUTPUT / "kernel_teacher.json").write_text(json.dumps(dict(seeds=SEEDS, abstract_kernel_weight=.5,
        penalty=1., source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
