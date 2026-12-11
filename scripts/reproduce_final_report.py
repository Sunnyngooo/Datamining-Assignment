"""Verify the report submission files and recompute their OOF metric components."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/specter2_aligned"
ARTIFACTS = EXPERIMENT / "results"
REPORT = ROOT / "reports"
GPU_ARCHIVE = ARTIFACTS / "co3029_multibackbone_clean_gpu_results.zip"
ALIGNED_ARCHIVE = ARTIFACTS / "aligned_specter_oof_results.zip"
GPU_SHA256 = "656b8fa8dc6fd9d8c7d29dad38ccec93d42277b849a3265bfcee08aa1ea78520"
ALIGNED_SHA256 = "31347dd0bdf2f49a9c8f67d34c8e476eda13441af555e66d77756deac7e8d6c0"
BACKBONES = ("specter2", "scincl", "scibert")
GAIN = np.arange(5) / 4
FRACTION = 358 / 596

sys.path[:0] = [str(ROOT), str(EXPERIMENT / "scripts"), str(ARTIFACTS)]

from scripts.validate_submission import validate_submission
from src.metrics import compute_competition_score


def verified_submissions():
    rows = json.loads((REPORT / "kaggle_submission_evidence_20261211.json").read_text(encoding="utf-8-sig"))
    submissions = {}
    for row in rows:
        path = ROOT / row["file"]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"] or digest != row["kaggle_sha256"]:
            raise ValueError(f"Local/Kaggle SHA-256 mismatch for {path}")
        validate_submission(path, ROOT / "data/Test.csv")
        submissions[row["report_label"]] = path
        print(f"{row['report_label']}: {row['id']} | Public {row['public']} | {digest}")
    if sha256(GPU_ARCHIVE.read_bytes()).hexdigest() != GPU_SHA256:
        raise ValueError("GPU prediction ZIP differs from the archived Colab run")
    return submissions


def scores_from_archive(aligned_archive):
    import author_history as authors
    import build_submission as source
    import compact_abstract_delta as compact
    import confirm_calibrated_candidate as calibration
    import evaluate_daily_shortlist as daily
    import shortlist_verifier as verifier
    from evaluate_grade_distribution import read_distributions, validate_probabilities

    source.SPECTER_ZIP = aligned_archive
    source.EMBEDDINGS_ZIP = ARTIFACTS / "bge_title_embeddings.npz"
    compact.TRAINED = ARTIFACTS / "compact_abstract_output/graded_results"
    calibration.HERE = ARTIFACTS
    calibration.LOCAL_GPU_OUTPUT = ARTIFACTS / "venue_weighted_local_gpu"
    authors.ORDINAL_OUTPUT = verifier.ORDINAL_OUTPUT = ARTIFACTS / "ordinal_kaggle_output/ordinal_results"
    daily.HERE = ARTIFACTS

    train, test, oof, deployed, held, _ = compact.prepare_policies()
    folds, _, _ = source.load_specter(train, test)
    daily.load_policies(train, test, folds, oof, deployed, ARTIFACTS / "shortlist_20261207", probability_available=False)
    train_ids, test_ids = (frame.id.to_numpy(dtype=str) for frame in (train, test))

    def checked_grades(data, oof_key, test_key):
        for name, expected in (("train_ids", train_ids), ("test_ids", test_ids), ("folds", folds)):
            np.testing.assert_array_equal(data[name], expected)
        grades = data[oof_key].astype(np.float64), data[test_key].astype(np.float64)
        for values, ids in zip(grades, (train_ids, test_ids)):
            validate_probabilities(values, len(ids))
        return grades

    with ZipFile(GPU_ARCHIVE) as archive:
        gpu = []
        for model in BACKBONES:
            with np.load(BytesIO(archive.read(f"{model}_predictions.npz")), allow_pickle=False) as data:
                gpu.append(checked_grades(data, "oof_mean", "test_mean"))

    with np.load(ARTIFACTS / "bge_large_20261209/bge_large_dual.npz", allow_pickle=False) as data:
        bge_title = checked_grades(data, "oof_title", "test_title")
        bge_abstract = checked_grades(data, "oof_abs", "test_abs")
        has_abstract = data["train_has_abs"].astype(bool), data["test_has_abs"].astype(bool)

    def column(file, ids):
        values = pd.read_csv(file, dtype={"id": str}).set_index("id")["raw_gain"]
        if not values.index.is_unique or set(values.index) != set(ids):
            raise ValueError("Model prediction IDs differ from the data")
        return values.loc[ids].to_numpy(dtype=np.float64)

    model_outputs = ROOT / "results/model"
    multi_epoch = []
    raw_abstract_delta = []
    with ZipFile(aligned_archive) as archive:
        for prefix, ids in (("oof", train_ids), ("test_raw", test_ids)):
            multi_epoch.append([column(model_outputs / f"{prefix}_title_{epoch}_8seed.csv", ids) for epoch in ("e3", "e4", "e5")])
            title = column(archive.open(f"{prefix}_title_multiseed.csv"), ids)
            abstract = column(archive.open(f"{prefix}_abstract_multiseed.csv"), ids)
            raw_abstract_delta.append(abstract - title)

    listwise_oof, listwise_test, _ = read_distributions(
        ARTIFACTS / "listwise_local_output/graded_results", train, test, folds, [42]
    )
    listwise = listwise_oof @ GAIN, listwise_test.mean(0) @ GAIN
    policies = []
    for split, base in enumerate((oof, deployed)):
        gate, order = base["with_abstract_teacher_abstract"]
        author_delta = base[daily.AUTHOR][1] - base[compact.UTILITY_MODES[1]][1]
        policies.append(final_policies(gate, order, author_delta, [values[split] for values in gpu],
            bge_title[split], bge_abstract[split], has_abstract[split], raw_abstract_delta[split],
            multi_epoch[split], listwise[split]))
    return train, test, held, *policies


def final_policies(gate, order, author_delta, gpu, bge_title, bge_abstract, has_abstract, abstract_delta, epochs, listwise):
    from evaluate_multibackbone_clean import z_align

    def zero_shift(delta):
        shifted = np.zeros_like(delta)
        subset = delta[has_abstract]
        if subset.size:
            shifted[has_abstract] = np.clip(subset - subset.mean(), -.15, .15)
        return shifted

    gpu_gains = [probs @ GAIN for probs in gpu]
    bge = bge_title @ GAIN
    g3 = (sum(gpu) / 3.) @ GAIN
    g4 = sum(z_align(values, order) for values in (*gpu_gains, bge)) / 4.
    e34 = (epochs[0] + epochs[1]) / 2.
    e345 = sum(epochs) / 3.
    shifts = np.stack([z_align(values, gate) - gate for values in (*gpu_gains, bge, e34)])
    agreement = (shifts > 0).all(0) | (shifts < 0).all(0)
    selection = gate + np.where(agreement, .5 * np.clip(np.median(shifts, axis=0), -.10, .10), 0.)
    common = .5 * author_delta
    bge_dual = bge + .5 * zero_shift((bge_abstract - bge_title) @ GAIN)
    f1_order = .40 * order + .35 * g4 + .15 * z_align(e34, order) + .10 * z_align(listwise, order) + common
    f2_order = .55 * order + .25 * z_align(g3, order) + .20 * z_align(bge, order) + common
    f3_order = (.45 * order + .20 * z_align(g3, order) + .20 * z_align(bge_dual, order)
                + .15 * z_align(e345, order) + common + .20 * zero_shift(abstract_delta))
    return {"champion": (gate, order), "F1": (selection, f1_order), "F2": (gate, f2_order), "F3": (gate, f3_order)}


def evaluate_oof(train, held, policies):
    from evaluate_daily_shortlist import train_samples
    from evaluate_multibackbone_clean import EVAL_SEEDS
    from shortlist_verifier import make_priority

    ids, labels = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    records = []

    def score(scope, seed, rows, halves):
        for candidate, (gate, order) in policies.items():
            priority = make_priority(ids[rows], gate[rows], order[rows], fraction=FRACTION)
            for half in halves:
                metrics = compute_competition_score(labels[rows[half]], priority[half], ids[rows[half]])
                records.append(dict(scope=scope, candidate=candidate, seed=seed, **metrics))

    for scope, rows in (("pooled_oof", np.arange(len(train))), ("2022_plus_oof", np.flatnonzero(train.year.ge(2022)))):
        score(scope, 0, rows, [np.arange(len(rows))])
    for seeds in EVAL_SEEDS:
        for seed in seeds:
            rng = np.random.default_rng(seed + 1)
            for scope, _, _, rows in train_samples(train, held, seed):
                score(scope, seed, rows, np.array_split(rng.permutation(len(rows)), 2))

    result = pd.DataFrame(records).groupby(["scope", "candidate"], sort=False)[["relevance", "coverage", "score"]].mean()
    return result.rename(columns={"relevance": "Q", "coverage": "R", "score": "HM"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned-archive", type=Path, default=ALIGNED_ARCHIVE)
    parser.add_argument("--output", type=Path, default=REPORT / "final_reproduction")
    parser.add_argument("--verify-only", action="store_true", help="Verify submission and GPU ZIP hashes")
    args = parser.parse_args()
    submissions = verified_submissions()
    if args.verify_only:
        return
    if not args.aligned_archive.is_file():
        parser.error("Missing original aligned_specter_oof_results.zip. Supply it via --aligned-archive. "
                     "Use --verify-only for the archived submission and GPU ZIP checks.")
    if sha256(args.aligned_archive.read_bytes()).hexdigest() != ALIGNED_SHA256:
        parser.error("Aligned archive SHA-256 differs from the original evaluation manifest.")

    from shortlist_verifier import make_priority

    train, test, held, oof, deployed = scores_from_archive(args.aligned_archive)
    ids = test.id.to_numpy(dtype=str)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, pair in deployed.items():
        frame = pd.DataFrame({"id": ids, "priority": make_priority(ids, *pair, fraction=FRACTION)})
        archived = pd.read_csv(submissions[label], dtype={"id": str})
        pd.testing.assert_frame_equal(frame, archived, check_dtype=False, obj=label)
        frame.to_csv(args.output / f"{label}.csv", index=False)
    results = evaluate_oof(train, held, oof)
    results.to_csv(args.output / "oof_q_r.csv", float_format="%.10f")
    print(results.round(6).to_string())


if __name__ == "__main__":
    main()
