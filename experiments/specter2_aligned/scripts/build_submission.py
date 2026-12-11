"""Train a local kernel model and evaluate fixed policies for the aligned SPECTER2 run."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from evaluate import DOWNLOADS, OUTPUT, ROOT, align, read_csv
from scripts.validate_submission import validate_submission
from src.data.data import load_input
from src.metrics import compute_competition_score

SPECTER_ZIP = DOWNLOADS / "aligned_specter_oof_results.zip"
EMBEDDINGS_ZIP = DOWNLOADS / "priority_ensemble_results.zip"
TRAIN_CSV = ROOT / "data/train.csv"
TEST_CSV = ROOT / "data/Test.csv"


@dataclass(frozen=True)
class Policy:
    gate: np.ndarray
    rank: np.ndarray
    fraction: float


def load_specter(train, test):
    with ZipFile(SPECTER_ZIP) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for path in (TRAIN_CSV, TEST_CSV):
            if sha256(path.read_bytes()).hexdigest() != manifest["data_sha256"][path.name]:
                raise ValueError(f"Input hash differs from the SPECTER2 run: {path}")
        oof = align(read_csv(archive, "oof_title_multiseed.csv"), train.id)
        test_fold = read_csv(archive, "test_fold_raw_title_multiseed.csv")
        fold_ref = align(read_csv(archive, "folds.csv"), train.id)
        test_raw = align(read_csv(archive, "test_raw_title_multiseed.csv"), test.id)
    np.testing.assert_array_equal(oof.Label, train.Label)
    np.testing.assert_array_equal(oof.venue, train.venue)
    np.testing.assert_array_equal(oof.fold, fold_ref.fold)
    if fold_ref.groupby("group", dropna=True).fold.nunique().gt(1).any():
        raise ValueError("A normalized title occurs in multiple folds")
    np.testing.assert_array_equal(np.unique(oof.fold), np.arange(1, 6))
    np.testing.assert_array_equal(np.unique(test_fold.fold), np.arange(1, 6))
    cols = ["raw_gain", "worthwhile_probability"]
    test_by_fold = np.stack([
        align(test_fold.loc[test_fold.fold == fold], test.id)[cols].to_numpy(dtype=float)
        for fold in range(1, 6)
    ])
    np.testing.assert_allclose(test_by_fold.mean(axis=0), test_raw[cols], atol=1e-8, rtol=1e-6)
    return oof.fold.to_numpy(), oof[cols].to_numpy(dtype=float), test_by_fold


def load_embeddings(ids, source=None):
    source = Path(source) if source is not None else EMBEDDINGS_ZIP
    if source.suffix.lower() == ".npz":
        data = source
    else:
        with ZipFile(source) as archive:
            data = BytesIO(archive.read("results/experiments/bge_title_embeddings.npz"))
    with np.load(data, allow_pickle=False) as file:
        stored_ids, vectors = file["ids"].astype(str), file["bge_title"]
    id_index = pd.Index(stored_ids)
    if not id_index.is_unique or set(stored_ids) != set(ids):
        raise ValueError("Embedding IDs differ from train and test IDs")
    if vectors.shape[0] != len(ids) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding array")
    return normalize(vectors[id_index.get_indexer(ids)].astype(np.float64))


def lexical_features(fit_titles, query_titles, analyzer, ngram_range):
    mapping = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range,
                              min_df=2, sublinear_tf=True, dtype=np.float64)
    fit = mapping.fit_transform(fit_titles)
    query = mapping.transform(query_titles)
    return fit, query


def kernel_for(train_block, query_block, embeddings, fit_rows, query_rows):
    fit_embed, query_embed = embeddings[fit_rows], embeddings[query_rows]
    fit_cosine = np.clip(fit_embed @ fit_embed.T, -1, 1)
    query_cosine = np.clip(query_embed @ fit_embed.T, -1, 1)
    fit_kernel = .55 * np.exp(-3 * (1 - fit_cosine))
    query_kernel = .55 * np.exp(-3 * (1 - query_cosine))

    for analyzer, ngrams, weight in (("word", (1, 2), .15), ("char_wb", (3, 5), .15)):
        train_text, query_text = lexical_features(train_block.title, query_block.title, analyzer, ngrams)
        fit_kernel += weight * (train_text @ train_text.T).toarray()
        query_kernel += weight * (query_text @ train_text.T).toarray()

    fit_venue = train_block.venue.to_numpy()
    query_venue = query_block.venue.to_numpy()
    fit_same_venue = fit_venue[:, None] == fit_venue[None, :]
    query_same_venue = query_venue[:, None] == fit_venue[None, :]
    fit_year = train_block.year.to_numpy(dtype=float, na_value=np.nan)
    query_year = query_block.year.to_numpy(dtype=float, na_value=np.nan)
    fit_year_gap = np.abs(fit_year[:, None] - fit_year[None, :])
    query_year_gap = np.abs(query_year[:, None] - fit_year[None, :])
    fit_kernel += .07 * fit_same_venue + .08 * fit_same_venue * np.nan_to_num(np.exp(-fit_year_gap / 5))
    query_kernel += .07 * query_same_venue + .08 * query_same_venue * np.nan_to_num(np.exp(-query_year_gap / 5))
    return fit_kernel, query_kernel


def train_local_kernel(train, test, folds, *, fit_weights=None):
    combined = pd.concat([train, test], ignore_index=True)
    embeddings = load_embeddings(combined.id.to_numpy())
    test_rows = np.arange(len(train), len(combined))
    oof = np.full((len(train), 2), np.nan)
    test_models = []
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    for fold in range(1, 6):
        valid_rows = np.flatnonzero(folds == fold)
        # Exclude duplicate DOI records even when their title spellings differ.
        held_out_doi = set(doi.iloc[valid_rows]) - {""}
        fit_rows = np.flatnonzero((folds != fold) & ~doi.isin(held_out_doi).to_numpy())
        query_rows = np.r_[valid_rows, test_rows]
        fit = train.iloc[fit_rows]
        kernels = kernel_for(fit, combined.iloc[query_rows], embeddings, fit_rows, query_rows)
        fit_kernel, query_kernel = kernels
        labels = fit.Label.to_numpy(dtype=float)
        targets = np.column_stack(((labels - 1) / 4, labels > 1))
        if fit_weights is None:
            fit_kernel.flat[::len(fit) + 1] += 1.0
            center = targets.mean(axis=0)
        else:
            weights = np.asarray(fit_weights(fit.venue, test.venue), dtype=float)
            if weights.shape != (len(fit),) or not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("Kernel fit weights must be finite and positive per fit paper")
            fit_kernel.flat[::len(fit) + 1] += 1.0 / weights
            center = np.average(targets, axis=0, weights=weights)
        coefficients = cho_solve(cho_factor(fit_kernel, overwrite_a=True), targets - center)
        predictions = query_kernel @ coefficients + center
        oof[valid_rows] = predictions[:len(valid_rows)]
        test_models.append(predictions[len(valid_rows):])
        print(f"Local kernel fold {fold}/5 | fit {len(fit_rows)} | OOF {len(valid_rows)}", flush=True)
    return oof, np.stack(test_models)


def percentile_within_folds(values, folds):
    return pd.DataFrame(values).groupby(folds).rank(pct=True).to_numpy()


def percentile_within_test_model(values):
    return np.stack([pd.DataFrame(model).rank(pct=True).to_numpy() for model in values]).mean(axis=0)


def policies(raw_specter, specter, local):
    raw_gain = raw_specter[:, 0]
    gain, probability = specter.T
    local_gain, local_gate = local.T
    blend_gain = .8 * gain + .2 * local_gain
    blend_gate = .8 * probability + .2 * local_gate
    return {
        "title_gain_333": Policy(raw_gain, raw_gain, 333 / 596),
        "title_gain_60": Policy(raw_gain, raw_gain, .60),
        "title_rank_60": Policy(gain, gain, .60),
        "title_probability_gate_60": Policy(probability, gain, .60),
        "title_joint_gate_60": Policy(.75 * gain + .25 * probability, gain, .60),
        "title_kernel_blend_60": Policy(blend_gain, blend_gain, .60),
        "title_kernel_joint_gate_60": Policy(.75 * blend_gain + .25 * blend_gate, blend_gain, .60),
    }


def priority_for(policy, ids):
    count = round(policy.fraction * len(ids))
    chosen = np.lexsort((ids, -policy.gate))[:count]
    rank_order = np.lexsort((ids[chosen], -policy.rank[chosen]))
    priority = np.zeros(len(ids), dtype=int)
    priority[chosen[rank_order]] = np.arange(count, 0, -1)
    return priority


def score_rows(policy, labels, ids, rows):
    subset = Policy(policy.gate[rows], policy.rank[rows], policy.fraction)
    return compute_competition_score(labels[rows], priority_for(subset, ids[rows]), ids[rows])


def compare(train, test, folds, oof_policies):
    eligible = np.flatnonzero(train.venue.isin(test.venue.unique()).to_numpy())
    labels, ids = train.Label.to_numpy(), train.id.to_numpy()
    rng = np.random.default_rng(42)
    samples = [rng.choice(eligible, size=298, replace=False) for _ in range(500)]
    fold_rows = [eligible[folds[eligible] == i] for i in range(1, 6)]
    paired = pd.DataFrame({
        name: [score_rows(policy, labels, ids, rows)["score"] for rows in samples]
        for name, policy in oof_policies.items()
    })
    by_fold = pd.DataFrame({
        name: [score_rows(policy, labels, ids, rows)["score"] for rows in fold_rows]
        for name, policy in oof_policies.items()
    }, index=pd.Index(range(1, 6), name="fold"))
    pooled = pd.DataFrame({
        name: score_rows(policy, labels, ids, eligible) for name, policy in oof_policies.items()
    }).T.rename(columns={"score": "pooled_score"})
    baseline = "title_rank_60"
    delta = paired.sub(paired[baseline], axis=0)
    summary = pooled.assign(
        mean=paired.mean(), sd=paired.std(), mean_delta=delta.mean(),
        paired_wins=delta.gt(0).mean(), fold_wins=by_fold.gt(by_fold[baseline], axis=0).sum(),
        delta_q05=delta.quantile(.05), delta_q95=delta.quantile(.95),
    ).sort_values("mean", ascending=False)
    return summary, by_fold, paired


def main():
    train, _ = load_input(TRAIN_CSV, train_flag=True)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, s_oof, s_test = load_specter(train, test)
    k_oof, k_test = train_local_kernel(train, test, folds)
    if not all(np.isfinite(scores).all() for scores in (s_oof, s_test, k_oof, k_test)):
        raise ValueError("Incomplete or nonfinite OOF/test predictions")
    oof = policies(s_oof, percentile_within_folds(s_oof, folds), percentile_within_folds(k_oof, folds))
    deploy = policies(s_test.mean(axis=0), percentile_within_test_model(s_test), percentile_within_test_model(k_test))
    summary, by_fold, paired = compare(train, test, folds, oof)
    summary.to_csv(OUTPUT / "submission_policy_summary.csv", index_label="policy")
    by_fold.to_csv(OUTPUT / "submission_policy_folds.csv")
    paired.to_csv(OUTPUT / "submission_policy_samples.csv", index_label="draw")
    # Compare changes to the same coverage and rank preprocessing. The raw-gain
    # policy is the fallback if a change has only a small or inconsistent edge.
    alternatives = summary.drop(index=["title_gain_333", "title_gain_60", "title_rank_60"])
    passing = alternatives.loc[(alternatives.mean_delta >= .005) & (alternatives.paired_wins >= .70)
                               & (alternatives.fold_wins >= 4) & (alternatives["mean"] > summary.loc["title_gain_60", "mean"])]
    winner = passing.index[0] if not passing.empty else "title_gain_60"
    priority = priority_for(deploy[winner], test.id.to_numpy())
    prefix = f"aligned_specter_{winner}_top{np.count_nonzero(priority)}"
    path = ROOT / "submissions/candidates" / (prefix + ".csv")
    candidate = pd.DataFrame({"id": test.id, "priority": priority})
    if not path.exists():
        candidate.to_csv(path, index=False, mode="x")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(path, dtype={"id": str}), candidate)
    row_count = validate_submission(path, TEST_CSV)
    assert row_count == 596 and np.count_nonzero(priority) == round(deploy[winner].fraction * row_count)
    model_scores = pd.DataFrame({"id": test.id, "title_gain": s_test.mean(axis=0)[:, 0],
                                 "title_probability": s_test.mean(axis=0)[:, 1],
                                 "kernel_gain": k_test.mean(axis=0)[:, 0], "kernel_gate": k_test.mean(axis=0)[:, 1]})
    model_scores.to_csv(OUTPUT / "submission_policy_raw_test.csv", index=False)
    (OUTPUT / "submission_decision.json").write_text(json.dumps({
        "candidate": str(path), "policy": winner, "selected": int(np.count_nonzero(priority)),
        "source_hashes": {p.name: sha256(p.read_bytes()).hexdigest() for p in (SPECTER_ZIP, EMBEDDINGS_ZIP)},
        "candidate_sha256": sha256(path.read_bytes()).hexdigest(),
        "validation": {"folds": 5, "paired_draws": 500, "draw_size": 298,
                       "minimum_delta": .005, "minimum_win_fraction": .70, "minimum_fold_wins": 4},
        "score_table": "submission_policy_summary.csv",
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(), flush=True)
    print(f"Validated {row_count} IDs | Selected {np.count_nonzero(priority)} | {path}", flush=True)


if __name__ == "__main__":
    main()
