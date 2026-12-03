"""Train an ordinal MiniLM/lexical model and evaluate one fixed SPECTER2 blend."""

from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from build_submission import SPECTER_ZIP, TEST_CSV, TRAIN_CSV, Policy, lexical_features, load_specter, priority_for
from evaluate import ROOT
from residual_ranker import BASELINE_PATH, FRACTION, metadata_features, summary_for
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = BASELINE_PATH.parents[2] / "results/experiments/aligned_specter_ensemble/ordinal_minilm"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def frozen_embeddings(papers):
    import torch
    import transformers.utils.import_utils as optional

    optional._torchvision_available = False
    optional._librosa_available = False
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(6)
    signature = sha256(papers[["id", "title"]].to_csv(index=False).encode()).hexdigest()
    cache = OUTPUT / f"minilm_embeddings_{REVISION[:12]}_{signature[:12]}.npz"
    ids = papers.id.to_numpy(dtype=str)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
            return data["values"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(papers), 64):
            batch = papers.title.iloc[start:start + 64].astype(str).tolist()
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vector = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.append(vector.numpy())
    values = normalize(np.concatenate(vectors)).astype(np.float32)
    np.savez_compressed(cache, ids=ids, values=values)
    return values


def train_ordinal(papers, train, folds, embeddings):
    n = len(train)
    test_rows = np.arange(n, len(papers))
    oof = np.full(n, np.nan)
    test_predictions = []
    labels = train.Label.to_numpy()
    meta_columns = metadata_features(papers).drop(columns=["log_author_count", "log_title_length"])
    meta = sparse.csr_matrix(meta_columns.to_numpy(dtype=float))
    embeddings = sparse.csr_matrix(embeddings.astype(float))
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)

    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        held_doi = set(doi.iloc[valid]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
        query = np.r_[valid, test_rows]
        word_fit, word_query = lexical_features(papers.title.iloc[fit], papers.title.iloc[query], "word", (1, 2))
        char_fit, char_query = lexical_features(papers.title.iloc[fit], papers.title.iloc[query], "char_wb", (3, 5))
        fit_x = sparse.hstack([embeddings[fit] * 2, word_fit, char_fit, meta[fit] * .35], format="csr")
        query_x = sparse.hstack([embeddings[query] * 2, word_query, char_query, meta[query] * .35], format="csr")
        above = []
        for threshold in (1, 2, 3, 4):
            model = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42)
            model.fit(fit_x, labels[fit] > threshold)
            above.append(model.predict_proba(query_x)[:, 1])
        # E[(Label-1)/4] is the average of the four cumulative probabilities.
        expected_gain = np.mean(above, axis=0)
        oof[valid] = expected_gain[:len(valid)]
        test_predictions.append(expected_gain[len(valid):])
        print(f"Ordinal model fold {fold}/5 complete", flush=True)
    return oof, np.mean(test_predictions, axis=0)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, s_oof, s_test = load_specter(train, test)
    papers = pd.concat([train, test], ignore_index=True)
    embedding = frozen_embeddings(papers)
    ordinal_oof, ordinal_test = train_ordinal(papers, train, folds, embedding)
    raw_oof, raw_test = s_oof[:, 0], s_test.mean(axis=0)[:, 0]
    blend_oof, blend_test = .80 * raw_oof + .20 * ordinal_oof, .80 * raw_test + .20 * ordinal_test
    if not all(np.isfinite(x).all() for x in (ordinal_oof, ordinal_test, blend_oof, blend_test)):
        raise ValueError("Nonfinite model scores")
    scores = {"title_baseline": raw_oof, "ordinal_minilm": ordinal_oof, "title80_ordinal20": blend_oof}
    summary, metrics = summary_for(train, test, folds, scores)
    for scope, table in metrics.items():
        table.to_csv(OUTPUT / f"{scope}_scores.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame({"id": train.id, "fold": folds, **scores}).to_csv(OUTPUT / "oof_scores.csv", index=False)
    pd.DataFrame({"id": test.id, "title_baseline": raw_test, "ordinal_minilm": ordinal_test,
                  "title80_ordinal20": blend_test}).to_csv(OUTPUT / "test_scores.csv", index=False)

    ids = test.id.to_numpy()
    baseline_file = pd.read_csv(BASELINE_PATH, dtype={"id": str})
    np.testing.assert_array_equal(baseline_file.id, ids)
    np.testing.assert_array_equal(baseline_file.priority, priority_for(Policy(raw_test, raw_test, FRACTION), ids))
    evidence = summary.loc[summary.policy == "title80_ordinal20"].set_index("scope")
    draws = evidence.loc[["venue_matched", "unstratified"]]
    qualified = bool((draws.mean_delta.ge(.005) & draws.win_fraction.ge(.70)).all() and evidence.loc["fold", "wins"] >= 4)
    candidate = None
    if qualified:
        priority = priority_for(Policy(blend_test, blend_test, FRACTION), ids)
        assert np.count_nonzero(priority) == 358 and not np.array_equal(priority, baseline_file.priority)
        candidate = ROOT / "submissions/candidates/aligned_specter80_ordinal_minilm20_top358.csv"
        proposed = pd.DataFrame({"id": ids, "priority": priority})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposed)
        else:
            proposed.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    (OUTPUT / "decision.json").write_text(json.dumps({
        "candidate": str(candidate) if candidate else None, "selected": 358, "qualified": qualified,
        "specter_archive_sha256": sha256(SPECTER_ZIP.read_bytes()).hexdigest(),
        "model": MODEL, "revision": REVISION,
        "criterion": "+0.005 and >=70% paired wins in both sample mixes, >=4/5 fold wins",
    }, indent=2), encoding="utf-8")
    print(summary.round(5).to_string(index=False))
    print("Candidate:", candidate)


if __name__ == "__main__":
    main()
