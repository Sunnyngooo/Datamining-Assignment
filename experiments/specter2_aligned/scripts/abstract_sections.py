"""Evaluate abstract-specific evidence using isolated beginning and ending sections."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import normalize

from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, kernel_for, load_embeddings, load_specter
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT, align, read_csv
from ordinal_minilm import MODEL, REVISION
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "abstract_sections"
INPUT_BUNDLE = ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.zip"
SECTION_WORDS = 96
TOKENS = 144
ABSTRACT_KERNEL_WEIGHT = .20
SEEDS = (42, 137)
TRIALS = ("title80_section_kernel20", "section_delta_gate")


def load_sections(papers):
    with ZipFile(INPUT_BUNDLE) as bundle:
        matches = align(read_csv(bundle, "project/data/abstract_matches.csv"), papers.id)
    text = matches.abstract.fillna("").str.strip()
    reliable = matches.status.str.casefold().eq("matched") & matches.title_similarity.ge(.95) & text.str.len().ge(100)

    def split(text):
        words = text.split()
        return " ".join(words[:SECTION_WORDS]), " ".join(words[-SECTION_WORDS:])

    starts, ends = zip(*(split(abstract) for abstract in text[reliable]))
    return reliable.to_numpy(), list(starts), list(ends)


def embed_sections(papers, reliable, starts, ends):
    manifest = {"model": MODEL, "revision": REVISION, "tokens": TOKENS, "ids": papers.id[reliable].tolist(),
                "first": starts, "last": ends}
    signature = sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    cache = OUTPUT / f"abstract_sections_{signature[:16]}.npz"
    ids = papers.id.to_numpy(dtype=str)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["ids"], ids)
            np.testing.assert_array_equal(stored["reliable"], reliable)
            vectors = stored["embedding"]
    else:
        import torch
        import transformers.utils.import_utils as optional
        optional._torchvision_available = False
        optional._librosa_available = False
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(6)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL, revision=REVISION, local_files_only=True).eval()

        def encode(text, truncation_side):
            tokenizer.truncation_side = truncation_side
            vectors = []
            with torch.inference_mode():
                for start in range(0, len(text), 48):
                    inputs = tokenizer(text[start:start+48], truncation=True, padding=True,
                                       max_length=TOKENS, return_tensors="pt")
                    hidden = model(**inputs).last_hidden_state
                    mask = inputs.attention_mask.unsqueeze(-1)
                    vectors.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).numpy())
                    if (start // 48 + 1) % 10 == 0:
                        print(f"Encode {truncation_side}-truncated sections: {min(start+48, len(text))}/{len(text)}", flush=True)
            return normalize(np.concatenate(vectors))

        encoded = normalize(np.hstack((encode(starts, "right"), encode(ends, "left"))))
        vectors = np.zeros((len(papers), encoded.shape[1]), dtype=np.float32)
        vectors[reliable] = encoded
        with cache.with_suffix(".part").open("wb") as output:
            np.savez_compressed(output, ids=ids, reliable=reliable, embedding=vectors)
        cache.with_suffix(".part").replace(cache)
    if vectors.shape[0] != len(ids) or not np.isfinite(vectors).all():
        raise ValueError("Missing or nonfinite section embeddings")
    return vectors.astype(np.float64)


def section_kernel(embeddings, mask, left, right):
    cosine = np.clip(embeddings[left] @ embeddings[right].T, -1, 1)
    return np.exp(-3 * (1 - cosine)) * (mask[left, None] & mask[None, right])


def fit_predict(fit_kernel, query_kernel, targets):
    center = targets.mean(axis=0)
    fit_kernel.flat[::len(targets) + 1] += 1.0
    coefficients = cho_solve(cho_factor(fit_kernel, overwrite_a=True), targets - center)
    return query_kernel @ coefficients + center


def paired_kernels(train, test, folds):
    papers = pd.concat([train, test], ignore_index=True)
    title_embedding = load_embeddings(papers.id.to_numpy())
    reliable, beginnings, endings = load_sections(papers)
    abstract_embedding = embed_sections(papers, reliable, beginnings, endings)
    test_rows = np.arange(len(train), len(papers))
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    form = {mode: np.full((len(train), 2), np.nan) for mode in ("title", "sections")}
    predicted = {mode: [] for mode in form}
    for fold in range(1, 6):
        valid = np.flatnonzero(folds == fold)
        held_doi = set(doi.iloc[valid]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
        query = np.r_[valid, test_rows]
        labels = train.Label.iloc[fit].to_numpy(dtype=float)
        targets = np.column_stack(((labels - 1) / 4, labels > 1))
        title_fit, title_query = kernel_for(train.iloc[fit], papers.iloc[query], title_embedding, fit, query)
        section_fit = title_fit + ABSTRACT_KERNEL_WEIGHT * section_kernel(abstract_embedding, reliable, fit, fit)
        section_query = title_query + ABSTRACT_KERNEL_WEIGHT * section_kernel(abstract_embedding, reliable, query, fit)
        for name, k_fit, k_query in (("title", title_fit, title_query), ("sections", section_fit, section_query)):
            out = fit_predict(k_fit, k_query, targets)
            form[name][valid] = out[:len(valid)]
            predicted[name].append(out[len(valid):])
        print(f"Title/abstract ablation fold {fold}/5 complete", flush=True)
    return form, {name: np.stack(output) for name, output in predicted.items()}, reliable


def policies(title, ordinal, upper, kernels, reliable):
    old_order = title + .2 * upper
    ordinal_mix = .8 * title + .2 * ordinal
    title_gain, section_gain = kernels["title"][:, 0], kernels["sections"][:, 0]
    return {
        "title_baseline": (title, title),
        "upper_tail_reference": (title, old_order),
        "ordinal_reference": (ordinal_mix, ordinal_mix),
        "static_combination": (ordinal_mix, old_order),
        "title_kernel_only": (title_gain, title_gain),
        "section_kernel_only": (section_gain, section_gain),
        "title80_title_kernel20": (.8 * title + .2 * title_gain, old_order),
        "title80_section_kernel20": (.8 * title + .2 * section_gain, old_order),
        "section_delta_gate": (title + .5 * (section_gain - title_gain) * reliable, old_order),
    }


def comparisons(details):
    rows = []
    for (seed, scope), frame in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        block = frame.groupby([key, "method"]).score.mean().unstack()
        for name in TRIALS:
            for ref in ("title80_title_kernel20", "upper_tail_reference", "static_combination"):
                delta = block[name] - block[ref]
                rows.append({"seed": seed, "scope": scope, "method": name, "reference": ref,
                             "score": block[name].mean(), "delta": delta.mean(), "wins": int(delta.gt(0).sum()),
                             "pairs": len(delta), "win_fraction": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def choose_trial(pairs):
    qualified = []
    for name in TRIALS:
        section = pairs.loc[pairs.method.eq(name)]
        matched = section.loc[section.scope.eq("venue_matched")]
        ordinary = section.loc[section.scope.eq("unstratified")]
        folds = section.loc[section.scope.eq("strict_fold") & section.reference.eq("upper_tail_reference")]
        if (matched.delta.gt(0).all() and matched.win_fraction.ge(.50).all()
                and ordinary.delta.gt(0).all() and folds.wins.ge(3).all()):
            qualified.append(name)
    means = pairs.loc[pairs.scope.eq("venue_matched") & pairs.reference.eq("upper_tail_reference")]
    return max(qualified, key=means.groupby("method").delta.mean().get, default=None), qualified


def main():
    OUTPUT.mkdir(exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, title_oof, title_test = load_specter(train, test)
    raw_oof, raw_test = title_oof[:, 0], title_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    kernels_oof, kernels_test, reliable = paired_kernels(train, test, folds)
    if not all(np.isfinite(scores).all() for scores in (*kernels_oof.values(), *kernels_test.values())):
        raise ValueError("Missing kernel scores")
    verifier_oof, verifier_test, held = fit_verifier(train, test, folds, title_oof, title_test,
                                                    ordinal_oof, kernels_oof["title"], kernels_test["title"])
    oof = policies(raw_oof, ordinal_oof, verifier_oof[:, 1], kernels_oof, reliable[:len(train)])
    score_test = policies(raw_test, ordinal_test, verifier_test[:, 1],
                          {mode: scores.mean(axis=0) for mode, scores in kernels_test.items()}, reliable[len(train):])
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *signals) for name, signals in score_test.items()}
    require_reference_matches(priorities, ids)
    checked = [compare(train, test, oof, held, seed=seed) for seed in SEEDS]
    summary = pd.concat([r[0].assign(seed=seed) for r, seed in zip(checked, SEEDS)], ignore_index=True)
    details = pd.concat([r[1].assign(seed=seed) for r, seed in zip(checked, SEEDS)], ignore_index=True)
    pairs = comparisons(details)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pairs.to_csv(OUTPUT / "paired_comparisons.csv", index=False)
    details.to_csv(OUTPUT / "paired_halves.csv", index=False)
    pd.DataFrame({"id": ids, **priorities}).to_csv(OUTPUT / "test_policy_priorities.csv", index=False)
    target = (train.Label.to_numpy() - 1) / 4
    reliable_oof = reliable[:len(train)]
    comparison = [{"subgroup": name, "rows": int(mask.sum()), "method": method,
                   "mse": mean_squared_error(target[mask], score[mask, 0])}
                  for name, mask in (("reliable_abstract", reliable_oof), ("without_abstract", ~reliable_oof))
                  for method, score in kernels_oof.items()]
    score_error = pd.DataFrame(comparison)
    score_error.to_csv(OUTPUT / "mean_squared_error.csv", index=False)

    chosen, eligible = choose_trial(pairs)
    candidate = None
    if chosen and all(not np.array_equal(priorities[chosen], priorities[ref]) for ref in REFERENCES):
        candidate = ROOT / "submissions/candidates" / f"aligned_specter_{chosen}_top358_trial.csv"
        content = pd.DataFrame({"id": ids, "priority": priorities[chosen]})
        assert content.priority.gt(0).sum() == 358
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), content)
        else:
            content.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)

    decision = {
        "candidate": str(candidate) if candidate else None, "eligible": eligible,
        "reliable_train_abstracts": int(reliable_oof.sum()), "reliable_test_abstracts": int(reliable[len(train):].sum()),
        "test_swaps": {name: int(((priorities[name] > 0) & (priorities["upper_tail_reference"] == 0)).sum())
                       for name in TRIALS},
        "reference_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in REFERENCES.items()},
    }
    (OUTPUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(score_error.round(5).to_string(index=False))
    print(summary.loc[summary.method.isin([*TRIALS, "upper_tail_reference", "title80_title_kernel20",
                                           "title_kernel_only", "section_kernel_only"]),
                      ["seed", "scope", "method", "mean"]].round(5).to_string(index=False))
    print(pairs.loc[pairs.reference.eq("upper_tail_reference"),
                    ["seed", "scope", "method", "delta", "wins", "pairs"]].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
