"""Compare frozen SPECTER2 embeddings with its classification adapter active or disabled."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

from abstract_sections import fit_predict
from author_history import load_ordinal
from build_submission import TEST_CSV, TRAIN_CSV, kernel_for, load_specter, train_local_kernel
from ensemble_best_components import REFERENCES, require_reference_matches
from evaluate import ROOT
from shortlist_verifier import compare, fit_verifier, make_priority
from scripts.validate_submission import validate_submission
from src.data.data import load_input

BASE = "allenai/specter2_base"
BASE_REVISION = "3447645e1def9117997203454fa4495937bfbd83"
ADAPTER = "allenai/specter2_classification"
ADAPTER_REVISION = "d843816b414a856d9a5268d5865f188bb589e6e1"
SEEDS = (42, 137)
OUTPUT = Path(__file__).resolve().parent / "specter_adapter_ablation"
MODES = ("base", "classification_adapter")


def embed(papers):
    import torch
    import transformers.utils.import_utils as optional
    from huggingface_hub import hf_hub_download
    optional._torchvision_available = False
    optional._librosa_available = False
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    torch.set_num_threads(8)
    ids = papers.id.to_numpy(dtype=str)
    texts = papers.title.astype(str).tolist()
    signature = sha256(papers[["id", "title"]].to_csv(index=False).encode("utf-8")).hexdigest()
    cache = OUTPUT / f"specter_title_{BASE_REVISION[:10]}_{ADAPTER_REVISION[:10]}_{signature[:12]}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
            result = {name: data[name].astype(np.float64) for name in MODES}
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION, local_files_only=True)
        model = AutoAdapterModel.from_pretrained(BASE, revision=BASE_REVISION, local_files_only=True)
        directory = Path(hf_hub_download(ADAPTER, "adapter_config.json", revision=ADAPTER_REVISION,
                                         local_files_only=True)).parent
        adapter_name = model.load_adapter(str(directory), load_as="classification_ablation", set_active=False)
        model.to(device).eval()
        permutation = np.argsort([len(t) for t in texts], kind="stable")
        result = {}
        for mode, active in zip(MODES, (None, adapter_name)):
            model.set_active_adapters(active)
            chunks = []
            with torch.inference_mode():
                for step, start in enumerate(range(0, len(ids), 48), start=1):
                    order = permutation[start:start+48]
                    batch = tokenizer([texts[i] for i in order], padding=True, truncation=True,
                                      max_length=112, return_tensors="pt").to(device)
                    chunks.append(model(**batch).last_hidden_state[:, 0].float().cpu().numpy())
                    if step % 15 == 0 or start + 48 >= len(ids):
                        print(f"{mode} embedding {min(start+48, len(ids))}/{len(ids)} on {device}", flush=True)
            vectors = np.empty_like(np.concatenate(chunks))
            vectors[permutation] = np.concatenate(chunks)
            result[mode] = normalize(vectors).astype(np.float32)
        with cache.with_suffix(".part").open("wb") as out:
            np.savez_compressed(out, ids=ids, **result)
        cache.with_suffix(".part").replace(cache)
        result = {mode: values.astype(np.float64) for mode, values in result.items()}
    if not all(x.shape == (len(ids), 768) and np.isfinite(x).all() for x in result.values()):
        raise ValueError("Missing or nonfinite embeddings")
    if np.allclose(result["base"], result["classification_adapter"]):
        raise ValueError("Adapter was not active during embedding")
    return result


def fit_models(train, test, folds, embeddings, *, linear_probe=False):
    papers = pd.concat([train, test], ignore_index=True)
    test_rows = np.arange(len(train), len(papers))
    doi = train.doi.str.strip().str.casefold().str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    oof = {name: np.full((len(train), 2), np.nan) for name in MODES}
    test_predictions = {name: [] for name in MODES}
    venues = .5 * pd.get_dummies(papers.venue, dtype=float).to_numpy()
    year = .25 * np.nan_to_num((papers.year.to_numpy(dtype=float) - 2021) / 5)
    designs = {name: np.column_stack([8 * values, venues, year]) for name, values in embeddings.items()} if linear_probe else {}
    for fold in range(1, 6):
        held = np.flatnonzero(folds == fold)
        held_doi = set(doi.iloc[held]) - {""}
        fit = np.flatnonzero((folds != fold) & ~doi.isin(held_doi).to_numpy())
        query = np.r_[held, test_rows]
        labels = train.Label.iloc[fit].to_numpy(dtype=float)
        target = np.column_stack(((labels - 1) / 4, labels > 1))
        for name, features in embeddings.items():
            if linear_probe:
                x = designs[name]
                gain = Ridge(alpha=12.).fit(x[fit], target[:, 0])
                worth = LogisticRegression(C=.5, max_iter=1000).fit(x[fit], target[:, 1])
                scores = np.column_stack([gain.predict(x[query]), worth.predict_proba(x[query])[:, 1]])
            else:
                ktrain, kquery = kernel_for(train.iloc[fit], papers.iloc[query], features, fit, query)
                scores = fit_predict(ktrain, kquery, target)
            oof[name][held] = scores[:len(held)]
            test_predictions[name].append(scores[len(held):])
        print(f"Adapter comparison fold {fold}/5 fitted", flush=True)
    return oof, {name: np.mean(values, axis=0) for name, values in test_predictions.items()}


def policies(title, ordinal, upper, scores):
    rank = title + .2 * upper
    static = .8 * title + .2 * ordinal
    base, adapter = scores["base"][:, 0], scores["classification_adapter"][:, 0]
    return {
        "title_baseline": (title, title), "ordinal_reference": (static, static),
        "upper_tail_reference": (title, rank), "static_combination": (static, rank),
        "base_native": (base, base), "adapter_native": (adapter, adapter),
        "title80_base20": (.8 * title + .2 * base, rank),
        "title80_adapter20": (.8 * title + .2 * adapter, rank),
    }


def comparisons(details):
    rows = []
    for (seed, scope), block in details.groupby(["seed", "scope"], sort=False):
        key = "fold" if scope == "strict_fold" else "draw"
        mean = block.groupby([key, "method"]).score.mean().unstack()
        for ref in ("title80_base20", "upper_tail_reference", "static_combination"):
            delta = mean.title80_adapter20 - mean[ref]
            rows.append({"seed": seed, "scope": scope, "reference": ref, "delta": delta.mean(),
                         "wins": int(delta.gt(0).sum()), "pairs": len(delta), "win_fraction": delta.gt(0).mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-probe", action="store_true")
    args = parser.parse_args()
    output = OUTPUT / "linear_probe" if args.linear_probe else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    folds, specter_oof, specter_test = load_specter(train, test)
    raw_oof, raw_test = specter_oof[:, 0], specter_test.mean(axis=0)[:, 0]
    ordinal_oof, ordinal_test = load_ordinal(train, test, folds, raw_oof, raw_test)
    embeddings = embed(pd.concat([train, test], ignore_index=True))
    oof, test_scores = fit_models(train, test, folds, embeddings, linear_probe=args.linear_probe)
    if not all(np.isfinite(x).all() for x in (*oof.values(), *test_scores.values())):
        raise ValueError("Incomplete base/adapter predictions")
    kernel, kernel_test = train_local_kernel(train, test, folds)
    verifier, verifier_test, held = fit_verifier(train, test, folds, specter_oof, specter_test, ordinal_oof,
                                                  kernel, kernel_test)
    raw_policies = policies(raw_oof, ordinal_oof, verifier[:, 1], oof)
    test_policies = policies(raw_test, ordinal_test, verifier_test[:, 1], test_scores)
    ids = test.id.to_numpy(dtype=str)
    priority = {name: make_priority(ids, *policy) for name, policy in test_policies.items()}
    require_reference_matches(priority, ids)
    evaluations = [compare(train, test, raw_policies, held, seed=seed) for seed in SEEDS]
    summary = pd.concat([r[0].assign(seed=seed) for r, seed in zip(evaluations, SEEDS)], ignore_index=True)
    details = pd.concat([r[1].assign(seed=seed) for r, seed in zip(evaluations, SEEDS)], ignore_index=True)
    paired = comparisons(details)
    summary.to_csv(output / "summary.csv", index=False)
    paired.to_csv(output / "paired_comparisons.csv", index=False)
    details.to_csv(output / "paired_halves.csv", index=False)
    pd.DataFrame({"id": ids, **priority}).to_csv(output / "test_policy_priorities.csv", index=False)
    venue_mask = train.venue.isin(test.venue.unique()).to_numpy()
    classes = train.Label.to_numpy()[venue_mask] > 1
    auc = {name: roc_auc_score(classes, scores[venue_mask, 1]) for name, scores in oof.items()}

    matched = paired.loc[paired.scope.eq("venue_matched")]
    ordinary = paired.loc[paired.scope.eq("unstratified")]
    strict = paired.loc[paired.scope.eq("strict_fold") & paired.reference.eq("upper_tail_reference")]
    supports_trial = (matched.delta.gt(0).all() and matched.win_fraction.ge(.50).all()
                      and ordinary.delta.gt(0).all() and strict.wins.ge(3).all())
    winner = priority["title80_adapter20"]
    baseline = priority["upper_tail_reference"]
    swaps = int(np.count_nonzero((winner > 0) & (baseline == 0)))
    candidate = None
    if supports_trial and swaps and all(not np.array_equal(winner, priority[ref]) for ref in REFERENCES):
        assert np.count_nonzero(winner) == 358
        suffix = "classification_adapter_linear20" if args.linear_probe else "classification_adapter20"
        candidate = ROOT / "submissions/candidates" / f"aligned_specter80_{suffix}_top358_trial.csv"
        proposal = pd.DataFrame({"id": ids, "priority": winner})
        if candidate.exists():
            pd.testing.assert_frame_equal(pd.read_csv(candidate, dtype={"id": str}), proposal)
        else:
            proposal.to_csv(candidate, index=False, mode="x")
        validate_submission(candidate, TEST_CSV)
    decision = {"candidate": str(candidate) if candidate else None, "adapter_revision": ADAPTER_REVISION,
                "head": "linear" if args.linear_probe else "kernel",
                "worthwhile_auc_oof_test_venues": auc, "test_swaps": swaps,
                "reference_sha256": sha256(REFERENCES["upper_tail_reference"].read_bytes()).hexdigest()}
    (output / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(summary.loc[summary.method.isin(["base_native", "adapter_native", "title80_base20",
                                           "title80_adapter20", "upper_tail_reference"]),
                      ["seed", "scope", "method", "mean"]].round(5).to_string(index=False))
    print(paired.loc[paired.reference.eq("upper_tail_reference")].round(5).to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
