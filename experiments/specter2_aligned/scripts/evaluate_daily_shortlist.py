"""Compare a fixed set of candidates using labeled train rows only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import abstract_distillation as distill
from calibrate_grade_priors import prepare_grade_prior_policies
from ensemble_best_components import require_reference_matches
from evaluate import ROOT
from evaluate_consensus_and_authors import ABSTRACT, HERE, PRIOR, SAVED_REFERENCES, UPPER, author_policies, priority_order
from evaluate_grade_distribution import GAIN, read_distributions
from shortlist_verifier import TEST_CSV, make_priority, validate_submission
from src.metrics import compute_competition_score


OUTPUT = HERE.parent / "results" / "shortlist_20261207"
CANDIDATES = ROOT / "submissions/history"
AUTHOR = "author_delta20_abstract"
TEACHERS = "with_abstract_and_topic_teachers_abstract"
ORDINAL = "ordinal_reference"
OBJECTIVES = ("control", "ranked_probability", "coverage_hurdle")
FAMILIES = {
    AUTHOR: "author_masking",
    TEACHERS: "distillation",
    "with_abstract_teacher_abstract": "distillation",
    "author_teacher_agreement": "distillation_and_author",
    ORDINAL: "ordinal",
    "ranked_probability_upper": "ranked_probability",
    "ranked_probability_abstract": "ranked_probability",
    "coverage_hurdle_upper": "coverage_hurdle",
    "coverage_hurdle_abstract": "coverage_hurdle",
    "objective_agreement_abstract": "objective_ensemble",
}
EXISTING_FILES = {
    AUTHOR: "aligned_specter_author_delta20_abstract_top358_trial.csv",
    TEACHERS: "aligned_specter_with_abstract_and_topic_teachers_abstract_top358_trial.csv",
    ORDINAL: "aligned_specter80_ordinal20_top358_trial.csv",
}
SCOPES = ("all_train", "balanced_train_venues", "grouped_folds")
YEAR_BLOCKS = ((2016, 2017), (2018, 2019), (2020, 2021), (2022, 2023), (2024, 2026))
SEEDS = (8933, 23549)


def signed_agreement(left, right):
    return np.where(left * right > 0, (left + right) / 2, 0.0)


def probability_policies(existing, grades):
    result, deltas = {}, {}
    for mode in OBJECTIVES:
        probability = grades[mode]
        gain = probability @ GAIN
        result[f"{mode}_standalone"] = (gain, gain)
        if mode == "control":
            continue
        change = probability - grades["control"]
        delta_gain = change @ GAIN
        delta_gate = .35 * np.clip(delta_gain - .35 * change[:, 0], -.12, .12)
        delta_rank = .35 * np.clip(delta_gain, -.12, .12)
        deltas[mode] = (delta_gate, delta_rank)
        for ref, suffix in ((UPPER, "upper"), (ABSTRACT, "abstract")):
            gate, order = existing[ref]
            result[f"{mode}_{suffix}"] = (gate + delta_gate, order if mode == "coverage_hurdle" else order + delta_rank)
    ranked, hurdle = deltas["ranked_probability"], deltas["coverage_hurdle"]
    gate, order = existing[ABSTRACT]
    result["objective_agreement_abstract"] = (gate + signed_agreement(ranked[0], hurdle[0]),
                                              order + signed_agreement(ranked[1], hurdle[1]))
    return result


def load_distillation(train, test, folds, cache):
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["train_ids"], train.id)
            np.testing.assert_array_equal(archive["test_ids"], test.id)
            np.testing.assert_array_equal(archive["folds"], folds)
            return tuple({mode: archive[f"{split}_{mode}"] for mode in distill.MODES} for split in ("oof", "test"))
    distill.torch.set_num_threads(4)
    device = distill.torch.device("cuda" if distill.torch.cuda.is_available() else "cpu")
    papers = pd.concat((train, test), ignore_index=True)
    supported, starts, ends = distill.load_sections(papers)
    abstract = distill.embed_sections(papers, supported, starts, ends)
    graph, _, _, _ = distill.read_graph(papers)
    print(f"Reproducing distillation on {device}", flush=True)
    oof, deployed = distill.train_all(train, test, folds, abstract, supported, graph, device)
    fields = {f"{split}_{key}": array for split, data in (("oof", oof), ("test", deployed)) for key, array in data.items()}
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, train_ids=train.id.to_numpy(dtype=str), test_ids=test.id.to_numpy(dtype=str), folds=folds, **fields)
    temporary.replace(cache)
    return oof, deployed


def load_policies(train, test, folds, oof, deployed, output, *, probability_available):
    full, full_test, signature = read_distributions(HERE / "author_dropout/graded_results", train, test, folds, [42])
    masked, masked_test, other = read_distributions(HERE / "author_dropout/graded_results", train, test, folds, [42], "authorless")
    if signature != other or signature.get("author_dropout") != .5:
        raise ValueError("Author views must use the same author-masked fit")
    teacher_oof, teacher_test = load_distillation(train, test, folds, output / "distillation_grades.npz")
    for policies, normal, authorless, grades in ((oof, full, masked, teacher_oof),
                                                 (deployed, full_test.mean(0), masked_test.mean(0), teacher_test)):
        policies.update(author_policies(policies, normal, authorless))
        policies.update(distill.policies(policies, grades))
        policies["author_teacher_agreement"] = tuple(
            base + signed_agreement(author - base, teacher - base)
            for base, author, teacher in zip(policies[ABSTRACT], policies[AUTHOR], policies[TEACHERS])
        )
    configs = {}
    if probability_available:
        out, test_out = {}, {}
        for mode in OBJECTIVES:
            out[mode], test_grades, config = read_distributions(HERE / "probability_objectives" / mode,
                                                               train, test, folds, [42])
            test_out[mode] = test_grades.mean(0)
            if config.pop("probability_objective") != mode or (configs and config != configs["control"]):
                raise ValueError("Probability objectives must share the same training setup")
            configs[mode] = config
        oof.update(probability_policies(oof, out))
        deployed.update(probability_policies(deployed, test_out))
        labels = train.Label.to_numpy()
        near_boundary = labels > 1
        diagnostics = []
        for mode, probability in out.items():
            worthwhile = 1 - probability[:, 0]
            cumulative = probability.cumsum(axis=1)[:, :4]
            observed = labels[:, None] <= np.arange(1, 5)[None, :]
            diagnostics.append(dict(method=mode, worthwhile_auc=roc_auc_score(near_boundary, worthwhile),
                                    worthwhile_brier=np.mean((near_boundary - worthwhile) ** 2),
                                    ranked_probability_score=np.mean((cumulative - observed) ** 2),
                                    gain_rmse=np.mean(((labels - 1) / 4 - probability @ GAIN) ** 2) ** .5))
        pd.DataFrame(diagnostics).to_csv(output / "probability_diagnostics.csv", index=False)
    return configs


def train_samples(train, held, seed):
    rng = np.random.default_rng(seed)
    by_venue = list(train.groupby("venue", sort=True).indices.values())
    rows_per_venue = min(100, min(map(len, by_venue)))
    for size in (596, 400):
        for draw in range(250):
            yield "all_train", size, draw, rng.choice(len(train), size=size, replace=False)
    for draw in range(500):
        yield "balanced_train_venues", rows_per_venue * len(by_venue), draw, np.concatenate([
            rng.choice(rows, size=rows_per_venue, replace=False) for rows in by_venue
        ])
    for block, (fold, rows) in enumerate(held):
        yield "grouped_folds", block, fold, rows
    for start, end in YEAR_BLOCKS:
        yield "year_segments_oof", 0, start, np.flatnonzero(train.year.between(start, end).to_numpy())


def evaluate_train(train, held, oof, *, seeds=SEEDS, reference=UPPER):
    ids, labels = train.id.to_numpy(dtype=str), train.Label.to_numpy()
    rows_out = []
    for seed in seeds:
        halves_rng = np.random.default_rng(seed + 1)
        for scope, size, draw, rows in train_samples(train, held, seed):
            paper_ids, truth = ids[rows], labels[rows]
            halves = np.array_split(halves_rng.permutation(len(rows)), 2)
            for name, (selection, order) in oof.items():
                priority = make_priority(paper_ids, selection[rows], order[rows])
                scores = [compute_competition_score(truth[half], priority[half], paper_ids[half])["score"]
                          for half in halves]
                rows_out.append((seed, scope, size, draw, name, np.mean(scores)))
    details = pd.DataFrame(rows_out, columns=["seed", "scope", "size", "draw", "method", "score"])
    joined = details.pivot(index=["seed", "scope", "size", "draw"], columns="method", values="score")
    summary = []
    for scope, block in joined.groupby(level="scope", sort=False):
        if scope == "grouped_folds":
            block = block.groupby(level=["seed", "draw"]).mean()
        for method in joined.columns:
            delta = block[method] - block[reference]
            summary.append((method, scope, block[method].mean(), delta.mean(), (delta > 0).mean(), delta.quantile(.05),
                            delta.quantile(.95), len(delta)))
    return details, pd.DataFrame(summary, columns=["method", "scope", "score", "delta", "win_fraction", "p05_delta", "p95_delta", "pairs"])


def export_candidates(deployed, test, summary, audit):
    ids = test.id.to_numpy(dtype=str)
    priorities = {name: make_priority(ids, *policy) for name, policy in deployed.items()}
    require_reference_matches(priorities, ids)
    for name, filename in SAVED_REFERENCES.items():
        previous = pd.read_csv(CANDIDATES / filename, dtype={"id": str})
        np.testing.assert_array_equal(previous.id, ids)
        np.testing.assert_array_equal(previous.priority, priorities[name])
    baseline = priority_order(priorities[UPPER], ids)
    if not audit or any(not entry.get("ranking_sha256") for entry in audit):
        raise ValueError("One or more submitted rankings are missing from the duplicate audit")
    submitted = {entry["ranking_sha256"] for entry in audit}
    scoped = summary.pivot(index="method", columns="scope", values="delta")
    rows = []
    for method, family in FAMILIES.items():
        if method not in deployed:
            continue
        order = priority_order(priorities[method], ids)
        signature = sha256("\n".join(order).encode()).hexdigest()
        evidence = scoped.loc[method, list(SCOPES)]
        rows.append(dict(method=method, family=family, ranking_sha256=signature, submitted_duplicate=signature in submitted,
                         replaced=len(set(baseline) - set(order)), positions_changed=sum(a != b for a, b in zip(baseline, order)),
                         positive_scopes=int(evidence.gt(0).sum()), worst_delta=evidence.min(), median_delta=evidence.median(),
                         mean_delta=evidence.mean(), year_delta=scoped.loc[method, "year_segments_oof"]))
    ranked = pd.DataFrame(rows).sort_values(["positive_scopes", "median_delta", "worst_delta", "mean_delta"], ascending=False)
    diverse = ranked.loc[~ranked.submitted_duplicate].drop_duplicates("ranking_sha256").drop_duplicates("family")
    decision = []
    for row in diverse.head(3).to_dict("records"):
        method = row["method"]
        filename = EXISTING_FILES.get(method, f"aligned_specter_{method}_top358_trial.csv")
        path = CANDIDATES / filename
        frame = pd.DataFrame({"id": ids, "priority": priorities[method]})
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path, dtype={"id": str}), frame)
        else:
            if method in EXISTING_FILES:
                raise FileNotFoundError(path)
            frame.to_csv(path, index=False, mode="x")
        if sorted(frame.priority[frame.priority > 0]) != list(range(1, 359)):
            raise ValueError(f"Wrong shortlist size or a tie in {path}")
        validate_submission(path, TEST_CSV)
        decision.append(dict(**row, file=path.relative_to(ROOT).as_posix(), sha256=sha256(path.read_bytes()).hexdigest()))
    if len(decision) != 3:
        raise ValueError("Fewer than three distinct candidate families")
    return ranked, decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-teachers", action="store_true", help="Cache the reproduced teacher predictions and exit")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    train, test, folds, oof, deployed, held = prepare_grade_prior_policies()
    configs = load_policies(train, test, folds, oof, deployed, OUTPUT, probability_available=not args.prepare_teachers)
    if args.prepare_teachers:
        return
    keep = {UPPER, ABSTRACT, PRIOR, *FAMILIES, *(f"{mode}_standalone" for mode in OBJECTIVES)}
    details, results = evaluate_train(train, held, {name: oof[name] for name in sorted(keep)})
    details.to_csv(OUTPUT / "paired_train_scores.csv", index=False)
    results.to_csv(OUTPUT / "summary.csv", index=False)
    audit = json.loads((OUTPUT / "kaggle_submission_audit.json").read_text(encoding="utf-8"))
    ranking, selected = export_candidates(deployed, test, results, audit)
    ranking.to_csv(OUTPUT / "candidate_ranking.csv", index=False)
    (OUTPUT / "decision.json").write_text(json.dumps(dict(selected=selected, train_rows=len(train),
        submissions_checked=len(audit), selection_scopes=SCOPES, resample_seeds=SEEDS, training=configs,
        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest()), indent=2) + "\n", encoding="utf-8")
    print(ranking.round(5).to_string(index=False))
    for candidate in selected:
        print(candidate["file"])


if __name__ == "__main__":
    main()
