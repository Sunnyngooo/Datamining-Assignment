"""Evaluate rank-blends of aligned OOF sources on the same paired cohorts as
`evaluate_adaptive_cutoff.py` (venue-matched / unstratified, top-358 cut, two random halves).

No model is trained and no weight is tuned: the blend grid is small and fixed in advance.
Single sources are scored with their raw gain (exactly like evaluate_adaptive_cutoff), so the
reference row reproduces the published `fixed_358` number as a sanity check.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.data import load_input
from src.metrics import compute_competition_score

SAMPLE_SEED = 42
TOP_K = 358
DEFAULT_SOURCES = [
    "specter_title=aligned_specter_hybrid_oof_results.zip:title_multiseed",
    "specter_abs=aligned_specter_hybrid_oof_results.zip:abstract_multiseed",
    "scincl_title=aligned_scincl_hybrid_oof_results.zip:title_multiseed",
    "scincl_abs=aligned_scincl_hybrid_oof_results.zip:abstract_multiseed",
]


def read_source(spec: str, train: pd.DataFrame):
    name, rest = spec.split("=", 1)
    zip_path, view = rest.rsplit(":", 1)
    with ZipFile(zip_path) as archive:
        frame = pd.read_csv(BytesIO(archive.read(f"oof_{view}.csv")), dtype={"id": str})
    if frame.id.duplicated().any() or set(frame.id) != set(train.id):
        raise ValueError(f"{spec}: OOF ids differ from train ids")
    frame = frame.set_index("id").loc[train.id].reset_index()
    np.testing.assert_array_equal(frame.Label.to_numpy(), train.Label.to_numpy())
    values = frame.raw_gain.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{spec}: non-finite raw_gain")
    return name, frame.fold.to_numpy(dtype=int), values


def fold_rank(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    ranked = np.empty_like(values)
    for fold in np.unique(folds):
        mask = folds == fold
        ranked[mask] = pd.Series(values[mask]).rank(pct=True, method="average").to_numpy()
    return ranked


def build_methods(sources: dict[str, np.ndarray], ranks: dict[str, np.ndarray]):
    methods: dict[str, np.ndarray] = {f"{n}_raw": v for n, v in sources.items()}
    for name, rank in ranks.items():
        methods[f"{name}_rank"] = rank
    names = list(ranks)
    for a, b in itertools.combinations(names, 2):
        methods[f"blend_{a}+{b}_50_50"] = (ranks[a] + ranks[b]) / 2
    if len(names) > 2:
        methods["blend_all_equal"] = np.mean([ranks[n] for n in names], axis=0)
    spec = [n for n in names if n.startswith("specter")]
    sci = [n for n in names if n.startswith("scincl")]
    if spec and sci:
        spec_mean = np.mean([ranks[n] for n in spec], axis=0)
        sci_mean = np.mean([ranks[n] for n in sci], axis=0)
        for w in (0.5, 0.7):
            methods[f"model_blend_specter{int(w*100)}_scincl{100-int(w*100)}"] = (
                w * spec_mean + (1 - w) * sci_mean
            )
    return methods


def top_priority(score: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    order = np.lexsort((ids, -score))
    priority = np.zeros(len(score), dtype=int)
    priority[order[:k]] = np.arange(k, 0, -1)
    return priority


def evaluate(train, test, methods, draws):
    y = train.Label.to_numpy()
    ids = train.id.to_numpy(dtype=str)
    venues = test.venue.value_counts().sort_index()
    pools = {v: np.flatnonzero(train.venue.eq(v).to_numpy()) for v in venues.index}
    eligible = np.flatnonzero(train.venue.isin(venues.index).to_numpy())
    rng = np.random.default_rng(SAMPLE_SEED)  # same draw order as evaluate_adaptive_cutoff
    k = round(TOP_K / 596 * len(test))
    records = []
    for draw in range(draws):
        matched = np.concatenate(
            [rng.choice(pools[v], size=int(c), replace=False) for v, c in venues.items()]
        )
        random = rng.choice(eligible, size=len(test), replace=False)
        for scope, cohort in (("venue_matched", matched), ("unstratified", random)):
            halves = np.array_split(rng.permutation(len(cohort)), 2)
            for name, score in methods.items():
                priority = top_priority(score[cohort], ids[cohort], k)
                for half in halves:
                    m = compute_competition_score(y[cohort][half], priority[half], ids[cohort][half])
                    records.append({"scope": scope, "draw": draw, "method": name, **m})
    return pd.DataFrame(records)


def summarize(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    rows = []
    for scope, part in table.groupby("scope", sort=False):
        per_draw = part.groupby(["draw", "method"]).score.mean().unstack("method")
        extra = part.groupby("method")[["relevance", "coverage"]].mean()
        for name in per_draw:
            delta = per_draw[name] - per_draw[reference]
            rows.append({
                "scope": scope, "method": name, "score": per_draw[name].mean(),
                f"delta_vs_{reference}": delta.mean(), "win_fraction": delta.gt(0).mean(),
                "q05_delta": delta.quantile(.05), "q95_delta": delta.quantile(.95),
                **extra.loc[name].to_dict(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", help="name=zip_path:view (repeatable)")
    parser.add_argument("--reference", default="specter_title_raw")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/lexical_and_stacking/results/blend_eval")
    args = parser.parse_args()

    train, _ = load_input(ROOT / "data/train.csv")
    test, _ = load_input(ROOT / "data/Test.csv", known_venues=set(train.venue), train_flag=False)
    train["id"] = train.id.astype(str)

    raw, ranks, reference_folds = {}, {}, None
    for spec in args.source or DEFAULT_SOURCES:
        name, folds, values = read_source(spec, train)
        if reference_folds is None:
            reference_folds = folds
        np.testing.assert_array_equal(folds, reference_folds)
        raw[name] = values
        ranks[name] = fold_rank(values, folds)

    methods = build_methods(raw, ranks)
    if args.reference not in methods:
        raise SystemExit(f"Unknown reference {args.reference}; choose from {sorted(methods)}")
    table = evaluate(train, test, methods, args.draws)
    summary = summarize(table, args.reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    for scope, part in summary.groupby("scope", sort=False):
        print(f"\n== {scope} (top {round(TOP_K / 596 * len(test))}, {args.draws} paired cohorts) ==")
        print(part.drop(columns="scope").sort_values("score", ascending=False)
              .round(5).to_string(index=False))
    print(f"\nSaved {args.output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
