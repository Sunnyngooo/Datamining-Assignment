"""Step 5: blend the Scientific Fusion Ridge OOF with the aligned SPECTER2 multi-seed OOF.

Inputs (no retraining):
  * --specter-dir: unpacked aligned_specter_oof_results.zip (oof_*_multiseed.csv,
    test_raw_*_multiseed.csv, folds.csv);
  * --fusion-dir: a train_fusion_ridge.py run (oof.csv, test.csv).

All scores are turned into ranks inside each outer fold (OOF) or over the 596
test papers (test), so the two models are on the same scale.

Pre-registered grid (KE_HOACH_METHOD_TIEN.md, step 5):
  w      in {0.2, 0.3, 0.45}  weight of Fusion in the rank blend
  lambda in {0, 0.25, 0.5}    selection penalty on |rank_title - rank_fusion|
  k      in {328, 343, 358}   shortlist size on test (fractions of 596 on OOF)
Two orderings inside the shortlist: by the blend itself ("blend") or by SPECTER2
title raw_gain ("titleord", i.e. Fusion only changes which papers are selected).

Keep rule (step 6): delta >= +0.002 vs SPECTER2 title top 358 on venue-matched
OOF at both eval seeds AND wins >= 3/5 outer folds.

Example:
  python scripts/blend_fusion_specter.py --specter-dir ../aligned_specter_oof_results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import (  # noqa: E402
    N_TEST,
    build_priority,
    evaluate_methods,
    load_papers,
    load_reference_folds,
    rank01,
    sha256_file,
)

DEFAULT_FUSION = PROJECT_ROOT / "results" / "experiments" / "fusion_ridge" / "fusion_v1_tuned"
DEFAULT_OUT = PROJECT_ROOT / "results" / "experiments" / "fusion_ridge" / "blend_specter"
BASELINE = "title_k358"


def fold_rank(values: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty(len(values))
    for f in np.unique(folds):
        idx = folds == f
        out[idx] = rank01(values[idx])
    return out


def aligned(path: Path, ids: pd.Series, column: str) -> np.ndarray:
    frame = pd.read_csv(path, dtype={"id": str}).set_index("id")
    if frame.index.duplicated().any() or set(ids) - set(frame.index):
        raise ValueError(f"{path}: ids do not match exactly")
    return frame.loc[ids, column].to_numpy(dtype=float)


def build_methods(title, abstract, fusion, ws, lams):
    """Return {name: (select, order)} given rank-scaled component scores."""
    methods = {"title": (title, title), "fusion": (fusion, fusion),
               "title80_abs20": (0.8 * title + 0.2 * abstract,) * 2}
    for w in ws:
        mean = (1 - w) * title + w * fusion
        for lam in lams:
            sel = mean - lam * np.abs(title - fusion)
            tag = f"w{w:g}_l{lam:g}"
            methods[f"blend_{tag}"] = (sel, mean)
            methods[f"titleord_{tag}"] = (sel, title)
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--specter-dir", type=Path, required=True)
    parser.add_argument("--fusion-dir", type=Path, default=DEFAULT_FUSION)
    parser.add_argument("--weights", nargs="+", type=float, default=[0.2, 0.3, 0.45])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    parser.add_argument("--ks", nargs="+", type=int, default=[328, 343, 358])
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[42, 137])
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--min-fold-wins", type=int, default=3)
    parser.add_argument("--write-candidate", action="store_true",
                        help="export the best method that passes the keep rule (or --force-method)")
    parser.add_argument("--force-method", default=None, help="export this method/k even if it fails the rule")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    started = time.time()

    train, test = load_papers()
    folds, folds_sha = load_reference_folds(train)
    zip_folds = pd.read_csv(args.specter_dir / "folds.csv", dtype={"id": str}).set_index("id")
    if not (zip_folds.loc[train["id"], "fold"].to_numpy() == folds).all():
        raise ValueError("SPECTER2 folds differ from the team's reference folds")

    oof_title = aligned(args.specter_dir / "oof_title_multiseed.csv", train["id"], "raw_gain")
    oof_abs = aligned(args.specter_dir / "oof_abstract_multiseed.csv", train["id"], "raw_gain")
    oof_fus = aligned(args.fusion_dir / "oof.csv", train["id"], "gain_pred")
    te_title = aligned(args.specter_dir / "test_raw_title_multiseed.csv", test["id"], "raw_gain")
    te_abs = aligned(args.specter_dir / "test_raw_abstract_multiseed.csv", test["id"], "raw_gain")
    te_fus = aligned(args.fusion_dir / "test.csv", test["id"], "gain_pred")

    oof_methods = build_methods(fold_rank(oof_title, folds), fold_rank(oof_abs, folds),
                                fold_rank(oof_fus, folds), args.weights, args.lambdas)
    test_methods = build_methods(rank01(te_title), rank01(te_abs), rank01(te_fus), args.weights, args.lambdas)

    # Same seed -> same cohorts for every k (the rng draws do not depend on k), so scores are paired.
    records = []
    for seed in args.eval_seeds:
        for k in args.ks:
            table = evaluate_methods(train, test, folds, oof_methods, draws=args.draws, seed=seed, top_k=k)
            table["method"] = table["method"] + f"_k{k}"
            table["eval_seed"] = seed
            records.append(table)
            print(f"seed {seed} k {k} done ({time.time() - started:.0f}s)")
    table = pd.concat(records, ignore_index=True)

    rows = []
    for (seed, scope), part in table.groupby(["eval_seed", "scope"], sort=False):
        per_unit = part.groupby(["draw", "method"])["score"].mean().unstack("method")
        extra = part.groupby("method")[["relevance", "coverage"]].mean()
        for name in per_unit:
            delta = per_unit[name] - per_unit[BASELINE]
            rows.append({"eval_seed": seed, "scope": scope, "method": name, "score": per_unit[name].mean(),
                         "delta_vs_title358": delta.mean(), "wins": int(delta.gt(0).sum()),
                         "units": len(delta), **extra.loc[name].to_dict()})
    summary = pd.DataFrame(rows)

    vm = summary[summary.scope == "venue_matched"].pivot(index="method", columns="eval_seed",
                                                         values="delta_vs_title358")
    vm.columns = [f"delta_vm_s{c}" for c in vm.columns]
    score_vm = summary[summary.scope == "venue_matched"].groupby("method")["score"].mean().rename("score_vm")
    score_un = summary[summary.scope == "unstratified"].groupby("method")["score"].mean().rename("score_unstrat")
    fold_part = summary[(summary.scope == "outer_fold_test_venues") & (summary.eval_seed == args.eval_seeds[0])]
    fold_part = fold_part.set_index("method")[["score", "wins"]].rename(
        columns={"score": "score_folds", "wins": "fold_wins"})
    decision = pd.concat([score_vm, vm, score_un, fold_part], axis=1)
    delta_cols = [c for c in decision if c.startswith("delta_vm_")]
    decision["passes"] = (decision[delta_cols] >= args.min_delta).all(axis=1) & (
        decision["fold_wins"] >= args.min_fold_wins)
    decision = decision.sort_values("score_vm", ascending=False)

    run_dir = args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(run_dir / "summary.csv", index=False)
    decision.to_csv(run_dir / "decision.csv")

    candidate = None
    if args.write_candidate:
        name = args.force_method
        if name is None:
            passing = decision[decision["passes"]]
            name = passing.index[0] if len(passing) else None
        if name is None:
            print("no method passes the keep rule; nothing exported")
        else:
            base, k = name.rsplit("_k", 1)
            sel, order = test_methods[base]
            ids = test["id"].to_numpy(dtype=str)
            priority = build_priority(sel, order, ids, int(k))
            path = PROJECT_ROOT / "submissions" / "candidates" / f"fusion_specter_{name}.csv"
            pd.DataFrame({"id": test["id"], "priority": priority}).to_csv(path, index=False, lineterminator="\n")
            ref = build_priority(test_methods["title"][0], test_methods["title"][0], ids, 358) > 0
            candidate = {"method": name, "path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path),
                         "overlap_with_title358": int(((priority > 0) & ref).sum()),
                         "forced": args.force_method is not None}
            print("wrote", candidate)

    manifest = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "folds_sha256": folds_sha,
        "inputs_sha256": {p.name: sha256_file(p) for p in [
            args.specter_dir / "oof_title_multiseed.csv", args.specter_dir / "oof_abstract_multiseed.csv",
            args.specter_dir / "test_raw_title_multiseed.csv", args.specter_dir / "test_raw_abstract_multiseed.csv",
            args.fusion_dir / "oof.csv", args.fusion_dir / "test.csv"]},
        "oof_spearman_title_fusion": float(pd.Series(oof_title).corr(pd.Series(oof_fus), method="spearman")),
        "test_spearman_title_fusion": float(pd.Series(te_title).corr(pd.Series(te_fus), method="spearman")),
        "n_test": N_TEST,
        "candidate": candidate,
        "seconds": round(time.time() - started, 1),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(decision.round(5).head(40))
    print(f"saved to {run_dir} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
