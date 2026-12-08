"""Rebuild data/folds/bge_oof_folds.csv from data/train.csv, or verify the committed copy.

Folds: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), stratified by Label and
grouped by normalized title (a blank title forms its own group by ID), so duplicate titles never
fall on both sides of a split. Exact reproduction needs scikit-learn==1.6.1 (pinned in requirements.txt).

Usage:
    python scripts/make_folds.py            # verify the committed file
    python scripts/make_folds.py --write    # (re)write it
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.data import load_input  # noqa: E402
from src.data.text import normalize_title  # noqa: E402

REQUIRED_SKLEARN = "1.6.1"
N_SPLITS, SEED = 5, 42
FOLDS_PATH = PROJECT_ROOT / "data" / "folds" / "bge_oof_folds.csv"


def build_folds(train: pd.DataFrame) -> pd.DataFrame:
    groups = normalize_title(train["title"])
    blank = groups.eq("")
    groups.loc[blank] = train.loc[blank, "id"].astype(str)
    fold = np.zeros(len(train), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (_, valid) in enumerate(splitter.split(train, train["Label"].astype(int), groups=groups), start=1):
        fold[valid] = k
    return pd.DataFrame({"id": train["id"].astype(str), "fold": fold})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write the fold file instead of verifying it")
    args = ap.parse_args()
    if sklearn.__version__ != REQUIRED_SKLEARN:
        sys.exit(f"Need scikit-learn=={REQUIRED_SKLEARN} to reproduce the folds exactly (found {sklearn.__version__}).")

    train, _ = load_input(PROJECT_ROOT / "data" / "train.csv", train_flag=True)
    folds = build_folds(train)
    if args.write:
        FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        folds.to_csv(FOLDS_PATH, index=False, lineterminator="\n")
        print(f"Wrote {FOLDS_PATH} — papers per fold: {folds['fold'].value_counts().sort_index().tolist()}")
        return
    committed = pd.read_csv(FOLDS_PATH, dtype={"id": str}).set_index("id")["fold"]
    match = (folds.set_index("id")["fold"] == committed.reindex(folds["id"]).to_numpy()).mean()
    print(f"Match with {FOLDS_PATH.relative_to(PROJECT_ROOT)}: {match:.1%}")
    if match < 1:
        sys.exit(1)


if __name__ == "__main__":
    main()
