"""Shared helpers for the Scientific Fusion Ridge branch.

Everything here is label-free data preparation (loading, abstracts, folds, DOI
normalisation) or metric-side utilities (priority construction, the paired
venue-matched evaluation protocol used throughout the team's README).
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data import load_input
from src.metrics import compute_competition_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_BUNDLE = PROJECT_ROOT / "results" / "experiments" / "aligned_specter_gpu_input.zip"
ABSTRACT_MEMBER = "project/data/abstract_matches.csv"
FOLDS_MEMBER = "project/references/bge_oof_folds.csv"
TOP_K = 358  # shortlist size used by every team candidate since Public 0.66859
N_TEST = 596


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_papers(
    train_path: Path = PROJECT_ROOT / "data" / "train.csv",
    test_path: Path = PROJECT_ROOT / "data" / "Test.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/test with the repo loader (which repairs malformed rows)."""
    train, _ = load_input(train_path, known_venues=set(), train_flag=True)
    known = set(train["venue"].dropna().astype(str).str.strip()) - {""}
    test, _ = load_input(test_path, known_venues=known, train_flag=False)
    for frame in (train, test):
        frame["id"] = frame["id"].astype(str)
        frame["venue"] = frame["venue"].astype(str).str.strip().str.lower()
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce").fillna(0).astype(int)
        for column in ("title", "authors", "doi"):
            frame[column] = frame[column].fillna("").astype(str).str.strip()
    train["Label"] = train["Label"].astype(int)
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Train and test IDs overlap.")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _read_bundle_member(bundle: Path, member: str) -> bytes:
    with zipfile.ZipFile(bundle) as archive:
        return archive.read(member)


def load_abstracts(
    ids: pd.Series,
    bundle: Path = INPUT_BUNDLE,
    min_chars: int = 100,
    min_similarity: float = 0.95,
) -> tuple[pd.Series, dict]:
    """Return abstracts aligned to ``ids`` ('' when not verified) and an audit dict."""
    raw = _read_bundle_member(bundle, ABSTRACT_MEMBER)
    matches = pd.read_csv(io.BytesIO(raw), dtype={"id": str}, keep_default_na=False)
    text = matches["abstract"].astype(str).str.strip()
    similarity = pd.to_numeric(matches["title_similarity"], errors="coerce").fillna(0.0)
    eligible = (
        matches["status"].astype(str).str.casefold().eq("matched")
        & text.str.len().ge(min_chars)
        & similarity.ge(min_similarity)
    )
    mapping = dict(zip(matches.loc[eligible, "id"], text.loc[eligible]))
    aligned = ids.astype(str).map(mapping).fillna("")
    audit = {
        "abstract_sha256": sha256_bytes(raw),
        "min_chars": min_chars,
        "min_title_similarity": min_similarity,
        "eligible_total": int(eligible.sum()),
        "eligible_in_ids": int(aligned.ne("").sum()),
    }
    return aligned, audit


def load_reference_folds(train: pd.DataFrame, bundle: Path = INPUT_BUNDLE) -> tuple[np.ndarray, str]:
    """The team's 5 StratifiedGroupKFold folds (grouped by normalised title)."""
    raw = _read_bundle_member(bundle, FOLDS_MEMBER)
    reference = pd.read_csv(io.BytesIO(raw), dtype={"id": str})
    mapping = dict(zip(reference["id"], reference["fold"].astype(int)))
    folds = train["id"].map(mapping)
    if folds.isna().any() or len(mapping) != len(train):
        raise ValueError("Reference folds do not cover the training IDs exactly.")
    return folds.to_numpy(dtype=int), sha256_bytes(raw)


def normalize_doi(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .str.replace(r"^https?://(?:dx\.)?doi\.org/", "", regex=True)
    )


def doi_prefix(doi: pd.Series) -> pd.Series:
    return doi.str.extract(r"^(10\.\d+)/", expand=False).fillna("none")


def doi_volume(doi: pd.Series) -> pd.Series:
    """Proceedings-volume token: the DOI minus its trailing item number.

    10.1007/978-3-030-20528-7_9 -> 10.1007/978-3-030-20528-7
    10.1109/lics65433.2025.00044 -> 10.1109/lics65433.2025
    10.1145/3373718.3394787 -> 10.1145/3373718
    """
    valid = doi.str.match(r"^10\.\d+/")
    volume = doi.str.replace(r"[._/]\d+$", "", regex=True)
    return volume.where(valid & volume.ne(doi), "none")


def split_authors(value: str) -> list[str]:
    parts = [part.strip().casefold() for part in str(value).replace(";", ",").split(",")]
    return [" ".join(part.split()) for part in parts if part]


def venue_sample_weights(
    train_venue: pd.Series, test_venue: pd.Series, absent_weight: float
) -> np.ndarray:
    """Importance weights test_share / train_share; venues absent from test get ``absent_weight``."""
    train_share = train_venue.value_counts(normalize=True)
    test_share = test_venue.value_counts(normalize=True)
    ratio = (test_share / train_share).dropna()
    weights = train_venue.map(ratio).fillna(absent_weight).to_numpy(dtype=float)
    return weights / weights.mean()


def build_priority(select_score: np.ndarray, order_score: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    """Top-k by ``select_score`` (ties by id text), ordered inside by ``order_score``."""
    selected = np.lexsort((ids, -select_score))[:k]
    ordered = selected[np.lexsort((ids[selected], -order_score[selected]))]
    priority = np.zeros(len(ids), dtype=int)
    priority[ordered] = np.arange(k, 0, -1)
    return priority


def rank01(values: np.ndarray) -> np.ndarray:
    order = pd.Series(values).rank(method="average").to_numpy()
    return (order - 1) / max(len(values) - 1, 1)


def evaluate_methods(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: np.ndarray,
    methods: dict[str, tuple[np.ndarray, np.ndarray]],
    draws: int = 500,
    seed: int = 42,
    top_k: int = TOP_K,
) -> pd.DataFrame:
    """Same protocol as scripts/evaluate_hybrid_aux.py.

    For each draw: a 596-paper OOF cohort matching the test venue counts
    ("venue_matched") and a random cohort from test venues ("unstratified");
    select/order the full cohort, then score each random 298-paper half.
    Also scores every outer fold restricted to test venues.
    """
    y = train["Label"].to_numpy(dtype=int)
    ids = train["id"].to_numpy(dtype=str)
    venues = test["venue"].value_counts().sort_index()
    pools = {v: np.flatnonzero(train["venue"].eq(v).to_numpy()) for v in venues.index}
    eligible = np.flatnonzero(train["venue"].isin(venues.index).to_numpy())
    rng = np.random.default_rng(seed)
    k = round(top_k / N_TEST * len(test))
    records = []
    for draw in range(draws):
        matched = np.concatenate(
            [rng.choice(pools[v], size=int(c), replace=False) for v, c in venues.items()]
        )
        random_cohort = rng.choice(eligible, size=len(test), replace=False)
        for scope, cohort in (("venue_matched", matched), ("unstratified", random_cohort)):
            halves = np.array_split(rng.permutation(len(cohort)), 2)
            for name, (sel, order) in methods.items():
                priority = build_priority(sel[cohort], order[cohort], ids[cohort], k)
                for half in halves:
                    metric = compute_competition_score(y[cohort][half], priority[half], ids[cohort][half])
                    records.append({"scope": scope, "draw": draw, "method": name, **metric})
    for fold in np.unique(folds):
        cohort = np.flatnonzero((folds == fold) & train["venue"].isin(venues.index).to_numpy())
        k_fold = round(top_k / N_TEST * len(cohort))
        for name, (sel, order) in methods.items():
            priority = build_priority(sel[cohort], order[cohort], ids[cohort], k_fold)
            metric = compute_competition_score(y[cohort], priority, ids[cohort])
            records.append({"scope": "outer_fold_test_venues", "draw": int(fold), "method": name, **metric})
    return pd.DataFrame(records)


def summarize(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    rows = []
    for scope, part in table.groupby("scope", sort=False):
        per_unit = part.groupby(["draw", "method"])["score"].mean().unstack("method")
        extra = part.groupby("method")[["relevance", "coverage"]].mean()
        for name in per_unit:
            delta = per_unit[name] - per_unit[reference]
            rows.append({
                "scope": scope,
                "method": name,
                "score": per_unit[name].mean(),
                "delta_vs_ref": delta.mean(),
                "wins": int(delta.gt(0).sum()),
                "units": len(delta),
                "q05_delta": float(delta.quantile(0.05)),
                "q95_delta": float(delta.quantile(0.95)),
                **extra.loc[name].to_dict(),
            })
    return pd.DataFrame(rows)
