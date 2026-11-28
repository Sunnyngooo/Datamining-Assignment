"""Competition ranking metric and its components."""

from __future__ import annotations

import numpy as np


def compute_competition_score(
    labels: list[int] | np.ndarray,
    priorities: list[float] | np.ndarray,
    ids: list[str] | np.ndarray,
) -> dict[str, float]:
    """Compute relevance, coverage, and their harmonic mean for one split."""
    y = np.asarray(labels)
    priority = np.asarray(priorities, dtype=float)
    paper_ids = np.asarray(ids).astype(str)

    if y.ndim != 1 or priority.ndim != 1 or paper_ids.ndim != 1:
        raise ValueError("labels, priorities, and ids must be one-dimensional.")
    if not (len(y) == len(priority) == len(paper_ids)):
        raise ValueError("labels, priorities, and ids must have equal lengths.")
    if not np.isin(y, [1, 2, 3, 4, 5]).all():
        raise ValueError("labels must be integers from 1 to 5.")
    if not np.isfinite(priority).all() or (priority < 0).any():
        raise ValueError("priorities must be finite and nonnegative.")

    worthwhile_count = int((y > 1).sum())
    selected = np.flatnonzero(priority > 0)
    if len(selected) == 0:
        return {"relevance": 0.0, "coverage": 0.0, "score": 0.0}

    order = sorted(selected, key=lambda i: (-priority[i], paper_ids[i]))
    gains = (y[order].astype(float) - 1.0) / 4.0
    weights = 1.0 / np.log2(np.arange(2, len(order) + 2, dtype=float))
    relevance = float(np.dot(weights, gains) / weights.sum())
    coverage = (
        float((y[selected] > 1).sum() / worthwhile_count)
        if worthwhile_count
        else 0.0
    )
    score = (
        2.0 * relevance * coverage / (relevance + coverage)
        if relevance + coverage
        else 0.0
    )
    return {"relevance": relevance, "coverage": coverage, "score": score}
