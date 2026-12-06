"""Create a rank-averaged submission from existing model prediction CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validate_submission import validate_submission


DEFAULT_INPUTS = [
    ROOT / "submissions" / "submitted" / "specter2_priority.csv",
    ROOT / "submissions" / "submitted" / "bge_lexical_nested_v2.csv",
    ROOT / "submissions" / "submitted" / "stacked_ridge_alpha5_threshold025.csv",
]
DEFAULT_WEIGHTS = (0.75, 0.20, 0.05)
DEFAULT_TOP_K = 333


def _read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": "string"})
    if frame.columns.tolist() != ["id", "priority"]:
        raise ValueError(f"{path} must have exactly the columns id,priority.")
    if frame["id"].isna().any() or frame["id"].str.strip().eq("").any():
        raise ValueError(f"{path} contains an empty paper ID.")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate paper IDs.")

    frame["priority"] = pd.to_numeric(frame["priority"], errors="coerce")
    values = frame["priority"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path} priorities must be finite and nonnegative.")
    return frame


def create_rank_blend(
    prediction_paths: list[Path],
    weights: tuple[float, ...],
    top_k: int,
) -> pd.DataFrame:
    if len(prediction_paths) < 2 or len(weights) != len(prediction_paths):
        raise ValueError("Provide at least two prediction files and one weight per file.")
    if any(not np.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Weights must be finite and nonnegative.")
    if not np.isclose(sum(weights), 1.0):
        raise ValueError("Weights must sum to 1.")

    frames = [_read_predictions(path).set_index("id") for path in prediction_paths]
    reference_ids = frames[0].index
    for path, frame in zip(prediction_paths[1:], frames[1:]):
        if len(frame) != len(frames[0]) or set(frame.index) != set(reference_ids):
            raise ValueError(f"{path} does not contain the same IDs as the first file.")
    if not 1 <= top_k <= len(reference_ids):
        raise ValueError(f"top-k must be between 1 and {len(reference_ids)}.")

    rank_scores = []
    for frame in frames:
        priorities = frame.loc[reference_ids, "priority"]
        rank_scores.append(priorities.rank(method="average", pct=True))

    blended = sum(weight * score for weight, score in zip(weights, rank_scores))
    result = pd.DataFrame({"id": reference_ids, "blend_score": blended.to_numpy()})
    result = result.sort_values(
        ["blend_score", "id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    result["priority"] = 0.0
    result.loc[: top_k - 1, "priority"] = (
        np.arange(top_k, 0, -1, dtype=float) / top_k
    )
    return result[["id", "priority"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=DEFAULT_INPUTS,
        metavar="CSV",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=DEFAULT_WEIGHTS,
        metavar="WEIGHT",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "submissions"
        / "candidates"
        / "rank_blend_specter2_75_bge20_stack5_top333.csv",
    )
    args = parser.parse_args()

    submission = create_rank_blend(args.inputs, tuple(args.weights), args.top_k)
    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, float_format="%.12g")
    row_count = validate_submission(output_path, ROOT / "data" / "Test.csv")
    print(
        f"VALID: {row_count} IDs; selected {int((submission.priority > 0).sum())}; "
        f"weights={tuple(args.weights)}; output={output_path}"
    )


if __name__ == "__main__":
    main()
