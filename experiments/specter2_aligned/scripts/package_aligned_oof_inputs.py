"""Package the minimal data and code needed by the aligned-OOF GPU notebook."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ABSTRACT_ARCHIVE = Path.home() / "Downloads" / "abstract_specter_v3_results.zip"
DEFAULT_BGE_ARCHIVE = Path.home() / "Downloads" / "priority_ensemble_results.zip"
ABSTRACT_MEMBER = "runs/abstract_specter_v3/abstract_matches.csv"
BGE_OOF_MEMBER = "results/experiments/bge_lexical_nested_v2/oof_predictions.csv"


def _find_member(archive: zipfile.ZipFile, expected: str) -> str:
    matches = [
        name for name in archive.namelist()
        if name == expected or name.endswith("/" + expected)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {expected!r} in {archive.filename}; found {matches}."
        )
    return matches[0]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_bge_folds(archive_path: Path) -> bytes:
    with zipfile.ZipFile(archive_path) as archive:
        member = _find_member(archive, BGE_OOF_MEMBER)
        oof = pd.read_csv(
            io.BytesIO(archive.read(member)),
            dtype={"id": str},
            usecols=["id", "fold"],
        )
    if oof["id"].duplicated().any() or oof["fold"].isna().any():
        raise ValueError("Archived BGE OOF folds contain duplicate IDs or missing folds.")
    folds = oof["fold"].astype(int)
    if set(folds.unique()) != {1, 2, 3, 4, 5}:
        raise ValueError(f"Expected BGE folds 1-5; found {sorted(folds.unique())}.")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["id", "fold"])
    writer.writerows(zip(oof["id"].astype(str), folds))
    return output.getvalue().encode("utf-8")


def _read_abstracts(archive_path: Path) -> bytes:
    with zipfile.ZipFile(archive_path) as archive:
        member = _find_member(archive, ABSTRACT_MEMBER)
        return archive.read(member)


def _source_files() -> list[tuple[str, Path]]:
    relative_paths = [
        "data/train.csv",
        "data/Test.csv",
        "src/__init__.py",
        "src/data/__init__.py",
        "src/data/data.py",
        "src/data/text.py",
    ]
    files = [
        (f"project/{relative}", PROJECT_ROOT / relative)
        for relative in relative_paths
    ]
    # Keep the paths inside the bundle unchanged so the existing Kaggle notebooks still run.
    files.append((
        "project/scripts/train_aligned_oof_specter.py",
        PROJECT_ROOT / "experiments" / "specter2_aligned" / "scripts" / "train_aligned_oof_specter.py",
    ))
    return files


def build_bundle(
    abstract_archive: Path,
    bge_archive: Path,
    output_path: Path,
) -> None:
    missing = [
        str(path)
        for path in [abstract_archive, bge_archive]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Required result archive(s) not found: " + ", ".join(missing))

    files = _source_files()
    missing_sources = [str(path) for _, path in files if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError("Required project file(s) not found: " + ", ".join(missing_sources))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "description": "Minimal project, abstracts, and exact BGE fold reference for aligned OOF training.",
        "source_archives": {
            "abstract_archive_sha256": _sha256_bytes(abstract_archive.read_bytes()),
            "bge_archive_sha256": _sha256_bytes(bge_archive.read_bytes()),
        },
        "files": {},
    }
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for archive_name, source_path in files:
            data = source_path.read_bytes()
            bundle.writestr(archive_name, data)
            manifest["files"][archive_name] = _sha256_bytes(data)

        abstracts = _read_abstracts(abstract_archive)
        bge_folds = _read_bge_folds(bge_archive)
        bundle.writestr("project/data/abstract_matches.csv", abstracts)
        bundle.writestr("project/references/bge_oof_folds.csv", bge_folds)
        manifest["files"]["project/data/abstract_matches.csv"] = _sha256_bytes(abstracts)
        manifest["files"]["project/references/bge_oof_folds.csv"] = _sha256_bytes(bge_folds)
        bundle.writestr(
            "bundle_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abstract-archive", type=Path, default=DEFAULT_ABSTRACT_ARCHIVE)
    parser.add_argument("--bge-archive", type=Path, default=DEFAULT_BGE_ARCHIVE)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "specter2_aligned"
        / "results"
        / "aligned_specter_gpu_input.zip",
    )
    args = parser.parse_args()
    build_bundle(args.abstract_archive, args.bge_archive, args.output)
    print(f"GPU input bundle created: {args.output}")
    print(f"Bundle size: {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
