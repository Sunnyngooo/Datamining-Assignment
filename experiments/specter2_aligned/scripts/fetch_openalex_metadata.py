"""Cache public OpenAlex records by exact DOI for the local bibliographic experiment."""

import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile

import pandas as pd
import requests

from build_submission import TEST_CSV, TRAIN_CSV
from evaluate import ROOT, read_csv
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent / "openalex_bibliography"
DOI_PREFIX = r"^https?://(?:dx\.)?doi\.org/"
FIELDS = ("id", "doi", "title", "publication_year", "biblio", "referenced_works_count", "type",
          "counts_by_year", "citation_normalized_percentile", "abstract_inverted_index")
GRAPH_FIELDS = ("id", "doi", "title", "publication_year", "referenced_works", "topics",
                "keywords", "authorships", "type", "abstract_inverted_index")


def doi_keys(papers):
    return papers.doi.str.strip().str.casefold().str.replace(DOI_PREFIX, "", regex=True)


def previous_matches():
    bundle = ROOT / "experiments/specter2_aligned/results/aligned_specter_gpu_input.zip"
    with ZipFile(bundle) as source:
        return read_csv(source, "project/data/abstract_matches.csv")


def known_work_ids():
    matches = previous_matches()
    matched = matches.status.eq("matched") & matches.source.eq("openalex") & matches.title_similarity.ge(.95)
    ids = matches.loc[matched, "source_id"].str.extract(r"(?i)(W\d+)$", expand=False)
    return pd.Series(ids.str.upper().to_numpy(), index=matches.id[matched], name="openalex_id").dropna()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--known-works", action="store_true")
    mode.add_argument("--citation-graph", action="store_true", help="Extend existing OpenAlex snapshots with graph fields")
    args = parser.parse_args()
    if args.citation_graph:
        snapshots = sorted((*OUTPUT.glob("pages/page_*.json"), *OUTPUT.glob("work_pages/page_*.json")))
        if not snapshots:
            raise FileNotFoundError("No existing OpenAlex snapshots to extend")
        ids = sorted({row["id"].rsplit("/", 1)[-1] for path in snapshots
                      for row in json.loads(path.read_text(encoding="utf-8"))["records"]})
        query_key, pages = "openalex", OUTPUT.parent / "citation_graph" / "pages"
    elif args.known_works:
        ids = sorted(set(known_work_ids()))
        query_key, pages = "openalex", OUTPUT / "work_pages"
    else:
        train, _ = load_input(TRAIN_CSV)
        test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
        dois = doi_keys(pd.concat((train, test), ignore_index=True))
        ids = sorted(set(dois[dois.str.fullmatch(r"10\.\d{4,9}/[^\s|,]+")]))
        query_key, pages = "doi", OUTPUT / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    fields = GRAPH_FIELDS if args.citation_graph else FIELDS
    with requests.Session() as client:
        for start in range(0, len(ids), 75):
            batch = ids[start:start + 75]
            path = pages / f"page_{start:04d}.json"
            if path.exists():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["requested"] != batch:
                    raise ValueError(f"DOIs in {path.name} do not match the current dataset")
                continue
            url = "https://api.openalex.org/works"
            params = {"filter": query_key + ":" + "|".join(batch), "per_page": 100, "select": ",".join(fields)}
            for attempt in range(3):
                response = client.get(url, params=params, timeout=20)
                if response.status_code not in {429, 500, 502, 503, 504}:
                    break
                if attempt < 2:
                    delay = response.headers.get("Retry-After", "")
                    time.sleep(max(5 * (attempt + 1), min(int(delay), 60) if delay.isdecimal() else 0))
            if not response.ok:
                raise RuntimeError(f"OpenAlex returned HTTP {response.status_code} at batch {start}")
            payload = response.json()
            if payload["meta"]["count"] != len(payload["results"]):
                raise ValueError(f"Incomplete batch beginning at row {start}")
            snapshot = {"requested": batch, "records": payload["results"]}
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
            print(f"OpenAlex {start + len(batch)}/{len(ids)} | returned {len(snapshot['records'])}", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
