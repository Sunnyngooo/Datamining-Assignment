"""Fetch public OpenAlex records (references, topics, concepts, keywords) for all papers.

Source: OpenAlex Works API (https://docs.openalex.org, CC0 data). No labels are
sent or retrieved. Lookup routes, in order:
  1. exact DOI (``filter=doi:...``) for every paper with a 10.xxxx DOI;
  2. OpenAlex work id already recorded in abstract_matches.csv
     (source=openalex, title similarity >= 0.95) for papers still unmatched.
A record is accepted only if its title matches ours (similarity >= --min-title-sim).

Raw API pages are cached under <out-dir>/pages so reruns are offline and
reproducible; the tidy table is written to <out-dir>/openalex_features.csv.

  python scripts/fetch_openalex.py
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion import ABSTRACT_MEMBER, INPUT_BUNDLE, load_papers, normalize_doi, sha256_file  # noqa: E402

API = "https://api.openalex.org/works"
FIELDS = ("id", "doi", "title", "publication_year", "referenced_works", "referenced_works_count",
          "topics", "concepts", "keywords", "type")
BATCH = 50
DEFAULT_OUT = PROJECT_ROOT / "results" / "features" / "openalex"


def norm_title(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text or "").casefold())).strip()


def title_sim(a: str, b: str) -> float:
    a, b = norm_title(a), norm_title(b)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def short_id(url: str) -> str:
    return str(url or "").rsplit("/", 1)[-1]


def fetch_pages(keys: list[str], route: str, pages_dir: Path, session: requests.Session) -> list[dict]:
    pages_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for start in range(0, len(keys), BATCH):
        batch = keys[start:start + BATCH]
        path = pages_dir / f"{route}_{start:05d}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached["requested"] != batch:
                raise RuntimeError(f"{path.name} was fetched for a different key list; delete pages/ to refetch")
            records += cached["records"]
            continue
        params = {"filter": f"{route}:" + "|".join(batch), "per_page": 200, "select": ",".join(FIELDS)}
        for attempt in range(4):
            response = session.get(API, params=params, timeout=30)
            if response.status_code not in {429, 500, 502, 503, 504}:
                break
            time.sleep(5 * (attempt + 1))
        response.raise_for_status()
        payload = response.json()
        snapshot = {"requested": batch, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "records": payload["results"]}
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        records += snapshot["records"]
        print(f"{route}: {min(start + BATCH, len(keys))}/{len(keys)} keys, {len(payload['results'])} records", flush=True)
        time.sleep(0.5)
    return records


def tidy(record: dict) -> dict:
    topics = record.get("topics") or []
    return {
        "openalex_id": short_id(record.get("id")),
        "oa_title": record.get("title") or "",
        "oa_year": record.get("publication_year"),
        "oa_type": record.get("type") or "",
        "referenced_works": " ".join(short_id(w) for w in record.get("referenced_works") or []),
        "referenced_works_count": record.get("referenced_works_count") or 0,
        # "id:score" tokens; subfield/field ids are coarser topic groupings.
        "topics": " ".join(f"{short_id(t['id'])}:{t.get('score', 0):.4f}" for t in topics),
        "subfields": " ".join(f"{short_id(t['subfield']['id'])}:{t.get('score', 0):.4f}" for t in topics if t.get("subfield")),
        "concepts": " ".join(f"{short_id(c['id'])}:{c.get('score', 0):.4f}" for c in record.get("concepts") or []
                             if c.get("level", 0) >= 1),
        "keywords": " ".join(f"{short_id(k['id'])}:{k.get('score', 0):.4f}" for k in record.get("keywords") or []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-title-sim", type=float, default=0.90)
    args = parser.parse_args()

    train, test = load_papers()
    papers = pd.concat([train.drop(columns="Label"), test], ignore_index=True)
    papers["doi_norm"] = normalize_doi(papers["doi"])
    session = requests.Session()
    session.headers["User-Agent"] = "co3029-coursework-research-client"

    # Route 1: DOI.
    valid = papers["doi_norm"].str.fullmatch(r"10\.\d{4,9}/[^\s|,]+")
    dois = sorted(set(papers.loc[valid, "doi_norm"]))
    by_doi: dict[str, list[dict]] = {}
    for record in fetch_pages(dois, "doi", args.out_dir / "pages", session):
        by_doi.setdefault(normalize_doi(pd.Series([record.get("doi") or ""]))[0], []).append(record)

    chosen: dict[str, tuple[dict, str, float]] = {}
    for row in papers.itertuples():
        candidates = by_doi.get(row.doi_norm, [])
        if candidates:
            best = max(candidates, key=lambda r: title_sim(row.title, r.get("title")))
            sim = title_sim(row.title, best.get("title"))
            if sim >= args.min_title_sim:
                chosen[row.id] = (best, "doi", sim)

    # Route 2: OpenAlex ids recorded during the earlier abstract matching.
    with zipfile.ZipFile(INPUT_BUNDLE) as archive:
        matches = pd.read_csv(io.BytesIO(archive.read(ABSTRACT_MEMBER)), dtype=str, keep_default_na=False)
    sim_prev = pd.to_numeric(matches["title_similarity"], errors="coerce").fillna(0)
    known = matches[matches["source"].eq("openalex") & matches["status"].eq("matched") & sim_prev.ge(0.95)]
    known = known[~known["id"].isin(chosen)]
    work_ids = known.set_index("id")["source_id"].map(short_id)
    by_work = {short_id(r["id"]): r for r in fetch_pages(sorted(set(work_ids)), "openalex", args.out_dir / "pages", session)}
    titles = papers.set_index("id")["title"]
    for paper_id, work in work_ids.items():
        record = by_work.get(work)
        if record is not None:
            sim = title_sim(titles[paper_id], record.get("title"))
            if sim >= args.min_title_sim:
                chosen[paper_id] = (record, "openalex_id", sim)

    rows = []
    for paper_id in papers["id"]:
        if paper_id in chosen:
            record, route, sim = chosen[paper_id]
            rows.append({"id": paper_id, "route": route, "title_sim": round(sim, 4), **tidy(record)})
        else:
            rows.append({"id": paper_id, "route": "none", "title_sim": 0.0})
    table = pd.DataFrame(rows)
    out = args.out_dir / "openalex_features.csv"
    table.to_csv(out, index=False, lineterminator="\n")

    n_train = len(train)
    has_refs = table["referenced_works"].fillna("").ne("")
    summary = {
        "matched_train": int(table["route"].ne("none")[:n_train].sum()), "n_train": n_train,
        "matched_test": int(table["route"].ne("none")[n_train:].sum()), "n_test": len(test),
        "with_references_train": int(has_refs[:n_train].sum()), "with_references_test": int(has_refs[n_train:].sum()),
        "by_route": table["route"].value_counts().to_dict(),
        "test_matched_by_venue": table[n_train:].assign(v=test["venue"].to_numpy()).groupby("v")["route"]
        .apply(lambda s: f"{s.ne('none').sum()}/{len(s)}").to_dict(),
        "features_sha256": sha256_file(out),
        "min_title_sim": args.min_title_sim,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
