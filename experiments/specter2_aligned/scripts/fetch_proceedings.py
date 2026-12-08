"""Cache CAV and KR conference track metadata from public tables of contents."""

import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import pandas as pd
import requests

from build_submission import TEST_CSV, TRAIN_CSV
from fetch_openalex_metadata import doi_keys
from src.data.data import load_input

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "proceedings"
SPRINGER = "https://link.springer.com"
KR = "https://proceedings.kr.org"


def read_page(client, url, name):
    path = OUTPUT / f"{name}.html"
    if not path.is_file():
        response = client.get(url, timeout=18)
        if response.status_code in (404, 410):
            print(f"Unavailable source {name}: HTTP {response.status_code}", flush=True)
            return None
        response.raise_for_status()
        path.write_bytes(response.content)
        time.sleep(.35)
    return BeautifulSoup(path.read_bytes(), "html.parser")


def springer_volumes(client, papers):
    index = read_page(client, f"{SPRINGER}/conference/cav", "springer_cav_index")
    volumes = {}
    for year in set(papers.year.dropna()):
        block = index.select_one(f'[id="conference-list-{year}"]')
        if block:
            for link in block.select('[data-test="bookTitle"] a[href^="/book/"]'):
                volumes[link["href"]] = int(year)
    # The series landing page links only the first volume of multi-part proceedings.
    books = doi_keys(papers).str.extract(r"^(10\.1007/978[\d-]+)_\d+$", expand=False)
    for doi, year in zip(books, papers.year, strict=True):
        if isinstance(doi, str):
            volumes.setdefault("/book/" + doi, int(year))
    return dict(sorted(volumes.items(), key=lambda item: (item[1], item[0])))


def springer_records(client, papers):
    rows = []
    for path, year in springer_volumes(client, papers).items():
        book = path.rsplit("/", 1)[-1]
        initial = read_page(client, SPRINGER + path, f"springer_{book}_1")
        if initial is None:
            continue
        book_title = initial.select_one("h1")
        if book_title is None:
            raise ValueError(f"Missing title of proceedings {book}")
        series = re.sub(r"[^a-z]+", "_", book_title.get_text(" ", strip=True).casefold()).strip("_")
        page_links = sorted({link["href"].split("#")[0]
                             for link in initial.select('a[href*="?page="]') if link["href"].startswith(path)})
        for section_page in [initial, *(read_page(client, urljoin(SPRINGER, url), f"springer_{book}_{url.split('=')[-1]}")
                                        for url in page_links if not url.endswith("=1"))]:
            if section_page is None:
                continue
            toc = section_page.select_one('[data-title="book-toc"]')
            if toc is None:
                continue
            section = ""
            for node in toc.select('[data-title="part-title"], li[data-test="chapter"]'):
                if node.get("data-title") == "part-title":
                    section = node.get_text(" ", strip=True)
                    continue
                title = node.select_one('a[href^="/chapter/"]')
                if title is None:
                    continue
                spans = node.select_one('[data-test="page-number"]')
                page = re.search(r"(\d+)\s*[-–]\s*(\d+)", spans.get_text() if spans else "")
                rows.append(dict(venue="cav", series=series, year=year,
                                 volume=book, section=section, doi=title["href"].removeprefix("/chapter/").casefold(),
                                 title=title.get_text(" ", strip=True), pages=int(page[2])-int(page[1])+1 if page else None,
                                 source=SPRINGER + path))
        print(f"Springer {year} {book} | {len(rows)} chapters collected", flush=True)
    return rows


def kr_records(client, papers):
    index = read_page(client, KR, "kr_index")
    available = {int(match[1]) for a in index.find_all("a", href=True)
                 if (match := re.fullmatch(r"/(20\d\d)/", a["href"]))}
    rows = []
    for year in sorted(available & set(papers.year.dropna())):
        source = f"{KR}/{year}/"
        page = read_page(client, source, f"kr_{year}")
        if page is None:
            continue
        section = ""
        for item in page.select('h2[id], ul[class*="track_papers"]'):
            if item.name == "h2":
                section = item.get_text(" ", strip=True)
                continue
            for title in item.select('div[class*="track_paperinfo"] > a[href]'):
                index_path = urlsplit(title["href"]).path.strip("/").split("/")
                if len(index_path) != 2 or not index_path[-1].isdigit():
                    continue
                rows.append(dict(venue="kr", series="knowledge_representation_reasoning", year=int(year),
                                 volume=str(year), section=section, doi=f"10.24963/kr.{year}/{index_path[-1]}",
                                 title=title.get_text(" ", strip=True), pages=None, source=source))
        print(f"KR {year} | {len(rows)} papers collected", flush=True)
    return rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, _ = load_input(TRAIN_CSV)
    test, _ = load_input(TEST_CSV, known_venues=set(train.venue), train_flag=False)
    papers = pd.concat((train, test), ignore_index=True)
    with requests.Session() as client:
        rows = springer_records(client, papers.loc[papers.venue.eq("cav")])
        rows.extend(kr_records(client, papers.loc[papers.venue.eq("kr")]))
    output = OUTPUT / "public_proceedings.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
