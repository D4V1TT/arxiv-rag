"""Download paper metadata from arXiv and keep it in a local JSONL file.

I use the official arXiv API through the arxiv package.

Each paper is stored once, by its ID without the version suffix ("2410.12345", not
"2410.12345v2"), so  a paper listed in several categories, or fetched again, is not
duplicated. The file is the source of truth; the vector index is built from it and can always
be rebuilt.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator

import arxiv
from pydantic import BaseModel

_VERSION = re.compile(r"v\d+$")


class Paper(BaseModel):
    id: str # e.g. "2410.12345"
    version: str # e.g. "v2"
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    published: str
    updated: str
    abs_url: str
    pdf_url: str


def _clean(text: str) -> str:
    """Collapse whitespaces."""
    return re.sub(r"\s+", " ", text).strip()


def from_result(result: arxiv.Result) -> Paper:
    short = result.get_short_id()
    version = _VERSION.search(short)
    return Paper(
        id=_VERSION.sub("", short),
        version=version.group(0) if version else "v1",
        title=_clean(result.title),
        abstract=_clean(result.summary),
        authors=[a.name for a in result.authors],
        categories=list(result.categories),
        primary_category=result.primary_category,
        published=result.published.date().isoformat(),
        updated=result.updated.date().isoformat(),
        abs_url=f"https://arxiv.org/abs/{_VERSION.sub("", short)}",
        pdf_url=result.pdf_url or "",
    )

def build_query(category: str, since: date, until:date) -> str:
    """arXiv search syntax: a category plus a submission date range (YYYMMDDHHMM)"""
    return f"cat:{category} AND submittedDate:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]"


def fetch(categories: list[str], since: date, until: date, max_per_category: int,
          client: arxiv.Client | None = None) -> Iterator[Paper]:
    client = client or arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    for category in categories:
        search = arxiv.Search(
            query=build_query(category, since, until),
            max_results=max_per_category,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending
        )
        for result in client.results(search):
            yield from_result(result)


def load(path: Path) -> dict[str, Paper]:
    if not path.exists():
        return {}
    papers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = Paper.model_validate_json(line)
            papers[p.id] = p
    return papers


def save_new(path: Path, papers: Iterable[Paper]) -> tuple[int, int]:
    """Append papers that are not stored yet. Returns (added, skipped)."""
    existing = load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = skipped = 0

    with open(path, "a", encoding="utf-8") as f:
        for p in papers:
            if p.id in existing:
                skipped += 1
                continue
            existing[p.id] = p
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")
            added += 1
    return added, skipped







