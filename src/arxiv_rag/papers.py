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
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator, Literal

import arxiv
from pydantic import BaseModel

_VERSION = re.compile(r"v\d+$")

DateField = Literal["submittedDate", "lastUpdatedDate"]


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

    @property
    def version_number(self) -> int:
        return int(self.version.lstrip("v") or 1)


def _clean(text: str) -> str:
    """Collapse whitespaces."""
    return re.sub(r"\s+", " ", text).strip()


def from_result(result: arxiv.Result) -> Paper:
    short = result.get_short_id() # "2410.12345v2"
    version = _VERSION.search(short)
    paper_id = _VERSION.sub("", short)
    return Paper(
        id=paper_id,
        version=version.group(0) if version else "v1",
        title=_clean(result.title),
        abstract=_clean(result.summary),
        authors=[a.name for a in result.authors],
        categories=list(result.categories),
        primary_category=result.primary_category,
        published=result.published.date().isoformat(),
        updated=result.updated.date().isoformat(),
        abs_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=result.pdf_url or "",
    )

def build_query(category: str, since: date, until: date, date_field: DateField = "submittedDate") -> str:
    """arXiv search syntax: a category plus a submission date range (YYYMMDDHHMM)"""
    return f"cat:{category} AND {date_field}:[{since:%Y%m%d}0000 TO {until:%Y%m%d}2359]"


def fetch(categories: list[str], since: date, until: date, max_per_category: int,
          date_field: DateField = "submittedDate", client: arxiv.Client | None = None) -> Iterator[Paper]:
    client = client or arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    sort_by = (arxiv.SortCriterion.LastUpdatedDate if date_field == "lastUpdateDate"
               else arxiv.SortCriterion.SubmittedDate)
    for category in categories:
        search = arxiv.Search(
            query=build_query(category, since, until, date_field),
            max_results=max_per_category,
            sort_by=sort_by,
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


def _write_all(path: Path, papers: Iterable[Paper]) -> None:
    """Write to a temporary file, then replace: a crash mid-write never leaves a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")
    tmp.replace(path)


@dataclass
class MergeResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: int = 0
    skipped_old: int = 0

    @property
    def changed(self) -> list[str]:
        return list(dict.fromkeys(self.added + self.updated))

def merge(path: Path, papers: Iterable[Paper], min_published: str | None = None) -> MergeResult:
    """Add new papers and replace papers that arXiv has a newer version of.

    min_published: when updating by lastUpdatedDate, arXiv also returns new versions of papers
    from years ago. Unknown papers published before this date are skipped, so the corpus keeps
    its time window instead of collecting random ol papers"""
    stored = load(path)
    result = MergeResult()
    for p in papers:
        old = stored.get(p.id)
        if old is None:
            if min_published and p.published < min_published:
                result.skipped_old += 1
                continue
            stored[p.id] = p
            result.added.append(p.id)
        elif p.version_number > old.version_number:
            stored[p.id] = p
            result.updated.append(p.id)
        else:
            result.unchanged += 1
    if result.changed:
        _write_all(path, stored.values())
    return result







