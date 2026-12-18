"""Build and open the Chroma vector store.

The JSONL file is the source of truth; Chroma is a derived index. sync makes the index match
the file: it embeds papers it has never seen and re-embeds papers whose version changed.
"""

from __future__ import annotations

from typing import Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from arxiv_rag.config import Settings
from arxiv_rag.papers import Paper

MAX_AUTHORS = 10


def to_document(paper: Paper) -> Document:
    # Chroma metadata accepts str, int, float, boll and non-empty lists of one ot those types
    metadata = {
        "arxiv_id": paper.id,
        "version": paper.version,
        "title": paper.title,
        "primary_category": paper.primary_category,
        "categories": paper.categories,
        "published": paper.published,
        # Range operators ($gte, $lte) only work on numbers, so the date is also sorted as one
        "published_int": int(paper.published.replace("-", "")),
        "url": paper.abs_url,
    }
    if paper.authors:
        metadata["authors"] = paper.authors[:MAX_AUTHORS]
        metadata["more_authors"] = len(paper.authors) > MAX_AUTHORS

    return Document(id=paper.id, page_content=f"{paper.title}\n\n{paper.abstract}", metadata=metadata)


def open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"}
    )


def stored_versions(store: Chroma) -> dict[str, str]:
    """ID -> version for everything in the collection"""
    data = store.get(include=["metadatas"])
    return {i : (m or {}).get("version", "") for i, m in zip(data["ids"], data["metadatas"])}


def sync(store: Chroma, papers: list[Paper], batch_size: int = 64,
         progress: Callable[[int, int], None] | None = None) -> tuple[int, int, int]:
    """Embed new papers and re-embed papers with a new version. Returns (added, updated, unchanged).

    add_documents with existing IDs is an upsert in langchain-chroma, so an updated paper
    replaces its old vector instead of creating a duplicate.
    """
    known = stored_versions(store)
    new = [p for p in papers if p.id not in known]
    changed = [p for p in papers if p.id in known and known[p.id] != p.version]
    todo = new + changed
    for start in range(0, len(todo), batch_size):
        batch = todo[start: start + batch_size]
        store.add_documents([to_document(p) for p in batch], ids=[p.id for p in batch])
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))
    return len(new), len(changed), len(papers) - len(todo)
