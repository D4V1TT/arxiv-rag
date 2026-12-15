"""Build and open the Chroma vector store."""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from arxiv_rag.config import Settings
from arxiv_rag.papers import Paper


def to_document(paper: Paper) -> Document:
    return Document(
        id=paper.id,
        page_content=f"{paper.title}\n\n{paper.abstract}",
        metadata={
            "arxiv_id": paper.id,
            "title": paper.title,
            "authors": paper.authors[:10],
            "primary_category": paper.primary_category,
            "categories": paper.categories,
            "published": paper.published,
            "published_int": int(paper.published.replace("-", "")),
            "url": paper.abs_url,
        }
    )


def open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"}
    )


def index_papers(store: Chroma, papers: list[Paper], batch_size: int = 64, progress=None) -> tuple[int, int]:
    """Add papers that are not in the store yet. Re-running is cheap: known IDs are skipped,
    so only new papers are embedded. Returns (added, skipped)"""
    known = set(store.get(include=[])["ids"])
    new = [p for p in papers if p.id not in known]
    for start in range(0, len(new), batch_size):
        batch = new[start: start + batch_size]
        store.add_documents([to_document(p) for p in batch], ids=[p.id for p in batch])
        if progress:
            progress(min(start + batch_size, len(new)), len(new))
    return len(new), len(papers) - len(new)
