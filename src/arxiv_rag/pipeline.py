"""Assembles the pieces from settings, so CLI, the evaluation and the API build them the same way."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from arxiv_rag.config import Settings
from arxiv_rag.embeddings import make_embeddings
from arxiv_rag.filters import CATEGORY_NAMES, QueryPlanner
from arxiv_rag.index import open_store
from arxiv_rag.papers import Paper, load
from arxiv_rag.rag import build_chain, make_llm
from arxiv_rag.retrieval import ArxivRetriever, BM25Index, CrossEncoderReranker, MultiQuery

DEFAULT_RERANKER = "BAAI/bge-reranker-base"


@dataclass
class Components:
    settings: Settings
    papers: dict[str, Paper]
    store: Chroma | None
    bm25: BM25Index | None
    llm: BaseChatModel | None
    reranker: CrossEncoderReranker | None = None

    def retriever(self, mode: str | None = None, k: int | None = None, multi_query: bool = False) -> ArxivRetriever:
        return ArxivRetriever(
            store=self.store,
            bm25=self.bm25,
            mode=mode or self.settings.retrieval_mode,
            k=k or self.settings.top_k,
            fetch_k=self.settings.fetch_k,
            multi_query=MultiQuery(self.llm) if multi_query and self.llm else None,
            reranker=self.reranker,
        )

    def allowed_categories(self) -> list[str]:
        """Categories the LLM may filter on: known names that actually occur in our corpus."""
        present = Counter(c for p in self.papers.values() for c in p.categories)
        return [c for c in CATEGORY_NAMES if present[c] > 0] or list(CATEGORY_NAMES)

    def chain(self, mode: str | None = None, k: int | None = None, multi_query: bool = False,
              auto_filter: bool = True) -> Runnable:
        if self.llm is None:
            raise RuntimeError("No LLM configured")
        planner = QueryPlanner(self.llm, self.allowed_categories()) if auto_filter else None
        return build_chain(self.retriever(mode, k, multi_query), self.llm, planner)


def build(settings: Settings, *, with_llm: bool = True, with_store: bool = True,
          with_bm25: bool = True, rerank_model: str | None = None) -> Components:
    papers = load(settings.papers_path)
    store = open_store(settings, make_embeddings(settings.embed_model, settings.ollama_url)) if with_store else None
    bm25 = BM25Index(list(papers.values())) if with_bm25 else None
    reranker = CrossEncoderReranker(rerank_model) if rerank_model else None
    return Components(settings=settings, papers=papers, store=store, bm25=bm25,
                      llm=make_llm(settings) if with_llm else None, reranker=reranker)