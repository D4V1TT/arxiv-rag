"""Retrieval: vector search, keyword search (BM25), hybrid fusion, multi-query and reranking.

    query  --+--> vector search (Chroma, meaning)    --+
             |                                         +--> RRF  fusion --> (rerank) --> top k
             +--> BM25 keyword search (exact terms)  --+

Why two retrievers: embeddings find papers that mean the same thing in other words, but they
are weak on exact terms such as model names, dataset names and acronyms ("LoRA", "GSM8K").
BM25 is the opposite. Reciprocal Rank Fusion (RRF) combines the two rankings using only
positions, so the very different score scales of cosine similarity and BM25 never have to be
compared.
"""

from __future__ import annotations

import re
from typing import Any

import bm25s
import Stemmer
import numpy as np
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from arxiv_rag.filters import SearchFilter
from arxiv_rag.index import to_document
from arxiv_rag.papers import Paper

MODES = ("vector", "bm25", "hybrid")

# --- BM25 ---


_STOPWORDS = set("""a an and are as at be by for from has have how in is it its of on or that the
this to was we what which with who why can do does our their these they using use used via
paper papers work works recent new""".split())
_STEMMER = Stemmer.Stemmer("english")

def tokenize(text: str) -> list[str]:
    return bm25s.tokenize(text, stopwords=_STOPWORDS, stemmer=_STEMMER, return_ids=False, show_progress=False)[0]


class BM25Index:
    """Keyword index over title + abstract, built in memory."""

    def __init__(self, papers: list[Paper]) -> None:
        self.papers = papers
        self.model = bm25s.BM25()
        self.model.index([tokenize(f"{p.title} {p.abstract}") for p in papers], show_progress=False)

    def search(self, query: str, k: int, flt: SearchFilter | None = None) -> list[tuple[Paper, float]]:
        tokens = tokenize(query)
        if not tokens or not self.papers:
            return []
        scores = self.model.get_scores(tokens)
        results = []
        for i in np.argsort(-scores):
            if scores[i] <= 0:
                break
            paper = self.papers[i]
            if flt and not flt.matches(paper):
                continue
            results.append((paper, float(scores[i])))
            if len(results) == k:
                break
        return results


# --- Fusion ---

def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank of d)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: scores[d], reverse=True)


# --- Multi-query ---

MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the user's question in {n} different ways, so a search over paper
abstracts can find papers that use different wording.

Rules:
- Plain English sentences or phrases, the way an abstract would describe the topic.
- Use synonyms and related technical terms, keep the same meaning.
- No search syntax: no quotes, AND/OR, 'arXiv:', 'in title', or field names.
- One rewrite per line, no numbering, nothing else.

Example question: How do language models use tools?
Example output:
large language models calling external tools and APIs
tool-augmented LLM agents that invoke functions
teaching language models to decide when to use a tool"""),
    ("human", "{question}"),
])


class MultiQuery:
    """Asks the LLM for alternative phrasings. Helps when the user's words differ from the
    papers' words.
    """
    def __init__(self, llm: BaseChatModel, n: int = 3) -> None:
        self.n = n
        self.chain = MULTI_QUERY_PROMPT | llm | StrOutputParser()

    def expand(self, question: str) -> list[str]:
        try:
            text = self.chain.invoke({"question": question, "n": self.n})
        except Exception:
            return []
        lines = [re.sub(r"^\s*(?:[-*\d.)]+\s*)", "", line).strip() for line in text.splitlines()]
        return [line for line in lines if line and line.lower() != question.lower()][:self.n]


# --- Reranking---
class CrossEncoderReranker:
    """A cross-encoder reads query and document together and scores their relevance. Much more
    accurate than comparing two separate embeddings, but too slow to run over the whole corpus,
    so it only reorders the few dozen candidates that retrieval already found.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        if not docs:
            return []
        scores = self.model.predict([(query, d.page_content) for d in docs])
        order = np.argsort(-np.asarray(scores))[:top_n]
        return [docs[i] for i in order]


# --- The retriever ---

class ArxivRetriever(BaseRetriever):
    """One retriever with all options. It implements Langchain's BaseRetriever, so it can be
    used anywhere a retriever is expected."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Chroma | None = None
    bm25: BM25Index | None = None
    mode: str = "hybrid"
    k: int = 6
    fetch_k: int = 30
    multi_query: MultiQuery | None = None
    reranker: Any = None
    default_filter: SearchFilter = SearchFilter()

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.search(query, self.default_filter)

    def search(self, query: str, flt: SearchFilter | None = None, k: int | None = None) -> list[Document]:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        k = k or self.k
        flt = flt or SearchFilter()
        queries = [query] + (self.multi_query.expand(query) if self.multi_query else [])

        rankings: list[list[str]] = []
        docs: dict[str, Document] = {}
        for q in queries:
            if self.mode in ("vector", "hybrid") and self.store is not None:
                found = self.store.similarity_search(q, k=self.fetch_k, filter=flt.to_chroma_where())
                rankings.append([d.metadata["arxiv_id"] for d in found])
                for d in found:
                    docs.setdefault(d.metadata["arxiv_id"], d)
            if self.mode in ("bm25", "hybrid") and self.bm25 is not None:
                found_kw = self.bm25.search(q, k=self.fetch_k, flt=flt)
                rankings.append([p.id for p, _ in found_kw])
                for p, _ in found_kw:
                    docs.setdefault(p.id, to_document(p))

        ranked = rrf(rankings) if len(rankings) > 1 else (rankings[0] if rankings else [])
        candidates = [docs[i] for i in ranked[: self.fetch_k]]
        if self.reranker is not None:
            return self.reranker.rerank(query, candidates, k)
        return candidates[:k]


