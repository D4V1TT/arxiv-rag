"""Embeddings with task prefixes.

Some embedding models were trained with an instruction that says what a text is for, and
expect the same at query time:

- nomic-embed-text: "search_document: " for texts we store and "search_query: " for questions
- mxbai-embed-large: no prefix for documents, and "Represent this sentence for searching
  relevant passages: " for queries.

LangChain's OllamaEmbeddings sends texts unchanged so this wrapper adds them.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: ")
}


class PrefixedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, document_prefix: str = "", query_prefix: str = "") -> None:
        self.inner = inner
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def prefixes_for(model: str) -> tuple[str, str]:
    for name, prefix in PREFIXES.items():
        if model.startswith(name):
            return prefix
    return "", ""


def make_embeddings(model: str, base_url: str) -> Embeddings:
    inner = OllamaEmbeddings(model=model, base_url=base_url)
    doc_prefix, query_prefix = prefixes_for(model)
    if doc_prefix or query_prefix:
        return PrefixedEmbeddings(inner, doc_prefix, query_prefix)
    return inner