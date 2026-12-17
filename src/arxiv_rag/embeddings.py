"""Embeddings with task prefixes.

nomic-embed-text was trained with a prefix that says what a text is for: "search_document: "
for texts we store and "search_query: " for questions.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

class PrefixedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, document_prefix: str = "search_document: ", query_prefix: str = "search_query: ") -> None:
        self.inner = inner
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def make_embeddings(model: str, base_url: str) -> Embeddings:
    inner = OllamaEmbeddings(model=model, base_url=base_url)

    return PrefixedEmbeddings(inner) if model.startswith("nomic-embed") else inner