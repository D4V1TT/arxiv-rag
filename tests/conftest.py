"""Offline test helpers: no Ollama, no arXiv. Embeddings hash words into a small vector, so
texts that share words are clos, good enough to test the not retrieval quality."""

from __future__ import annotations

import hashlib
import math
import re

import pytest
from langchain_core.embeddings import Embeddings

from arxiv_rag.config import Settings
from arxiv_rag.papers import Paper


class KeywordEmbeddings(Embeddings):
    dim = 64

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def make_paper(pid: str, title: str, abstract: str, published: str = "2026-12-01",
               categories: list[str] | None = None, version: str = "v1") -> Paper:
    cats = categories or ["cs.CL"]
    return Paper(id=pid, version=version, title=title, abstract=abstract, authors=["Ada Lovelace", "Alan Turing"],
                 categories=cats, primary_category=cats[0], published=published, updated=published,
                 abs_url=f"https://arxiv.org/abs/{pid}", pdf_url="")


@pytest.fixture
def papers() -> list[Paper]:
    return [
        make_paper("2612.00001", "Retrieval augmented generation for legal documents",
                   "We study retrieval augmented generation on court rulings and contracts.", "2026-12-01", ["cs.CL", "cs.IR"]),
        make_paper("2612.00002", "LoRA fine-tuning of small language models",
                   "Low-rank adaptation LoRA lets us fine-tune language models cheaply.", "2026-12-05", ["cs.LG"]),
        make_paper("2612.00003", "Agents that plan with tools",
                   "Language model agents call tools and plan multi-step actions.", "2026-11-20", ["cs.AI"]),
        make_paper("2612.00004", "Image segmentation with transformers",
                   "Vision transformers segment medical images.", "2026-12-10", ["cs.CV"]),
    ]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data")
