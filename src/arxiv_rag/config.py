"""Settings from ARXIVRAG_* environment variables or a .env file in the project root.

Paths are anchored to the project root, not to the working directory, so the CLI,
the debugger and the API all find the same data.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"ARXIVRAG_{name}", default)


def _slug(text: str) -> str:
    """'mxbai-embed-large:latest' -> 'mxbai-embed-large_latest' (Chroma allows[a-zA-Z0-9._-])."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


@dataclass(frozen=True)
class Settings:
    # Chat model that writes the answers: "ollama" (local) or "openai" (any openAI-compatible API).
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b-instruct"
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 8192
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""

    # Embedding model, always local through Ollama.
    embed_model: str = "nomic-embed-text"

    data_dir: Path = PROJECT_ROOT/ "data"
    collection: str = "arxiv"
    top_k: int = 6

    retrieval_mode: str = "hybrid"
    fetch_k: int = 30 # candidates each retriever returns before fusion and reranking
    rerank_model: str = ""

    @classmethod
    def from_env(cls, env_file: str | Path | None = PROJECT_ROOT / ".env") -> "Settings":
        if env_file:
            load_dotenv(env_file, override=False)
        data_dir = Path(_env("DATA_DIR", str(cls.data_dir)))
        return cls(
            llm_provider=_env("LLM_PROVIDER", cls.llm_provider),
            llm_model=_env("LLM_MODEL", cls.llm_model),
            ollama_url=_env("OLLAMA_URL", cls.ollama_url),
            ollama_num_ctx=int(_env("OLLAMA_NUM_CTX", str(cls.ollama_num_ctx))),
            openai_base_url=_env("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env("OPENAI_API_KEY", cls.openai_api_key),
            embed_model=_env("EMBED_MODEL", cls.embed_model),
            data_dir=data_dir if data_dir.is_absolute() else PROJECT_ROOT / data_dir,
            collection=_env("COLLECTION", cls.collection),
            top_k=int(_env("TOP_K", str(cls.top_k))),
            retrieval_mode=_env("RETRIEVAL_MODE", cls.retrieval_mode),
            fetch_k=int(_env("FETCH_K", str(cls.fetch_k))),
            rerank_model=_env("RERANK_MODEL", cls.rerank_model)
        )

    def with_overrides(self, **changes) -> "Settings":
        """Copy with the given fields changed, None values are ignored."""
        return replace(self, **{k: v for k, v in changes.items() if v is not None})

    @property
    def collection_name(self) -> str:
        """One collection per embedding model. Vectors from different models live in different
        spaces, so mixing them in one collection would silently break search."""
        return f"{self.collection}__{_slug(self.embed_model)}"

    @property
    def papers_path(self) -> Path:
        return self.data_dir / "papers.jsonl"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"