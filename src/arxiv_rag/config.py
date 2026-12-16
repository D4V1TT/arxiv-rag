"""Settings from ARXIVRAG_* environment variables or a .env file in the working directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _env(name: str, default: str) -> str:
    return os.environ.get(f"ARXIVRAG_{name}", default)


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
    collection: str = "arxiv_abstracts"
    top_k: int = 6

    @classmethod
    def from_env(cls, env_file: str | Path | None = PROJECT_ROOT / ".env") -> "Settings":
        if env_file:
            load_dotenv(env_file, override=False)
        return cls(
            llm_provider=_env("LLM_PROVIDER", cls.llm_provider),
            llm_model=_env("LLM_MODEL", cls.llm_model),
            ollama_url=_env("OLLAMA_URL", cls.ollama_url),
            ollama_num_ctx=int(_env("OLLAMA_NUM_CTX", str(cls.ollama_num_ctx))),
            openai_base_url=_env("OPENAI_BASE_URL", cls.openai_base_url),
            openai_api_key=_env("OPENAI_API_KEY", cls.openai_api_key),
            embed_model=_env("EMBED_MODEL", cls.embed_model),
            data_dir=Path(_env("DATA_DIR", str(cls.data_dir))),
            collection=_env("COLLECTION", cls.collection),
            top_k=int(_env("TOP_K", str(cls.top_k))),
        )

    @property
    def papers_path(self) -> Path:
        return self.data_dir / "papers.jsonl"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"