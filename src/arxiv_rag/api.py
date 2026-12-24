"""Web API (FastAPI) and a one-page UI.

    GET   /          the UI (static.index.html)
    GET   /health    is server up, how many papers and vectors
    POST  /search    retrieved papers only, no LLM
    POST  /ask       answer with citations

The heavy objects (Chroma client, BM25 index, LLM client) are built once at startup in the
lifespan handler and shared by all request.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from  fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from arxiv_rag.config import Settings
from arxiv_rag.filters import SearchFilter
from arxiv_rag.pipeline import Components, build
from arxiv_rag.rag import Answer, ask
from arxiv_rag.retrieval import MODES

STATIC = Path(__file__).parent / "static"


class FilterIn(BaseModel):
    categories: list[str] = Field(default_factory=list)
    since: date | None = None
    until: date | None = None

    def to_filter(self) -> SearchFilter:
        return SearchFilter(categories=self.categories, since=self.since, until=self.until)


class SearchIn(FilterIn):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=10, ge=1, le=50)
    mode: str | None = None


class AskIn(FilterIn):
    question: str = Field(min_length=2, max_length=500)
    k: int = Field(default=None, ge=1, le=20)
    mode: str | None = None
    auto_filter: bool = True


class PaperOut(BaseModel):
    arxiv_id: str
    title: str
    published: str
    url: str


def create_app(components: Components | None = None) -> FastAPI:
    """components can be passed in by tests, normally they are built from settings at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.c = components or build(Settings.from_env())
        yield

    app = FastAPI(title="arxiv-rag", lifespan=lifespan)

    def _mode(mode:str | None) -> str | None:
        if mode is not None and mode not in MODES:
            raise HTTPException(422, f"mode must be one of {MODES}")
        return mode

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        c: Components = request.app.state.c
        vectors = len(c.store.get(include=[])["ids"]) if c.store is not None else 0
        return {"status": "ok", "papers": len(c.papers), "vectors": vectors,
                "embed_model": c.settings.embed_model, "llm": c.settings.llm_model,
                "categories": c.allowed_categories()}

    @app.post("/search", response_model=list[PaperOut])
    def search(body: SearchIn, request: Request) -> list[PaperOut]:
        c: Components = request.app.state.c
        docs = c.retriever(mode=_mode(body.mode), k=body.k).search(body.query, body.to_filter())
        return [PaperOut(**{k: d.metadata[k] for k in ("arxiv_id", "title", "published", "url")}) for d in docs]

    @app.post("/ask", response_model=Answer)
    def ask_endpoint(body: AskIn, request: Request) -> Answer:
        c: Components = request.app.state.c
        chain = c.chain(mode=_mode(body.mode), k=body.k, auto_filter=body.auto_filter)
        try:
            return ask(chain, body.question, body.to_filter())
        except Exception as e:
            raise HTTPException(502, f"LLM call failed: {type(e).__name__}: {e}") from e

    return app

app = create_app()