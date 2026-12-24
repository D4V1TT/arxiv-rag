from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from arxiv_rag.api import create_app
from arxiv_rag.index import open_store, sync
from arxiv_rag.pipeline import Components
from arxiv_rag.retrieval import BM25Index
from conftest import KeywordEmbeddings


def _client(settings, papers, responses):
    store = open_store(settings, KeywordEmbeddings())
    sync(store, papers)
    c = Components(settings=settings, papers={p.id: p for p in papers}, store=store,
                   bm25=BM25Index(papers), llm=FakeListChatModel(responses=responses))
    return TestClient(create_app(c))


def test_health_search_ask(settings, papers):
    with _client(settings, papers, ["LoRA [arXiv:2612.00002]."]) as  client:
        assert client.get("/health").json()["papers"] == 4
        hits = client.post("/search", json={"query": "LoRA fine-tuning", "k": 2}).json()
        assert hits[0]["arxiv_id"] == "2612.00002"
        a = client.post("/ask", json={"question": "LoRA?", "auto_filter": False}).json()
        assert a["invalid_citations"] == [] and a["sources"]
        assert client.post("/search", json={"query": "x y", "mode": "nope"}).status_code == 422
        assert client.get("/").status_code == 200