from datetime import date

from arxiv_rag.filters import SearchFilter
from arxiv_rag.index import open_store, stored_versions, sync, to_document
from arxiv_rag.retrieval import ArxivRetriever, BM25Index, rrf, tokenize
from conftest import KeywordEmbeddings


def test_rrf_rewards_agreement():
    # b is 2nd in both lists, a and d are 1st in one list only: agreement wins
    assert rrf([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"


def test_bm25_ranks_and_filters(papers):
    bm25 = BM25Index(papers)
    assert bm25.search("LoRA fine-tuning", k=3)[0][0].id == "2612.00002"
    assert bm25.search("LoRA", k=3, flt=SearchFilter(categories=["cs.CV"])) == []
    assert bm25.search("the of and", k=3) == []


def test_to_document_metadata_types(papers):
    m = to_document(papers[0]).metadata
    assert m["categories"] == ["cs.CL", "cs.IR"] and m["published_int"] == 20261201 and m["version"] == "v1"


def test_sync_adds_then_reembeds_new_versions(settings, papers):
    store = open_store(settings, KeywordEmbeddings())
    assert sync(store, papers) == (4, 0 ,0)
    assert sync(store, papers) == (0, 0, 4)
    revised = [papers[0].model_copy(update={"version": "v2"})] + papers[1:]
    assert sync(store, revised) == (0, 1 ,3)
    assert stored_versions(store)["2612.00001"] == "v2" and len(stored_versions(store)) == 4


def test_hybrid_retriever_with_chroma(settings, papers):
    store = open_store(settings, KeywordEmbeddings())
    sync(store, papers)
    r = ArxivRetriever(store=store, bm25 = BM25Index(papers), mode="hybrid", k=2, fetch_k=4)
    assert r.search("language model agents tools")[0].metadata["arxiv_id"] == "2612.00003"

    recent = r.search("language models", SearchFilter(since=date(2026, 12, 2)))
    assert all(d.metadata["published"] >= "2026-12-02" for d in recent)
    only_cv = r.search("language models transformers", SearchFilter(categories=["cs.CV"]))
    assert [d.metadata["arxiv_id"] for d in only_cv] == ["2612.00004"]
    # Works as a normal LangChain retriever too
    assert len(r.invoke("retrieval augmented generation")) == 2


class _FakeReranker:
    def rerank(self, query, docs, top_n):
        return list(reversed(docs))[:top_n]


def test_reranker_reorders_candidates(settings, papers):
    store = open_store(settings, KeywordEmbeddings())
    sync(store, papers)
    plain = ArxivRetriever(store=store, mode="vector", k=4, fetch_k=4).search("language models")
    reranked = ArxivRetriever(store=store, mode="vector", k=4, fetch_k=4, reranker=_FakeReranker()).search("language models")
    assert [d.id for d in reranked] == [d.id for d in reversed(plain)]