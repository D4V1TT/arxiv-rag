from langchain_core.language_models.fake_chat_models import FakeListChatModel

from arxiv_rag.evaluation import EvalQuestion, evaluate_answers, rank_of, retrieval_metrics, results_table, append_results, title_overlap
from arxiv_rag.index import open_store, sync
from arxiv_rag.rag import NOT_FOUND, ask, build_chain, format_docs
from arxiv_rag.retrieval import ArxivRetriever, BM25Index
from conftest import KeywordEmbeddings


def _retriever(settings, papers):
    store = open_store(settings, KeywordEmbeddings())
    sync(store, papers)
    return ArxivRetriever(store=store, bm25=BM25Index(papers), mode="hybrid", k=2, fetch_k=4)


def test_format_docs_shows_authors_not_python_list(settings, papers):
    text = format_docs(_retriever(settings, papers).search("LoRA"))
    assert "Ada Lovelace, Alan Turing" in text and "['" not in text


def test_ask_checks_citations_and_abstention(settings, papers):
    llm = FakeListChatModel(responses=[
        "LoRA is cheap [arXiv:2612.00002]. Also see [arXiv:9999.99999].",
        NOT_FOUND
    ])
    chain = build_chain(_retriever(settings, papers), llm)
    a = ask(chain, "How does LoRa fine-tuning work?")
    assert a.invalid_citations == ["9999.99999"] and not a.abstained
    assert any(s.cited and s.arxiv_id == "2612.00002" for s in a.sources)
    assert ask(chain, "Who won the World Cup?").abstained


def test_retrieval_metrics():
    m = retrieval_metrics(([1, 3, None, 12]))
    assert m["recall@1"] == 0.25 and m["recall@5"] == 0.5 and m["recall@10"] == 0.5
    assert m["mrr@10"] == round((1 + 1 / 3) / 4, 4)
    assert rank_of("b", ["a", "b"]) == 2 and rank_of("z", ["a"]) is None


def test_title_overlap():
    assert title_overlap("How do agents plan with tools?", "Agents that plan with tools") == 1.0
    assert title_overlap("Cheap adaptation of LLMs?", "Agents that plan with tools") == 0.0


def test_evaluate_answers_metrics(settings, papers):
    llm = FakeListChatModel(responses=["LoRA [arXiv:2612.00002].", NOT_FOUND])
    chain = build_chain(_retriever(settings, papers), llm)
    q = [EvalQuestion(qid="q1", question="LoRA fine-tuning", gold_id="2612.00002")]
    metrics, rows = evaluate_answers(chain, q, ["What is capital of Australia?"])
    assert metrics["gold_cited"] == 1.0 and metrics["abstained_unanswerable"] == 1.0
    assert metrics["citations_valid"] == 1.0 and len(rows) == 2


def test_results_table(tmp_path):
    path = tmp_path / "results.jsonl"
    append_results(path, "retrieval", {"embed": "nomic", "mode": "hybrid"}, {"mrr@10": 0.5})
    table = results_table(path)
    assert "| embed | mode | mrr@10 |" in table and "| nomic | hybrid | 0.500 |" in table

