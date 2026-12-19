from datetime import date

from langchain_core.runnables import RunnableLambda

from arxiv_rag.filters import QueryPlan, QueryPlanner, SearchFilter, plan_to_filter
from conftest import make_paper


def test_where_single_condition_is_not_wrapped():
    assert SearchFilter(categories=["cs.CL"]).to_chroma_where() == {"categories": {"$contains": "cs.CL"}}
    assert SearchFilter().to_chroma_where() is None


def test_where_combines_with_and_and_or():
    w = SearchFilter(categories=["cs.CL", "cs.IR"], since=date(2026, 12, 1)).to_chroma_where()
    assert w == {"$and": [
        {"$or": [{"categories": {"$contains": "cs.CL"}}, {"categories": {"$contains": "cs.IR"}}]},
        {"published_int": {"$gte": 20261201}},
    ]}


def test_python_filter_matches_chroma_semantics():
    p = make_paper("1", "t", "a", published="2026-12-05", categories=["cs.LG", "stat.ML"])
    assert SearchFilter(categories=["stat.ML"]).matches(p)
    assert not SearchFilter(categories=["cs.CV"]).matches(p)
    assert SearchFilter(since=date(2026, 12, 5), until=date(2026, 12, 5)).matches(p)
    assert not SearchFilter(since=date(2026, 12, 6)).matches(p)


def test_plan_validation_drops_bad_values():
    plan = QueryPlan(search_query="rag", categories=["cs.CL", "cs.MADEUP"], days_back=7, until="not a date")
    f = plan_to_filter(plan, today=date(2026, 12, 19), allowed=["cs.CL", "cs.IR"])
    assert f.categories == ["cs.CL"] and f.since == date(2026, 12, 12) and f.until is None


def test_explicit_filter_wins_over_extracted():
    explicit = SearchFilter(since=date(2026, 12, 1))
    extracted = SearchFilter(categories=["cs.CL"], since=date(2026, 11, 1))
    merged = explicit.merged_with(extracted)
    assert merged.since == date(2026, 12, 1) and merged.categories == ["cs.CL"]


class _StructuredFake:
    """Stands in for a chat model: with_structured_output returns a runnable with a fixed result."""
    def __init__(self, result):
        self.result = result

    def with_structured_output(self, schema):
        def run(_):
            if isinstance(self.result, Exception):
                raise self.result
            return self.result
        return RunnableLambda(run)


def test_planner_extracts_and_falls_back():
    planner = QueryPlanner(_StructuredFake(QueryPlan(search_query="RAG evaluation", days_back=14)), ["cs.CL"])
    query, f = planner.plan("RAG evaluation papers from the last two weeks", today=date(2026, 12, 19))
    assert query == "RAG evaluation" and f.since == date(2026, 12, 5)

    broken = QueryPlanner(_StructuredFake(ValueError("bad json")), ["cs.CL"])
    assert broken.plan("anything") == ("anything", SearchFilter())