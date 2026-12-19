"""Metadata filters: by category and publication date.

Two ways to get a filter:

1. Explicitely, from CLI flags or API fields (--category cs.CL --since 2026-12-01).
2. From the question itself: "RAG papers from last two weeks" -> topic "RAG",
   since = today - 14 days. An LLM fills a small Pydantic model (structured output) and the
   code calidates it. This is the idea behind LangChain;s SelfQueryRetriever, written by hand
   because that class lives in the legacy langchain-classic package.

The LLM never writes the Chroma filter itself. It only proposes values, the code cheks them
and builds the filter. A bad LLM answer can make the filter
weaker, but never invalid.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from arxiv_rag.papers import Paper

CATEGORY_NAMES = {
    "cs.CL": "Computation and Language (NLP, language models)",
    "cs.IR": "Information Retrieval (search, recommender systems)",
    "cs.LG": "Machine Learning",
    "cs.AI": "Artificial Intelligence (agents, reasoning, planning)",
    "cs.CV": "Computer Vision",
    "cs.RO": "Robotics",
    "cs.CR": "Cryptography and Security",
    "stat.ML": "Machine Learning (statistics)",
}


class SearchFilter(BaseModel):
    categories: list[str] = Field(default_factory=list)
    since: date | None = None
    until: date | None = None

    def is_empty(self) -> bool:
        return not (self.categories or self.since or self.until)

    def merged_with(self, fallback: "SearchFilter") -> "SearchFilter":
        """Fields set here win, empty fields are taken from fallback."""
        return SearchFilter(
            categories=self.categories or fallback.categories,
            since=self.since or fallback.since,
            until=self.until or fallback.until,
        )

    def to_chroma_where(self) -> dict[str, Any] | None:
        """Chroma filter syntax. Several conditions must be wrapped in $and."""
        conditions: list[dict[str, Any]] = []
        if self.categories:
            cats = [{"categories": {"$contains": c}} for c in self.categories]
            conditions.append(cats[0] if len(cats) == 1 else {"$or": cats})
        if self.since:
            conditions.append({"published_int": {"$gte": int(self.since.strftime("%Y%m%d"))}})
        if self.until:
            conditions.append({"published_int": {"$lte": int(self.until.strftime("%Y%m%d"))}})
        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    def matches(self, paper: Paper) -> bool:
        """The same filter in plain Python, for the BM25 retriever."""
        if self.categories and not set(self.categories) & set(paper.categories):
            return False
        if self.since and paper.published < self.since.isoformat():
            return False
        if self.until and paper.published > self.until.isoformat():
            return False
        return True

    def describe(self) -> str:
        parts = []
        if self.categories:
            parts.append("categories " + " or ".join(self.categories))
        if self.since:
            parts.append(f"from {self.since}")
        if self.until:
            parts.append(f"until {self.until}")
        return ", ".join(parts) or "none"


# --- LLM extraction ("self-query") ---

class QueryPlan(BaseModel):
    """What the LLM fills in. Every field is optional except the search text."""
    search_query: str = Field(description="The research topic to search for, without dates, time words or field names.")
    categories: list[str] = Field(default_factory=list, description="arXiv categories, Only if the user explicitly names a field.")
    days_back: int | None = Field(default=None, description="For relative time: 'last week' = 7, 'past month' = 30.")
    since: str | None = Field(default=None, description="Start date YYYY-MM-DD, only for explicit dates.")
    until: str | None = Field(default=None, description="End date YYYY-MM-DD, only for explicit dates.")


PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You turn a question about AI research papers into a search plan.
Today is {today}.

- search_query: the topic only. Remove time words ('recent', 'last week', 'in December') and field names.
- categories: set ONLY when the user explicitly names a field, like 'NLP papers' or 'computer vision work'.
  Allowed values: {categories}
  a topic like 'RAG' or 'agents' is NOT a field: leave categories empty.
- days_back: for relative time like 'last week' (7) or 'past month' (30).
- since/ until: for explicit dates or months, as YYYY-MM-DD.
- If the question has no time or field constraint, leave those fields empty."""),
    ("human", "{question}")
])


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def plan_to_filter(plan: QueryPlan, today: date, allowed: list[str]) -> SearchFilter:
    """Validate the LLM's proposal. Unknown categories and broken dates are dropped."""
    since = _parse_date(plan.since)
    if plan.days_back and plan.days_back > 0 and not since:
        since = today - timedelta(days=plan.days_back)
    until = _parse_date(plan.until)
    if since and until and since > until:
        since, until = until, since
    return SearchFilter(categories=[c for c in plan.categories if c in allowed], since=since, until=until)


class QueryPlanner:
    def __init__(self, llm: BaseChatModel, allowed_categories: list[str] | None = None) -> None:
        self.allowed = allowed_categories or list(CATEGORY_NAMES)
        self.chain = PLANNER_PROMPT | llm.with_structured_output(QueryPlan)

    def plan(self, question: str, today: date | None = None) -> tuple[str, SearchFilter]:
        """Returns (search text, filter). On any LLm failure: the question as-is, no filter."""
        today = today or date.today()
        categories = ", ".join(f"{c} ({CATEGORY_NAMES.get(c, c)})" for c in self.allowed)
        try:
            plan = self.chain.invoke({"question": question, "today": today.isoformat(), "categories": categories})
        except Exception:
            return question, SearchFilter()
        if not isinstance(plan, QueryPlan) or not plan.search_query.strip():
            return question, SearchFilter()
        return plan.search_query.strip(), plan_to_filter(plan, today, self.allowed)