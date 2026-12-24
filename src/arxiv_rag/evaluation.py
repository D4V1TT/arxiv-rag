"""Evaluation: a synthetic question set, retrieval metrics and answer checks.

Retrieval set (synthetic). We sample papers and a local LLM writes one question per abstract
that the abstract answers. The paper it came from is the "gold" answer.

- One golf paper per question. Another paper may answer it just as well and is still counted
  as a miss, so absolute scores are pessimistic. Comparisons between setups stay fair, because
  every setup is judged against same gold.
- Questions are written from the abstract, so they tend to reuse its words, which favors
  keyword search (BM25). We tell the LLM to paraphrase and drop questions that copy the title.

Answer checks are deterministic: citation validity, whether the gold paper is
cited, and whether the system abstains on questions the corpus cannot answer.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from arxiv_rag.papers import Paper
from arxiv_rag.rag import ask
from arxiv_rag.retrieval import ArxivRetriever, tokenize


class EvalQuestion(BaseModel):
    qid: str
    question: str
    gold_id: str


QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You write test questions for a search engine over AI research papers.
Given one paper, write ONE question that this paper answers, as a researcher who does not know
the paper would type it.


EXAMPLE:
- title: FoRSE: Foreground-Duided Residual Spatiotemporal Enhancement for Mitigating Temporal Hallucinations in Video-LLMs
- distinctive terms: FoRSE, Video-LLMs
- bad question: How does FoRSE imporve temporal understanding in Video-LLMs without training changes? 
- good question: How can video language models be stopped from describing events in the wrong order, without retraining them?

Rules:
- Ask about the problem, method or finding, in your own words.
- Do NOT name the paper, its model or its authors.
- One sentence, under 25 words. Output only the good question.
- Identify a 2-3 distinctive terms and never use them in question.
"""),
    ("human", "TITLE: {title}\n\nABSTRACT: {abstract}"),
])


def title_overlap(question: str, title: str) -> float:
    """Share of the title's words that reappear in the question (0 = none, 1=all)."""
    title_words = set(tokenize(title))
    return len(title_words & set(tokenize(question))) / len(title_words) if title_words else 0.0


def make_questions(llm: BaseChatModel, papers: list[Paper], n: int, seed: int = 37,
                   max_overlap: float = 0.6, progress: Callable[[int, int], None] | None = None) -> list[EvalQuestion]:
    chain = QUESTION_PROMPT | llm | StrOutputParser()
    sample = random.Random(seed).sample(papers, min(n, len(papers)))
    questions = []
    for i, paper in enumerate(sample, start=1):
        text = chain.invoke({"title": paper.title, "abstract": paper.abstract}).strip().strip('"')
        if text and title_overlap(text, paper.title) <= max_overlap:
            questions.append(EvalQuestion(qid=f"{i:04d}", question=text, gold_id=paper.id))
        if progress:
            progress(i, len(sample))
    return questions


def save_questions(path: Path, questions: Iterable[EvalQuestion]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(q.model_dump_json() + "\n" for q in questions), encoding="utf-8")


def load_questions(path: Path) -> list[EvalQuestion]:
    if not path.exists():
        return []
    return [EvalQuestion.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- Retrieval metrics ---

def rank_of(gold_id: str, ranked_ids: list[str]) -> int | None:
    """1-based position of the gold paper, or None if it was not retrieved."""
    return ranked_ids.index(gold_id) + 1 if gold_id in gold_id in ranked_ids else None


def retrieval_metrics(ranks: list[int | None], ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Recall@k: share of questions whose gold paper is in the top k.
    MRR@10: mean of 1/rank (0 when the gold paper is not in the top 10)."""
    n = len(ranks)
    metrics = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    metrics["mrr@10"] = sum(1 / r for r in ranks if r is not None and r <= 10) / n
    return {name: round(value, 4) for name, value in metrics.items()}


@dataclass
class RetrievalRun:
    metrics: dict[str, float]
    ranks: dict[str, int | None]
    seconds_per_query: float


def evaluate_retrieval(retriever: ArxivRetriever, questions: list[EvalQuestion],
                       progress: Callable[[int, int], None] | None = None) -> RetrievalRun:
    ranks: dict[str, int | None] = {}
    start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        docs = retriever.search(q.question, k=10)
        ranks[q.qid] = rank_of(q.gold_id, [d.metadata["arxiv_id"] for d in docs])
        if progress:
            progress(i, len(questions))
    elapsed = time.perf_counter() - start
    return  RetrievalRun(retrieval_metrics(list(ranks.values())), ranks, round(elapsed / max(len(questions), 1), 3))


# --- Answer checks ---

def load_unanswerable(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def evaluate_answers(chain: Runnable, answerable: list[EvalQuestion], unanswerable: list[str],
                     progress: Callable[[int, int], None] | None = None) -> tuple[dict[str, float], list[dict]]:
    """Deterministic checks.

    On answerable questions:
      answered            the system did not abstain
      gold_cited          the paper the question was written from is cited
      citations_valid     every cited ID was among the retrieved papers
      false_abstention    abstained although the gold paper was retrieved
    On unanswerable questions:
      abstained           the system said the papers do not answer it
    """
    rows: list[dict] = []
    total = len(answerable) + len(unanswerable)
    done = 0
    for q in answerable:
        a = ask(chain, q.question)
        cited = {s.arxiv_id for s in a.sources if s.cited}
        retrieved = {s.arxiv_id for s in a.sources}
        rows.append({"qid": q.qid, "kind": "answerable", "question": q.question, "gold": q.gold_id,
                     "answered": not a.abstained, "gold_retrieved": q.gold_id in retrieved,
                     "gold_cited": q.gold_id in cited, "citations_valid": not a.invalid_citations,
                     "answer": a.answer})
        done += 1
        if progress:
            progress(done, total)
    for text in unanswerable:
        a = ask(chain, text)
        rows.append({"kind": "unanswerable", "question": text, "abstained": a.abstained,
                     "citations_valid": not a.invalid_citations, "answer": a.answer})
        done += 1
        if progress:
            progress(done, total)

    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]

    def share(items: list[dict], key: str) -> float:
        return round(sum(1 for r in items if r[key]) / len(items), 4) if items else 0.0

    metrics = {
        "answered": share(ans, "answered"),
        "gold_retrieved": share(ans, "gold_retrieved"),
        "gold_cited": share(ans, "gold_cited"),
        "citations_valid": share(rows, "citations_valid"),
        "false_abstention": round(sum(1 for r in ans if r["gold_retrieved"] and not r["answered"]) / len(ans), 4) if ans else 0.0,
        "abstained_unanswerable": share(una, "abstained"),
    }

    return metrics, rows


# --- Results log ---

def append_results(path: Path, kind: str, config: dict, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "kind": kind, "config": config, "metrics": metrics}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def results_table(path: Path, kind: str = "retrieval") -> str:
    """Markdown table of all logged runs of one kind."""
    if not path.exists():
        return "(no results yet)"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["kind"] == kind]
    if not rows:
        return "(no results yet)"
    config_keys = list(dict.fromkeys(k for r in rows for k in r["config"]))
    metric_keys = list(dict.fromkeys(k for r in rows for k in r["metrics"]))
    lines = ["| " + " | ".join(config_keys + metric_keys) + " |",
             "|" + "---|" * (len(config_keys) + len(metric_keys))]
    for r in rows:
        cells = [str(r["config"].get(k, "")) for k in config_keys]
        cells += [f"{r['metrics'][k]:.3f}" if isinstance(r["metrics"].get(k), float) else str(r["metrics"].get(k, ""))
                  for k in metric_keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)