"""Command line.

Data
    arxiv-rag fetch          download paper metadata from arXiv for a date range into data/papers.jsonl
    arxiv-rag update         fetch only what is new or revised since the last fetch
    arxiv-rag index          embed new and revised papaers into Chroma
    arxiv-rag stats          what is in the corpus and the collection
Use
    arxiv-rag search         show which papers the retiever finds (no LLm)
    arxiv-rag ask            answer a question with citations
    arxiv-rag serve          start the web API and UI
Evaluate
   arxiv-rag eval-make       generate syntetic test quesions
   arxiv-rag eval-review     print a random sample of them to check by hand
   arxiv-rag eval-retrieval  measure retrieva (Recall@k, MRR@10) for one setup
   arxiv-rag eval-answers    check answers: citations, abstentions
   arxiv-rag eval-report     print all logged results as a Markdown table

"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import date, timedelta

from arxiv_rag.config import PROJECT_ROOT, Settings
from arxiv_rag.filters import SearchFilter
from arxiv_rag.index import open_store, stored_versions, sync
from arxiv_rag.embeddings import make_embeddings
from arxiv_rag.papers import fetch, load, merge
from arxiv_rag.pipeline import DEFAULT_RERANKER, build
from arxiv_rag.rag import ask
from arxiv_rag.retrieval import MODES

DEFAULT_CATEGORIES = ["cs.CL", "cs.IR", "cs.LG", "cs.AI"]
UNANSWERABLE = PROJECT_ROOT / "evalsets" / "unanswerable.txt"


def _progress(label: str, every: int = 50):
    def report(done: int, total: int) -> None:
        if done % every == 0 or done == total:
            print(f"  {label} {done}/{total}", flush=True)
    return report


def _settings(args: argparse.Namespace, base: Settings) -> Settings:
    return base.with_overrides(embed_model=getattr(args, "embed_model", None),
                               retrieval_mode=getattr(args, "mode", None),)


def _filter(args: argparse.Namespace) -> SearchFilter:
    return SearchFilter(
        categories=args.category or [],
        since=date.fromisoformat(args.since) if args.since else None,
        until=date.fromisoformat(args.until) if args.until else None,
    )


def _setup_name(args: argparse.Namespace, settings: Settings) -> dict:
    return {"embed": settings.embed_model, "mode": settings.retrieval_mode,
            "multi_query": bool(getattr(args, "multi_query", False)),
            "rerank": getattr(args, "rerank", None) or "-"}


# --- data ---

def _report_merge(result, settings: Settings) -> None:
    print(f"Done: {len(result.added)} new, {len(result.updated)} revised, {result.unchanged} unchanged"
          + (f", {result.skipped_old} old revisions skipped" if result.skipped_old else "")
          + f". Total: {len(load(settings.papers_path))}. Run 'arxiv-rag index' to embed changes.")


def cmd_fetch(args: argparse.Namespace, settings: Settings) -> None:
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=args.days)
    until = date.fromisoformat(args.until) if args.until else date.today()
    print(f"Fetching {', '.join(args.categories)} from {since} to {until} (max {args.max_per_category} per category)...")
    result = merge(settings.papers_path, _fetch_counted(args.categories, since, until, args.max_per_category))
    _report_merge(result, settings)


def _fetch_counted(categories, since, until, max_per_category, date_field="submittedDate"):
    """Fetch category by category and report counts. A count equal to the limit means the
    newest papers filled it and the oldest days of the range are missing for that category."""
    for category in categories:
        n = 0
        for paper in fetch([category], since, until, max_per_category, date_field=date_field):
            n += 1
            yield paper
        warning = " <- hit the limit: older papers in the range are missing" if n >= max_per_category else ""
        print(f"  {category}: {n} papers{warning}", flush=True)


def cmd_update(args, settings: Settings) -> None:
    """Incremental update. submittedDate only sees first versions, so we query lastUpdatedDate:
    it returns new papers and new versions of papers we already have."""
    papers = load(settings.papers_path)
    if not papers:
        sys.exit("No papers yet. Run 'arxiv-rag fetch' first.")
    last = max(p.updated for p in papers.values())
    since = date.fromisoformat(last) - timedelta(days=1)
    oldest = min(p.published for p in papers.values())
    print(f"Updating {', '.join(args.categories)}: changes since {since} (corpus starts {oldest})...")
    result = merge(settings.papers_path,
                   _fetch_counted(args.categories, since, date.today(), args.max_per_category, "lastUpdatedDate"),
                   min_published=oldest)
    _report_merge(result, settings)


def cmd_index(args, settings: Settings) -> None:
    papers = list(load(settings.papers_path).values())
    if not papers:
        sys.exit("No papers yet. Run 'arxiv-rag fetch' first.")
    store = open_store(settings, make_embeddings(settings.embed_model, settings.ollama_url))
    print(f"Collection '{settings.collection_name}' (embedding model {settings.embed_model})")
    added, updated, unchanged = sync(store, papers, progress=_progress("embedded", every=640))
    print(f"Indexed {added} new and {updated} revised papers ({unchanged} unchanged).")


def cmd_stats(args, settings: Settings) -> None:
    papers = load(settings.papers_path)
    if not papers:
        sys.exit("No papers yet.")
    dates = sorted(p.published for p in papers.values())
    print(f"{len(papers)} papers, published {dates[0]} to {dates[-1]}")
    print("By primary category")
    for cat, n in Counter(p.primary_category for p in papers.values()).most_common(10):
        print(f" {cat:<10}  {n}")
    print("Revised (version > 1):", sum(1 for p in papers.values() if p.version_number > 1))
    store = open_store(settings, make_embeddings(settings.embed_model, settings.ollama_url))
    versions = stored_versions(store)
    stale = sum(1 for p in papers.values() if versions.get(p.id) != p.version)
    print(f"Collection '{settings.collection_name}':{len(versions)} documents, {stale} papers to (re)index")


# --- use ---

def cmd_search(args, settings: Settings) -> None:
    c = build(settings, with_llm=args.multi_query, rerank_model=args.rerank)
    retriever = c.retriever(k=args.k, multi_query=args.multi_query)
    flt = _filter(args)
    print(f"mode={retriever.mode}  filter: {flt.describe()}")
    for rank, d in enumerate(retriever.search(args.query, flt), start=1):
        m = d.metadata
        print(f"{rank:>2}. [{m['arxiv_id']}]  {m['published']}  {m['title']}")


def cmd_ask(args, settings: Settings) -> None:
    c = build(settings, rerank_model=args.rerank)
    chain = c.chain(k=args.k, multi_query=args.multi_query, auto_filter=not args.no_auto_filter)
    result = ask(chain, args.question, _filter(args))
    print(result.answer + "\n\nSources:")
    for s in result.sources:
        print(f"  {'*' if s.cited else ' '} [{s.arxiv_id}]  {s.published}  {s.title}\n  {s.url}")
    print("  (* = cited in the answer)")
    if result.invalid_citations:
        print(f"\nWarning: the answer cites papers that were not retrieved: {', '.join(result.invalid_citations)}")
    if args.json:
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


def cmd_serve(args, settings: Settings) -> None:
    import uvicorn

    uvicorn.run("arxiv_rag.api:app", host=args.host, port=args.port)


# --- evaluate ---

def cmd_eval_make(args, settings: Settings) -> None:
    from arxiv_rag.evaluation import make_questions, save_questions

    c = build(settings, with_store=False, with_bm25=False)
    path = settings.eval_dir / "questions.jsonl"
    if path.exists() and not args.force:
        sys.exit(f"{path} exists. Use --force to overwrite.")
    questions = make_questions(c.llm, list(c.papers.values()), args.n, seed=args.seed,
                               progress=_progress("generated", every=20))
    save_questions(path, questions)
    print(f"Saved {len(questions)} questions to {path} ({args.n - len(questions)} dropped for copying the title).")
    print("Next: arxiv-rag eval-review.")


def cmd_eval_review(args, settings: Settings) -> None:
    from arxiv_rag.evaluation import load_questions

    questions = load_questions(settings.eval_dir / "questions.jsonl")
    papers = load(settings.papers_path)
    for q in random.Random(args.seed).sample(questions, min(args.n, len(questions))):
        p = papers.get(q.gold_id)
        print(f"{q.qid}  {q.question}\n     gold: [{q.gold_id}]  {p.title if p else '?'}\n")


def cmd_eval_retrieval(args, settings: Settings) -> None:
    from arxiv_rag.evaluation import append_results, evaluate_retrieval, load_questions

    questions = load_questions(settings.eval_dir / "questions.jsonl")
    if not questions:
        sys.exit("No questions yet. Run 'arxiv-rag eval-make' first.")
    if args.limit:
        questions = questions[:args.limit]
    c = build(settings, with_llm=args.multi_query, rerank_model=args.rerank)
    run = evaluate_retrieval(c.retriever(multi_query=args.multi_query), questions,
                             progress=_progress("questions", every=50))
    config = _setup_name(args, settings) | {"n": len(questions)}
    metrics = run.metrics | {"sec/query": run.seconds_per_query}
    append_results(settings.eval_dir / "results.jsonl", "retrieval", config, metrics)
    misses_path = settings.eval_dir / f"misses__{settings.collection_name}__{settings.retrieval_mode}.json"
    misses_path.write_text(json.dumps({q: r for q, r in run.ranks.items() if r is None or r > 5}, indent=1))
    print(json.dumps(config | metrics, indent=2))
    print(f"Questions with the gold paper below rank 5: {misses_path}")


def cmd_eval_answers(args, settings: Settings) -> None:
    from arxiv_rag.evaluation import append_results, evaluate_answers, load_questions, load_unanswerable

    questions = load_questions(settings.eval_dir / "questions.jsonl")
    if not questions:
        sys.exit("No questions yet. Run 'arxiv-rag eval-make' first.")
    sample = random.Random(args.seed).sample(questions, min(args.n, len(questions)))
    c = build(settings, rerank_model=args.rerank)
    chain = c.chain(multi_query=args.multi_query, auto_filter=not args.no_auto_filter)
    metrics, rows = evaluate_answers(chain, sample, load_unanswerable(UNANSWERABLE), progress=_progress("answers", every=5))
    config = _setup_name(args, settings) | {"llm": settings.llm_model, "n": len(sample)}
    append_results(settings.eval_dir / "results.jsonl", "answers", config, metrics)
    out = settings.eval_dir / "answers_last_run.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps(config | metrics, indent=2))
    print(f"Every answer is saved in {out}")


def cmd_eval_report(args, settings: Settings) -> None:
    from arxiv_rag.evaluation import results_table

    path = settings.eval_dir / "results.jsonl"
    print("Retrieval\n\n" + results_table(path, "retrieval") + "\n\nAnswers\n\n" + results_table(path, "answers"))


# --- argument parsing ---

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="arxiv-rag", description="Question answering over recent arXiv papers")
    sub = parser.add_subparsers(dest="command", required=True)

    embed = argparse.ArgumentParser(add_help=False)
    embed.add_argument("--embed-model", help="Ollama embedding model (default from settings)")

    setup = argparse.ArgumentParser(add_help=False, parents=[embed])
    setup.add_argument("--mode", choices=MODES, help="vector, bm25 or hybrid(default from settings)")
    setup.add_argument("--multi-query", action="store_true", help="expand the query with LLM rephrasings")
    setup.add_argument("--rerank", nargs="?", const=DEFAULT_RERANKER, metavar="MODEL",
                       help=f"rerank with a cross-encoder (default {DEFAULT_RERANKER});")

    filters = argparse.ArgumentParser(add_help=False)
    filters.add_argument("--category", action="append", help="arXiv category, repeatable (e.g --category cs.CL)")
    filters.add_argument("--since", help="published on or after YYYY-MM-DD")
    filters.add_argument("--until", help="published on or before YYYY-MM-DD")

    p = sub.add_parser("fetch", help="Download paper metadata from arXiv")
    p.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p.add_argument("--days", type=int, default=30, help="How many days back (ignored if --since is given)")
    p.add_argument("--since", help="YYYY-MM-DD")
    p.add_argument("--until", help="YYYY-MM-DD (default: today)")
    p.add_argument("--max-per-category", type=int, default=2000)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("update", help="Fetch new papers and new versions since the last fetch")
    p.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p.add_argument("--max-per-category", type=int, default=2000)
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("index", help="Embed new papers and revised papers into Chroma", parents=[embed])
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("stats", help="Summarize the corpus and the collection", parents=[embed])
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("search", help="Show retrieved papers, without the LLM", parents=[setup, filters])
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="Answer a question with citations", parents=[setup, filters])
    p.add_argument("question")
    p.add_argument("-k", type=int)
    p.add_argument("--no-auto-filter", action="store_true", help="do not let the LLM extract filters from the question")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="Start the web API and UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval-make", help="Generate synthetic test questions with the LLM")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_eval_make)

    p = sub.add_parser("eval-review", help="Print a random sample of test questions to check by hand")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_eval_review)

    p = sub.add_parser("eval-retrieval", help="Recall@k and MRR@10 for one setup", parents=[setup])
    p.add_argument("--limit", type=int, help="only the first N questions (quick runs)")
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("eval-answers", help="Citation and abstention checks on generated answers", parents=[setup])
    p.add_argument("-n", type=int, default=30, help="answerable questions to sample")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-auto-filter", action="store_true")
    p.set_defaults(func=cmd_eval_answers)

    p = sub.add_parser("eval-report", help="All logged results as Markdown tables")
    p.set_defaults(func=cmd_eval_report)

    args = parser.parse_args(argv)
    args.func(args, _settings(args, Settings.from_env()))


if __name__ == "__main__":
    #main()
    main(["ask", "Agent papers in information retrieval from the last week?", "--multi-query", "--rerank"])
