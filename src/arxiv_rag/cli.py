"""Command line.

    arxiv-rag fetch     download paper metadata from arXiv into data/papers.jsonl
    arxiv-rag index     embed new papaers into Chroma
    arxiv-rag search    show which papers the retiever finds
    arxiv-rag ask       answer a question with citations
    arxiv-rag stats     what is in the collection
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, timedelta

from arxiv_rag.config import Settings
from arxiv_rag.embeddings import make_embeddings
from arxiv_rag.index import index_papers, open_store
from arxiv_rag.papers import fetch, load, save_new
from arxiv_rag.rag import ask, build_chain, make_llm

DEFAULT_CATEGORIES = ["cs.CL", "cs.IR", "cs.LG", "cs.AI"]


def _store(settings: Settings):
    return open_store(settings, make_embeddings(settings.embed_model, settings.ollama_url))


def cmd_fetch(args: argparse.Namespace, settings: Settings) -> None:
    since = date.fromisoformat(args.since) if args.since else date.today() - timedelta(days=args.days)
    until = date.fromisoformat(args.until) if args.until else date.today()
    print(f"Fetching {', '.join(args.categories)} from {since} to {until} (max {args.max_per_category} per category)...")
    seen = 0

    def counted(papers):
        nonlocal seen
        for p in papers:
            seen += 1
            if seen % 500 == 0:
                print(f"  {seen} papers received", flush=True)
            yield p

    added, skipped = save_new(settings.papers_path, counted(fetch(args.categories, since, until, args.max_per_category)))
    print(f"Done: {added} new papers saved, {skipped} already stored or cross-listed. Total: {len(load(settings.papers_path))}.")


def cmd_index(args, settings: Settings) -> None:
    papers = list(load(settings.papers_path).values())
    if not papers:
        sys.exit("No papers yet. Run 'arxiv-rag fetch' first.")
    store = _store(settings)
    added, skipped = index_papers(store, papers, progress=lambda done, total: print(f" embedded {done}/{total}", flush=True))
    print(f"Indexed {added} new papers ({skipped} were already in the collection).")



def cmd_search(args, settings: Settings) -> None:
    store = _store(settings)
    for doc, score in store.similarity_search_with_relevance_scores(args.query, k=args.k):
        m = doc.metadata
        print(f"{score:.3f}  [{m['arxiv_id']}]  {m['published']}  {m['title']}")


def cmd_ask(args, settings: Settings) -> None:
    store = _store(settings)
    chain = build_chain(store.as_retriever(search_kwargs={"k": args.k or settings.top_k}), make_llm(settings))
    result = ask(chain, args.question)
    print(result.answer + "\n\nSources:")
    for s in result.sources:
        print(f"  {'*' if s.cited else ' '} [{s.arxiv_id}]  {s.published}  {s.title}\n  {s.url}")
    print("  (* = cited in the answer)")
    if result.invalid_citations:
        print(f"\nWarning: the answer cites papers that were not retrieved: {', '.join(result.invalid_citations)}")
    if args.json:
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


def cmd_stats(args, settings: Settings) -> None:
    papers = load(settings.papers_path)
    if not papers:
        sys.exit("No papers yet.")
    dates = sorted(p.published for p in papers.values())
    print(f"{len(papers)} papers, published {dates[0]} to {dates[-1]}")
    print("By primary category")
    for cat, n in Counter(p.primary_category for p in papers.values()).most_common(12):
        print(f" {cat:<10}  {n}")
    store = _store(settings)
    print(f"Chroma collection '{settings.collection}':{len(store.get(include=[])['ids'])} documents")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="arxiv-rag", description="Question answering over recent arXiv papers")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="Download paper metadata from arXiv")
    p.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p.add_argument("--days", type=int, default=60, help="How many days back (ignored if --since is given)")
    p.add_argument("--since", help="YYYY-MM-DD")
    p.add_argument("--until", help="YYYY-MM-DD (default: today)")
    p.add_argument("--max-per-category", type=int, default=2000)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("index", help="Embed new papers into Chroma")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="Show retrieved papers and scores, without the LLM")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="Answer a question with citations")
    p.add_argument("question")
    p.add_argument("-k", type=int)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("stats", help="Summarize the collection")
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    args.func(args, Settings.from_env())


if __name__ == "__main__":
    main()
