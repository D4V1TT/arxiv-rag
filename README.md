# arxiv-rag

Ask questions about recent AI research and get answers that cite real arXiv papers.

arxiv-rag searches the abstracts of 7,884 papers, writes a short answer with a local LLM, and
checks that every cited paper was actually retrieved. If the papers don't contain the answer, it
says so instead of guessing.

Everything can run on one laptop: embeddings and the LLM through [Ollama](https://ollama.com),
vectors in [Chroma](https://www.trychroma.com), and the pipeline in LangChain (LCEL).

**Example** (answer shortened):

```
$ uv run arxiv-rag ask "How does the size of the sliding window affect key-value retrieval in language models like Mistral 7B?"

The paper [arXiv:2611.37273] discusses the impact of a sliding window on key-value (KV) retrieval
in language models like Mistral 7B. [...] The study found that when the key is placed 3,600 to
4,600 tokens from the end of the prompt, Mistral retrieves it in all 72 trials where it lies
within 4,089 tokens but fails to retrieve it in any of the 62 trials where it is 4,098 or more
tokens away.
```

## Results at a glance

| What | Result |
|---|---|
| Right paper ranked first (hybrid search, 143 questions) | 93.7% |
| Right paper in the top 10 | 98.6% |
| Citations that point to a retrieved paper | 100% |
| Unanswerable questions refused | 12 of 12 |
| Answers with a clear factual error, found by reading them | 3 of 29 |

The last row matters most: valid citations did not guarantee correct answers.
See [Evaluation](#evaluation) for the method and its limits.

## How it works

```mermaid
flowchart LR
    A[arXiv API] -->|fetch, update| B[(papers.jsonl)]
    B -->|index| C[(Chroma)]
    B --> D[BM25 index]
    Q[Question] --> P[LLM: search text + filters]
    P --> C
    P --> D
    C --> R[Rank fusion]
    D --> R
    R -->|top 6 papers| L[LLM answer]
    L --> V[Citation check]
```

1. **Collect.** `fetch` downloads titles, abstracts, authors, categories and dates from the arXiv
   API. `update` later adds new papers and new versions of stored ones.
2. **Search.** Vector search finds papers by meaning, and BM25 finds exact terms such as model or
   dataset names. Reciprocal Rank Fusion merges the two rankings.
3. **Filter.** Category and date filters come from command options, or from the question itself
   ("agent papers from the last week").
4. **Answer.** The LLM answers from the top papers only, citing them as `[arXiv:ID]`.
5. **Check.** The code flags any citation that was not among the retrieved papers.

## Quickstart

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Ollama. I run it on Windows with an
RTX 4060 laptop GPU (8 GB).

```bash
git clone https://github.com/D4V1TT/arxiv-rag.git
cd arxiv-rag
uv sync
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct

uv run arxiv-rag fetch --days 30     # several minutes: arXiv allows one request every 3 seconds
uv run arxiv-rag index               # embed the papers into Chroma
uv run arxiv-rag ask "What are recent approaches to evaluating RAG systems?"
```

For the web UI, run `uv run arxiv-rag serve` and open http://127.0.0.1:8000. The API docs are at
`/docs`.

Settings are optional. To change them, copy `env.example` to `.env`. Any OpenAI-compatible API can
replace the local LLM.

## Commands

| Command | What it does |
|---|---|
| `fetch` | Download papers for a date range (`--days`, `--since`, `--until`, `--categories`) |
| `update` | Fetch papers that are new or revised since the last fetch |
| `index` | Embed new and revised papers (`--embed-model` selects the model) |
| `stats` | Show what is stored and how many papers still need indexing |
| `search` | List matching papers without writing an answer |
| `ask` | Answer a question with citations |
| `serve` | Start the API and web UI |
| `eval-make`, `eval-review` | Generate test questions, then print a sample to check by hand |
| `eval-retrieval`, `eval-answers` | Measure search and answers |
| `eval-report` | Print all logged results as tables |

`search` and `ask` accept `--category`, `--since`, `--until` and `--mode vector|bm25|hybrid`.
Reranking (`--rerank`) needs an extra install: `uv sync --extra rerank`.

## Evaluation

**Test questions.** I sampled 200 papers, and the local LLM wrote one question per abstract without
naming the paper. Questions that repeated too much of the title were dropped automatically, which
left 143. I checked random samples by hand. The paper a question was written from counts as its only
correct result.

### Search

| Embeddings | Search | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Sec/query |
|---|---|---|---|---|---|---|
| none | BM25 | **0.944** | **0.979** | **0.986** | **0.960** | 0.001 |
| nomic-embed-text | vector | 0.888 | 0.958 | 0.958 | 0.913 | 0.14 |
| nomic-embed-text | hybrid (default) | 0.937 | 0.972 | **0.986** | 0.953 | 0.12 |
| nomic-embed-text | hybrid + multi-query | 0.888 | 0.972 | **0.986** | 0.924 | 1.52 |
| nomic-embed-text | hybrid + reranker | 0.937 | 0.972 | **0.986** | 0.957 | 11.54 |
| mxbai-embed-large | vector | 0.881 | 0.972 | 0.979 | 0.924 | 0.13 |
| mxbai-embed-large | hybrid | 0.930 | **0.979** | **0.986** | 0.955 | 0.15 |

One question is worth 0.007, so I treat differences below about 0.02 as ties.

### Answers

Tested with qwen2.5 7B on 30 of the questions, plus 12 that the papers cannot answer.

| Check | Result |
|---|---|
| Answered, citing the correct paper | 29 of 30 |
| Refused although the correct paper was retrieved | 0 of 30 |
| Citations valid | 100% |
| Unanswerable questions refused | 12 of 12 |

These checks are plain code, with no LLM judge. In my previous project,
[secdocs-rag](https://github.com/D4V1TT/secdocs-rag), a check by hand showed that the LLM judge was
wrong in both directions.

### What I found

- **Valid citations don't guarantee correct answers.** Comparing the 29 answers with their abstracts
  showed 3 clear errors. One answer said that formal queries score better than natural-language ones,
  but the abstract reports no scores per query type.
- **BM25 and hybrid search tied, and the test favours BM25.** On average, 76% of a question's words
  also appear in its paper. I kept hybrid as the default because real users won't reuse a paper's
  wording that closely.
- **Hybrid covers the gaps in vector search.** Vector search with nomic missed three papers that BM25
  ranked first. Hybrid returned all three in the top 10.
- **Multi-query made results worse.** With rephrasings from a 7B model, 7 fewer questions had the
  right paper in first place.
- **Reranking wasn't worth the wait.** It put no more papers in first place and took about 94 times
  longer per query.
- **A 7B model can't compare dates reliably.** While testing, it refused papers from the last week,
  claiming they were too old. Date filters are applied in code, before the model sees any papers.

### Limitations

- Questions are synthetic, and only one paper counts as correct even when another answers equally well.
- 30 answers is a small sample.
- Only abstracts are indexed, so details from the full papers can't be answered.
- The LLM sometimes adds a category or date filter that the question didn't ask for, which can hide
  relevant papers. `ask --no-auto-filter` turns this off.

## Design decisions

- **The JSONL file is the source of truth.** Chroma can be rebuilt from it at any time, for example
  with another embedding model, without calling arXiv again.
- **One Chroma collection per embedding model.** Vectors from different models can't be compared.
- **Task prefixes for embeddings.** nomic-embed-text expects a prefix on both documents and queries,
  and mxbai-embed-large expects one on queries. LangChain's `OllamaEmbeddings` adds neither, so a
  small wrapper does.
- **The LLM proposes filters, the code validates them.** Unknown categories and invalid dates are
  dropped, and command options always win.
- **Refusals use a fixed sentence**, so they can be counted with a string check.
- **No `langchain-community` or `langchain-classic`.** The first is archived and the second holds
  legacy chains. Keyword search, rank fusion and filter extraction are written directly.

## Docker

Ollama stays on the host, where it can use the GPU. Run `fetch` and `index` first, then:

```bash
docker compose up --build      # http://localhost:8000
```

Stop the container before you index again, because two processes must not write to embedded Chroma at
the same time.

## Tests

```bash
uv run pytest
```

The tests run offline, with fake embeddings and a fake LLM.

## Project structure

```
src/arxiv_rag/
  papers.py       arXiv client and JSONL storage
  embeddings.py   task prefixes
  index.py        Chroma collection
  filters.py      category and date filters
  retrieval.py    BM25, rank fusion, multi-query, reranker
  rag.py          prompt, answer chain, citation check
  evaluation.py   test questions and metrics
  pipeline.py     builds the components from settings
  config.py       settings
  api.py          web API (UI in static/index.html)
  cli.py          command line
evalsets/         questions the papers cannot answer
tests/
```

## Next steps

- Read full papers on demand: find them by abstract, then search inside only the top few PDFs.
- Add an agent that decides when and how often to search, and compare it with this fixed pipeline on
  the same questions.

## License

[MIT](LICENSE)