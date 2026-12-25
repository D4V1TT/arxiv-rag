FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY evalsets ./evalsets
RUN uv sync --frozen --no-dev

ENV ARXIVRAG_DATA_DIR=/data \
    ARXIVRAG_OLLAMA_URL=http://host.docker.internal:11434
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "arxiv_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]