# syntax=docker/dockerfile:1
FROM python:3.14-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /bin/uv

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# Bake the reranker model in, so the app never downloads it at runtime.
# Keep RERANK_MODEL in step with the RERANK_MODEL setting.
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN /opt/venv/bin/python -c "import sys; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(sys.argv[1], cache_dir='/opt/models')" "$RERANK_MODEL" \
    && chmod -R a+rX /opt/models

FROM python:3.14-slim AS runtime
WORKDIR /app

RUN groupadd --gid 1000 rioai \
    && useradd --uid 1000 --gid rioai --no-create-home rioai \
    && install -d -o rioai -g rioai /app/uploads

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models /opt/models
COPY app/ app/
COPY alembic/ alembic/
COPY alembic.ini ./

ENV PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RERANK_CACHE_DIR=/opt/models \
    HF_HUB_OFFLINE=1

USER rioai
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:8000' + os.getenv('API_PREFIX', '/api/v1') + '/health/live', timeout=3).close()"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
