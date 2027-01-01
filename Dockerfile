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
# Hugging Face repos are mutable, so the download is pinned to a commit and every file is
# checked against its SHA-256 before it reaches the runtime stage. To change the model or
# revision, update RERANK_MODEL_REVISION and the checksums below together.
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ARG RERANK_MODEL_REVISION=a09144355adeed5f58c8ed011d209bf8ee5a1fec
RUN <<'EOF'
set -eu
# Fetch exactly the files fastembed loads, at the pinned commit, into the Hugging Face
# cache layout that fastembed reads at runtime.
snapshot=$(/opt/venv/bin/python - "$RERANK_MODEL" "$RERANK_MODEL_REVISION" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo, revision = sys.argv[1:]
path = Path(snapshot_download(
    repo,
    revision=revision,
    cache_dir="/opt/models",
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "preprocessor_config.json",
        "onnx/model.onnx",
    ],
))
# fastembed resolves the "main" ref offline; point it at the pinned commit
ref = path.parents[1] / "refs" / "main"
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(revision)
print(path)
PY
)
cd "$snapshot"
sha256sum --strict -c - <<'SUMS'
d827779a72d27ae68cf878a6fc2e954542663fe21ca515d9f4783fc96be2d37e  config.json
b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3  special_tokens_map.json
d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66  tokenizer.json
0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53  tokenizer_config.json
c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870  onnx/model.onnx
SUMS
# Load the model offline, as the runtime does, to prove it resolves to the pinned snapshot
HF_HUB_OFFLINE=1 /opt/venv/bin/python -c "import sys; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(sys.argv[1], cache_dir='/opt/models')" "$RERANK_MODEL"
chmod -R a+rX /opt/models
EOF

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
