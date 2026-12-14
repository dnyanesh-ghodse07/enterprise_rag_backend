# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Cognix backend: a multi-tenant RAG API built with FastAPI, async SQLAlchemy (PostgreSQL), Qdrant, and OpenAI. Python 3.14 is pinned in `.python-version` and `pyproject.toml`; dependencies are locked in `uv.lock`. Run everything through `uv run --locked`.

## Commands

| Task | Command |
| --- | --- |
| Full local dev (env, deps, Postgres + Qdrant, migrations, reload server) | `make dev` |
| API only, with infrastructure already running | `make backend` |
| Start / stop infrastructure | `make db-up` / `make down` |
| Offline tests (no services needed) | `make test-unit` |
| Unit + integration tests (needs Postgres on `127.0.0.1:5434`) | `make test` |
| Lint / format / types | `make lint` / `make format` / `make type-check` |
| Apply migrations / roll back / new migration | `make db-migrate` / `make db-rollback` / `make db-revision MSG="..."` |

Run a single test (always set `APP_ENV=testing` so dotenv files are ignored):

```bash
APP_ENV=testing uv run --locked pytest tests/unit/test_retry.py::TestRetryPolicy::test_exponential_backoff_without_jitter
```

- `evaluation`-marked tests (`tests/evaluation/`) call real APIs and are excluded from `make test` and CI.
- Integration tests create a unique schema `cognix_test_<uuid>`, migrate it to head, and roll back each test inside a savepoint. Override the database with `TEST_DATABASE_URL`; the role needs permission to create schemas.
- CI (`.github/workflows/ci.yml`) runs `ruff check --select F app tests alembic`, `alembic upgrade head` on a clean database, then `pytest -m "not evaluation"` with coverage.
- `make dev` runs migrations with `-x local_only=true`, which refuses a non-loopback `DATABASE_URL`. For remote databases, use `make db-migrate`.

## Configuration

`app/config.py` picks a settings class from `APP_ENV` (`local`, `testing`, `development`, `staging`, `production`; legacy `ENVIRONMENT` is a fallback). Only `local` reads `.env.local` and `.env`. `get_settings()` is `lru_cache`d, and several modules (`app/main.py`, `job_queue.py`, `agent/executor.py`, middleware) call it at import time. **Set environment variables before importing `app`.** In tests, pass dependencies at the app, service, or worker boundary instead of patching settings after import.

Staging and production store rate-limit counters in PostgreSQL (`PostgresRateLimitStore`); other environments use in-memory counters. The daily per-IP query cap (`check_daily_query_ip_limit`, 15 per UTC day, shared by chat, agent, search, and query analysis) is off in `local` and on in deployed environments. Toggle it with `DAILY_QUERY_IP_LIMIT_ENABLED`.

## Architecture

Layering: `app/api/v1/*` (thin routes) → `app/services/*` (use-case orchestration) → `app/core/*` (adapters for DB, storage, Qdrant, LLM, processing, jobs). Pydantic contracts are in `app/schemas/`; ORM models are in `app/models/`. Keep use-case decisions in services and infrastructure code behind the adapter boundary.

**Multi-tenancy.** Every user belongs to a tenant. Queries filter by `tenant_id`, and `QdrantService.search` always applies a tenant filter. Preserve this in any new query or vector operation. Auth is JWT (`app/api/deps.py: get_current_user`, `require_role`). Access tokens are bound to a refresh-token session, so logout and password changes revoke them immediately.

**App lifecycle (`app/main.py`).** `create_app()` assembles the middleware stack (CORS → API errors → rate limit → upload size limit) and mounts `api_router` under `settings.api_prefix` (`/api/v1`). The lifespan initializes the Qdrant collection, starts the in-process `JobQueue` worker, and runs the rate-limit pruning task.

**Document ingestion** spans several packages:
1. Upload goes through `DocumentService` and `app/core/storage` (`local` or `s3`, chosen by `STORAGE_BACKEND`). Documents are versioned (`document_version`).
2. `POST /jobs` → `PipelineService.start_processing` inserts a `Job` row. Jobs are durable in PostgreSQL.
3. `app/core/pipeline/job_queue.py` polls for jobs, claims one with a lease, reclaims expired leases, and retries within the configured limit (`retry.py`; `PermanentError` skips retries). It calls `PipelineExecutor`.
4. `PipelineExecutor` locks the active document version (`lock_active_document`) and runs `ChunkEmbeddingService`. That service uses `core/processing` (extractors factory → `ChunkingEngine`) to persist `DocumentChunk` rows, then embeds them and upserts to Qdrant. Each chunk's Qdrant point ID equals its PostgreSQL chunk UUID. Stage names and progress percentages are in `core/pipeline/stages.py`.

`ProcessingService` / `ProcessingPipeline.process` is an older inline (synchronous) path. When changing ingestion, prefer one service entry point and explicit stage ownership.

**RAG chat (`app/services/rag_service.py`).** `QueryRouter.plan` (`core/query_intelligence/router.py`) classifies the query (`classifier.py`) and builds a `QueryPlan`:
- Conversational queries get a direct reply without retrieval.
- Factual, analytical, comparison, and summarization queries vary rewriting (`rewriter.py`, which uses conversation history), multi-query expansion, HyDE, top-k, and contextual compression (`compressor.py`).

`RAGService` then retrieves from Qdrant, builds prompts with `core/llm/prompt_builder.py`, and calls `OpenAIClient`. Responses come back whole (`ask`) or streamed (`ask_stream`). Conversation and message history persist through `ConversationService`.

**Agent (`app/core/agent/`).** `AgentExecutor` runs a ReAct tool-calling loop against OpenAI. It uses a `ToolRegistry` (`registry.py`, `builtin_tools.py`) and enforces `AgentGuardrails` limits on steps and cost. `run_stream` supports streaming.

**Errors.** Raise domain exceptions from `app/core/exceptions.py`. `app/api/errors.py` maps them to `{"error": {"code", "message", "details"}}` with a stable `code`. Rate-limit responses include `Retry-After`. Streams that fail after their headers are sent end with a `type: "error"` event carrying the same object.

## Testing notes

- `tests/conftest.py` provides `db_session` (savepoint-rolled-back), `client` (an `httpx.AsyncClient` over `create_app()` with `get_session` overridden), auth fixtures, and a mocked OpenAI client. Factories are in `tests/factories.py`.
- `pytest.ini` sets `asyncio_mode = auto`, so async tests need no decorator.
