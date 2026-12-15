# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Rio AI is a multi-tenant RAG backend: FastAPI, async SQLAlchemy on PostgreSQL, Qdrant for vectors, OpenAI for embeddings and chat. Code identifiers use `RioAI`/`rioai`. The local database, Docker volumes and Qdrant collection keep the former name, `cognix`, because they hold existing data. `README.md` covers configuration and deployment in detail, and `RUN_RIOAI.md` covers running with the frontend (a sibling `../frontend` directory).

## Commands

Python 3.14 and dependencies are managed by `uv`; run tools through `uv run --locked`.

```bash
make dev                              # install, start Postgres + Qdrant, migrate, run API with reload on :8000
make backend                          # API only, infrastructure already running
make db-up / make down                # start / stop infrastructure (volumes kept)
make test-unit                        # everything except tests/integration; no services needed
make test                             # adds integration tests; needs Postgres (make db-up)
make db-migrate                       # apply migrations to the configured database (may be remote)
make db-revision MSG="add x"          # autogenerate a migration

# Single test
APP_ENV=testing uv run --locked pytest tests/unit/test_retry.py::TestRetryPolicy -v

# The lint check CI enforces
uv run --locked ruff check --select F app tests alembic
```

`make clean` and `make reset` delete the local database and vector volumes.

`make lint` (full ruff rules) and `make type-check` (mypy) report many existing errors and are not run in CI. Compare against the baseline rather than expecting a clean run. CI also applies all migrations to an empty database.

## Architecture

Requests flow `app/api/v1/*` (routes) → `app/services/*` (business logic, takes an `AsyncSession`) → `app/core/*` (infrastructure and algorithms). `get_session` never commits, so services commit explicitly.

### Tenant isolation

Every tenant-owned row carries `tenant_id`, and there is no row-level security, so each query must filter on it. Take `tenant_id` from the authenticated user, never from the request body. Routes authenticate with the `CurrentUser`, `EditorUser` and `AdminUser` aliases in `app/api/deps.py`. `QdrantService.search` requires a tenant ID, and agent tools are closures bound to one in `create_tool_registry`.

### Document ingestion

Uploading only stores the file and creates `Document` and `DocumentVersion` rows. Processing starts separately through the jobs API (`PipelineService.start_processing`), which inserts a `Job` row.

`JobQueue` (`app/core/pipeline/job_queue.py`) runs worker tasks inside the API process, started from the app lifespan. PostgreSQL is the queue; there is no Redis or Celery:

- Workers claim rows with `FOR UPDATE SKIP LOCKED` and hold a lease identified by `claim_id`. Expired leases are reclaimed, which is how jobs survive restarts.
- Every job update from a worker filters on `_active_claim`, so a cancelled or reclaimed job cannot be overwritten by its old worker.
- Raise `PermanentError` for failures that should not be retried. Any other exception retries with exponential backoff.

The job runs `PipelineExecutor` → `ChunkEmbeddingService.process_and_index` → `ProcessingPipeline.extract_chunks`, holding a row lock on the document. Chunks and job completion commit in one transaction. `POST /documents/{id}/process` is a separate synchronous path that extracts and chunks without embedding.

### PostgreSQL is authoritative over Qdrant

Qdrant can hold stale points: old versions, soft-deleted documents, or points from jobs that never committed. `SearchService.vector_search` therefore over-fetches from Qdrant and keeps only hits matching an active document, its `current_version`, and an existing `DocumentChunk`. Query vectors through `SearchService`, not `QdrantService` directly. Point IDs equal `DocumentChunk` IDs.

### Chat and agent

`RAGService` (`/chat/ask`) asks `QueryRouter` for a `QueryPlan`. A rule-based classifier picks the query type, which decides whether to use multi-query, HyDE or compression, plus chunk count and temperature. `ask` and `ask_stream` implement the same flow separately, so change both.

`AgentService` (`/agent`) runs a ReAct tool loop in `AgentExecutor`, bounded by `AgentGuardrails`. It also has separate `run` and `run_stream` paths. Add tools in `app/core/agent/builtin_tools.py`.

Both stream Server-Sent Events as `data: {"type": ...}`. Wrap streams in `stream_with_errors` so failures after the headers are sent still produce an `error` event.

### Errors and rate limits

Every failure uses the envelope `{"error": {"code", "message", "details"}}`, built in `app/api/errors.py`. Raise a `RioAIError` subclass from `app/core/exceptions.py` in services. Clients rely on `error.code` being stable.

Rate limits apply per IP (middleware), per tenant (the `limit_*` dependencies in `deps.py`), and per IP per day for queries. Counters live in PostgreSQL in staging and production, and in memory elsewhere.

### Settings

`get_settings()` is cached, and many modules read it at import time, so environment changes need a restart. `APP_ENV` selects the settings class. Only `local` reads dotenv files, with `.env.local` overriding `.env`. Staging and production refuse to start with missing or default credentials. The debug flag is `RIOAI_DEBUG`, not `DEBUG`.

### Database models

Import new models in `app/models/__init__.py` so Alembic autogenerate sees them. Primary keys are UUIDv7 from `BaseModel`.

## Tests

- Integration tests use PostgreSQL, not SQLite. The suite creates a temporary schema by running the Alembic migrations, so a model change without a migration fails there. Set `TEST_DATABASE_URL` to use a database other than the Compose one.
- The `db_session` fixture rolls back each test, including commits made by API handlers.
- The `client` fixture does not run the app lifespan, so no job workers or Qdrant setup run during API tests.
- Async tests need no marker (`asyncio_mode = auto`).
- The `evaluation`-marked quality tests in `tests/evaluation/test_retrieval.py` assert hardcoded placeholder values. They do not measure retrieval quality.
