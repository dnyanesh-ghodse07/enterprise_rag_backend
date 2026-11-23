# Cognix Backend

FastAPI backend for Cognix authentication, document ingestion, vector search, chat, and agents.

[Quickstart for local and deployed Cognix](RUN_COGNIX.md)

## Local development

Run the commands below from the backend repository root. Install [uv](https://docs.astral.sh/uv/) and start Docker with Compose v2. The Python version comes from `.python-version` and dependencies come from `uv.lock`.

```bash
make dev
```

This creates `.env` if needed, installs the locked dependencies, waits for PostgreSQL, Redis, and Qdrant, applies Alembic migrations, and starts Uvicorn with reload at `http://127.0.0.1:8000`. Open [Swagger UI](http://127.0.0.1:8000/docs) or check [readiness](http://127.0.0.1:8000/api/v1/health/ready). Auth and health checks work without an OpenAI key. Set `OPENAI_API_KEY` in `.env` for embeddings, document processing, chat, and agents. Restart the API after changing settings. For a remote development database, apply migrations explicitly with `make db-migrate` and start the API with `make backend`.

| Command | Use |
| --- | --- |
| `make setup` | Install dependencies and create the local env file. |
| `make backend` | Restart the API with existing infrastructure. |
| `make db-up` | Start infrastructure without the API. |
| `make db-migrate` | Apply pending migrations after pulling schema changes. |
| `make test-unit` | Run offline tests without services. |
| `make test` | Run the offline tests and API integration tests against PostgreSQL. |
| `make down` | Stop infrastructure and retain its volumes. |

Use Ctrl+C to stop the host-based API. Compose publishes PostgreSQL on `127.0.0.1:5434`, Redis on `127.0.0.1:6379`, and Qdrant on `127.0.0.1:6333`. Neo4j is optional and runs with `docker compose --profile graph up -d neo4j`.

For integration testing, the default is the local Compose database. Set `TEST_DATABASE_URL` to use another test PostgreSQL instance. The test role needs permission to create schemas. The suite creates a unique schema and rolls back each test's changes.

The local Qdrant container now uses 1.19 and the volume `cognix-qdrant-v1-19-data`. If you previously used the 1.12 container, its vectors remain in `cognix-qdrant-data`. Reindex the documents or follow Qdrant's supported upgrade path to move the vectors. [Qdrant version compatibility](https://qdrant.tech/documentation/faq/qdrant-fundamentals/#do-you-guarantee-compatibility-across-versions)

## Environment configuration

| Process `APP_ENV` | Source | Defaults |
| --- | --- | --- |
| `local` | Process env → `.env.local` → `.env` → code defaults | Loopback services, local docs enabled. |
| `testing` | Process env → code defaults | Local dotenv files are excluded. |
| `development`, `staging`, `production` | Process env → code defaults | Docs disabled by default. Staging and production require explicit dependency settings and credentials. |

Use `.env` as your local override file. Use `.env.local` when you need a second, higher-priority local override. Use `.env.example` to share setting names and safe examples. Git ignores secret dotenv files and the Docker build only includes the files it needs.

`APP_ENV` selects the environment from the process, with legacy process `ENVIRONMENT` as a fallback. If you customized `DEBUG`, move that value to `COGNIX_DEBUG`. Use `QDRANT_URL` for a full local or managed endpoint. Existing `QDRANT_CLUSTER` and `CLUSTER` values are accepted. `ALLOWED_ORIGINS` is a JSON array, for example `["https://app.example.com"]`. CORS origins are empty by default in deployed environments.

## Deploying

Build the same image for each environment and promote it after verification. For a new Docker deployment env file, copy `.env.deploy.example` to `.env.production` and fill in the values.

```bash
docker build -t cognix-backend:local .
docker run --rm --env-file .env.production cognix-backend:local alembic upgrade head
docker run --rm --env-file .env.production -p 127.0.0.1:8000:8000 \
  --mount source=cognix-api-uploads,target=/app/uploads cognix-backend:local
```

The env file in this example is passed by Docker as process variables. In a deployed environment, configure the same variables through the platform's secret manager and runtime settings. Run Alembic once as a release job on the same image before starting the API. A failed migration should fail the release.

| Variable | Deployment value |
| --- | --- |
| `APP_ENV` | Set `development`, `staging`, or `production`. The image defaults to `production`. |
| `DATABASE_URL` | PostgreSQL endpoint reachable from the container. For certificate verification, use `?sslmode=verify-full` and provision the provider CA as needed. |
| `REDIS_URL` | Redis endpoint reachable from the container. Use `rediss://` when the provider requires TLS. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Managed Qdrant HTTPS endpoint and its key, when required. |
| `SECRET_KEY` | Environment-specific random secret. Generate it with `openssl rand -hex 32`. |
| `OPENAI_API_KEY` | Environment-specific OpenAI key. |
| `ALLOWED_ORIGINS` | Explicit frontend origins when the frontend calls the API cross-origin. |
| `STORAGE_LOCAL_PATH` | Persistent writable upload path. The image defaults to `/app/uploads` and runs as UID/GID 1000. |

Configure `/api/v1/health/live` as the liveness probe and `/api/v1/health/ready` as the readiness probe. Change the probe paths together if you override `API_PREFIX`.

Deploy a single API instance while uploads use local storage. PostgreSQL stores ingestion jobs and worker leases. The worker reclaims interrupted jobs after the lease expires and retries failures within the configured limit. A recovered job starts its document version again. Run the migration before starting workers. It preserves the current version and assigns new version numbers to any duplicate history rows.

Staging and production share rate-limit counters through Redis. They enforce per-IP API limits and per-tenant upload and AI request limits. Local and test processes use in-memory counters. Configure `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_UPLOADS_PER_HOUR`, and `RATE_LIMIT_AI_REQUESTS_PER_MINUTE` for your workload. When deploying behind a proxy, configure Uvicorn to trust forwarded addresses from the actual proxy only.

Set `DAILY_QUERY_IP_LIMIT_ENABLED=true` to allow 10 authenticated query submissions per IP address each UTC day. Chat, agent, document search, and query analysis share the quota across accounts on the same IP. The 11th submission returns `429` with `Retry-After` until midnight UTC. Set the flag to `false` to disable it. Put it in the local `.env` or the deployed backend's runtime settings and restart the API after a config change. In staging and production, Redis preserves the count across API restarts. Local counts reset when the API restarts.

New access tokens default to 30 minutes and are tied to their refresh session, so logout and password changes invalidate them immediately. Access tokens from earlier versions keep their original expiry until the client refreshes or signs in again.

## Repository organization

| Path | Responsibility |
| --- | --- |
| `app/main.py`, `app/config.py` | App assembly, lifecycle, and runtime configuration. |
| `app/api/`, `app/schemas/` | HTTP routing, dependencies, and request/response contracts. |
| `app/services/`, `app/models/` | Use-case orchestration and PostgreSQL models. |
| `app/core/` | Database, storage, vector and LLM adapters, plus processing and job execution. |
| `alembic/` | Database migration history. |
| `tests/unit/`, `tests/integration/`, `tests/evaluation/` | Unit tests, API integration tests, and retrieval metrics or evaluation. |

Keep routes thin and put use-case decisions in services. Keep infrastructure-specific code at the adapter boundary. The document ingestion flow currently spans `app/core/processing/`, `app/core/pipeline/`, and service modules. When changing ingestion, prefer one service entry point and explicit stage ownership. Some modules resolve cached settings at import time, so set the process environment before importing the app. When expanding test coverage, pass dependencies at the app, service, or worker boundary.

CI uses the same Python version and lockfile, applies migrations to a clean PostgreSQL database, runs unit and integration tests, and uploads coverage. Retrieval evaluation currently includes threshold placeholders and should become a release gate once it exercises a real retrieval pipeline.
