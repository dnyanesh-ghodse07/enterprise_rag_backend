# Cognix Backend

FastAPI backend for Cognix authentication, document ingestion, vector search, chat, and agents.

[Quickstart for local and deployed Cognix](RUN_COGNIX.md)

## Local development

Run the commands below from the backend repository root. Install [uv](https://docs.astral.sh/uv/) and start Docker with Compose v2. The Python version comes from `.python-version` and dependencies come from `uv.lock`.

```bash
make dev
```

This creates `.env` if needed, installs the locked dependencies, waits for PostgreSQL and Qdrant, applies Alembic migrations, and starts Uvicorn with reload at `http://127.0.0.1:8000`. Open [Swagger UI](http://127.0.0.1:8000/docs) or check [readiness](http://127.0.0.1:8000/api/v1/health/ready). Auth and health checks work without an OpenAI key. Set `OPENAI_API_KEY` in `.env` for embeddings, document processing, chat, and agents. Restart the API after changing settings. For a remote development database, apply migrations explicitly with `make db-migrate` and start the API with `make backend`.

| Command | Use |
| --- | --- |
| `make setup` | Install dependencies and create the local env file. |
| `make backend` | Restart the API with existing infrastructure. |
| `make db-up` | Start infrastructure without the API. |
| `make db-migrate` | Apply pending migrations after pulling schema changes. |
| `make test-unit` | Run offline tests without services. |
| `make test` | Run the offline tests and API integration tests against PostgreSQL. |
| `make down` | Stop infrastructure and retain its volumes. |

Use Ctrl+C to stop the host-based API. Compose publishes PostgreSQL on `127.0.0.1:5434` and Qdrant on `127.0.0.1:6333`. Neo4j is optional and runs with `docker compose --profile graph up -d neo4j`.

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

## AI observability with Arize AX Free

AX Free includes 25,000 spans and 1 GB of ingestion per month, with 15-day retention. OpenAI calls still use your existing OpenAI account and billing. [Arize pricing](https://arize.com/pricing/)

1. In Arize AX, open **Settings → API Keys** in your space. Copy the Space ID and create an API key. [Arize tracing quickstart](https://arize.com/docs/ax/get-started/get-started-tracing)
2. Set these values in your local `.env`. On FastAPI Cloud, use the app's runtime environment settings and mark `ARIZE_API_KEY` as a secret. For Docker, use the deployment env file. Select `us`, `eu`, or `ca` to match your Arize space. [Arize regional endpoints](https://github.com/Arize-ai/arize-skills/blob/main/skills/arize-instrumentation/references/regions-and-endpoints.md)

   ```dotenv
   ARIZE_ENABLED=true
   ARIZE_SPACE_ID=<your-space-id>
   ARIZE_API_KEY=<your-api-key>
   ARIZE_REGION=us
   ARIZE_SAMPLE_RATE=0.1
   ```

   The project name defaults to the app environment, for example `cognix-local` or `cognix-production`. Set `ARIZE_PROJECT_NAME` to override it.
3. For a local smoke test, temporarily set `ARIZE_SAMPLE_RATE=1`, then run `make dev` or restart with `make backend` if dependencies and services are already in place. Submit a chat question against an indexed document. Open **Tracing Projects → cognix-local** in Arize and expand the trace. Look for OpenAI completion, embedding, and Qdrant spans as applicable. Turn sampling back down after the check.

Chat and agent spans cover both JSON and SSE responses. Search records Qdrant timing and candidate counts, and queued ingestion groups embedding calls under a document processing span. Exported fields include model names, token counts, timing, status, and registered tool names. Prompts, generated text, document contents, vectors, tool arguments and results, tenant identifiers, and exception messages stay out of the export.

Sampling retains whole traces. To estimate monthly volume, multiply the number of traced requests and jobs by their average spans per trace and the sampling rate. For example, 20,000 operations at 8 spans each and a rate of `0.1` produce about 16,000 spans. Agent loops and large ingestion jobs can create more spans per trace.

### AI usage

In Arize, open an LLM span to inspect input, output, total, cached input, and reasoning tokens when OpenAI reports them. The trace view shows estimated LLM cost for models with matching Arize pricing. Embedding spans show the input and total token counts. [Arize cost tracking](https://arize.com/docs/ax/instrument/how-cost-tracking-works)

Cognix writes one `ai.usage` event per OpenAI SDK call at `INFO`, including chat streams, agent steps, and embedding batches. `AI_USAGE_LOG_ENABLED` defaults to `true` and works independently of Arize sampling. In deployment logs, filter for `event=ai.usage`, then count calls and sum tokens by `model` and `operation`. For structured fields locally, set `LOG_FORMAT=json`. Cached and reasoning tokens are included in their parent token counts.

If OpenAI returns no usage, the event contains `usage_reported=false` and unknown token counts. This can happen when a stream ends before the final usage chunk. For billed totals, use OpenAI's project Analytics. [OpenAI streaming usage](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [OpenAI usage and costs](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs)

## Deploying

### FastAPI Cloud with Neon Postgres and Object Storage

FastAPI Cloud builds Cognix on Python 3.14, as pinned in `pyproject.toml`. This matches local development, CI, and the Docker image. [FastAPI Cloud Python version selection](https://fastapicloud.com/docs/builds-and-deployments/install-dependencies/)

1. Use `enterprise-rag-files` as the private document bucket on the same Neon branch as the Cognix database. Set `S3_BUCKET_NAME=enterprise-rag-files`. Copy the branch's S3 endpoint and region into `AWS_ENDPOINT_URL_S3` and `AWS_REGION`. Use the branch credential's access key ID and S3 secret for `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. The credential needs `storage:write` for document uploads. Cognix authorizes callers before streaming document downloads. [Neon bucket access](https://neon.com/docs/storage/buckets#access-levels) · [Neon storage credentials](https://neon.com/docs/storage/authentication)

   Reserve `enterprise-rag-media` for public assets such as profile pictures. The current user API has no profile-picture upload route. [Neon public bucket access](https://neon.com/docs/storage/buckets#access-levels)
2. Reuse your **Qdrant Cloud Free Tier** cluster for vector search. Set `QDRANT_URL` to the cluster's HTTPS REST endpoint, for example `https://<cluster-id>.<region>.<provider>.cloud.qdrant.io:6333`. Set `QDRANT_API_KEY` to a **Database API key** with manage/write access for collection setup and document indexing. If development and a fresh production database share the cluster, give production its own `QDRANT_COLLECTION_NAME`. Check that the cluster is running before deploying. Qdrant suspends free clusters after a week of inactivity. [Qdrant Cloud connection guide](https://qdrant.tech/documentation/cloud/cluster-access/) · [Qdrant Free Tier](https://qdrant.tech/documentation/cloud/create-cluster/#free-clusters)

   Generate `SECRET_KEY` with `openssl rand -hex 32` and set `OPENAI_API_KEY` for ingestion and chat.
3. From this backend directory, install the locked dependencies and create or link the FastAPI Cloud app. For a new app, run the following commands. For an existing app, run `uv run --locked fastapi cloud link` after login. [FastAPI Cloud CLI](https://fastapicloud.com/docs/fastapi-cloud-cli/link/)

   ```bash
   uv sync --locked --no-dev
   uv run --locked --no-dev fastapi login
   uv run --locked --no-dev fastapi cloud apps create --name cognix --link
   ```

4. In the FastAPI Cloud app's **Environment Variables**, fill in [.env.deploy.example](.env.deploy.example). Mark `DATABASE_URL`, `QDRANT_API_KEY`, `SECRET_KEY`, `OPENAI_API_KEY`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY` as secrets. For `DATABASE_URL`, paste the Neon connection string or use the Neon integration. Cognix verifies Neon's TLS certificate and hostname. Set `ALLOWED_ORIGINS` to a JSON array of frontend origins, such as `["https://app.example.com"]`. Set the frontend's `VITE_API_URL` to `https://<your-api-domain>/api/v1`. [Cloud environment variables](https://fastapicloud.com/docs/builds-and-deployments/environment-variables/) · [Neon integration](https://fastapicloud.com/docs/integrations/neon-integration/)

   Existing `S3_ENDPOINT_URL`, `S3_REGION`, `S3_ACCESS_KEY`, and `S3_SECRET_KEY` settings take precedence over their `AWS_*` equivalents. If you already set these overrides, update them with the Neon values or remove them before switching to the `AWS_*` names.
5. Run migrations once from your machine or a release job before deploying. This creates the table that shares rate-limit counters across API replicas. Supply `NEON_DIRECT_DATABASE_URL` as the **direct** connection string for the same Neon branch and database. `APP_ENV=development` keeps this command independent of local dotenv files and other production credentials. [Neon connection pooling](https://neon.com/docs/connect/connection-pooling) · [FastAPI Cloud database migrations](https://fastapicloud.com/docs/builds-and-deployments/database-migrations/)

   ```bash
   APP_ENV=development DATABASE_URL="${NEON_DIRECT_DATABASE_URL:?Set the direct Neon connection URL}" \
     uv run --locked --no-dev alembic upgrade head
   uv run --locked --no-dev fastapi deploy
   ```

6. In **Scaling**, set the minimum to one replica for document ingestion to continue while the API is idle. FastAPI Cloud requires Pro to configure an always-on replica. Jobs persist in Neon and resume after a worker returns if the app scales to zero. [FastAPI Cloud autoscaling](https://fastapicloud.com/docs/advanced-features/autoscaling/)
7. Check `https://<your-api-domain>/api/v1/health/ready` for PostgreSQL, the rate-limit table, Qdrant, and Neon Object Storage. From the frontend, upload a small document, download it, and confirm ingestion reaches a completed state. This checks storage write permissions and the worker in addition to readiness.

When moving an existing installation, copy the uploaded files to the Neon bucket with the same object keys in `Document` and `DocumentVersion` before switching storage. Restore the existing PostgreSQL records and move or rebuild their Qdrant vectors when preserving existing documents and search.

### Docker

Build the same image for each environment and promote it after verification. For a new Docker deployment env file, copy `.env.deploy.example` to `.env.production` and fill in the values.

```bash
docker build -t cognix-backend:local .
docker run --rm --env-file .env.production cognix-backend:local alembic upgrade head
docker run --rm --env-file .env.production -p 127.0.0.1:8000:8000 cognix-backend:local
```

The env file in this example is passed by Docker as process variables. In a deployed environment, configure the same variables through the platform's secret manager and runtime settings. Run Alembic once as a release job on the same image before starting the API. A failed migration should fail the release.

| Variable | Deployment value |
| --- | --- |
| `APP_ENV` | Set `development`, `staging`, or `production`. The image defaults to `production`. |
| `DATABASE_URL` | PostgreSQL endpoint reachable from the container. For certificate verification, use `?sslmode=verify-full` and provision the provider CA as needed. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Managed Qdrant HTTPS endpoint and its key, when required. |
| `SECRET_KEY` | Environment-specific random secret. Generate it with `openssl rand -hex 32`. |
| `OPENAI_API_KEY` | Environment-specific OpenAI key. |
| `ALLOWED_ORIGINS` | Explicit frontend origins when the frontend calls the API cross-origin. |
| `STORAGE_BACKEND` | Use `s3` with the object storage settings in the template, or `local` with a persistent writable upload path. |

For Docker with `STORAGE_BACKEND=local`, add `--mount source=cognix-api-uploads,target=/app/uploads` to `docker run`. The image defaults to `/app/uploads` and runs as UID/GID 1000. Override the path with `STORAGE_LOCAL_PATH` if you mount the volume elsewhere.

Configure `/api/v1/health/live` as the liveness probe and `/api/v1/health/ready` as the readiness probe. Change the probe paths together if you override `API_PREFIX`.

Deploy a single API instance while uploads use local storage. PostgreSQL stores ingestion jobs and worker leases. The worker reclaims interrupted jobs after the lease expires and retries failures within the configured limit. A recovered job starts its document version again. Run the migration before starting workers. It preserves the current version and assigns new version numbers to any duplicate history rows.

Staging and production store rate-limit counters in PostgreSQL, share them across replicas, and remove expired windows in the background. The counters enforce per-IP API limits and per-tenant upload and AI request limits. Local and test processes use in-memory counters. Configure `RATE_LIMIT_REQUESTS_PER_MINUTE`, `RATE_LIMIT_UPLOADS_PER_HOUR`, and `RATE_LIMIT_AI_REQUESTS_PER_MINUTE` for your workload. When deploying behind a proxy, configure Uvicorn to trust forwarded addresses from the actual proxy only.

Set `DAILY_QUERY_IP_LIMIT_ENABLED=true` to allow 10 authenticated query submissions per IP address each UTC day. Chat, agent, document search, and query analysis share the quota across accounts on the same IP. The 11th submission returns `429` with `Retry-After` until midnight UTC. Set the flag to `false` to disable it. Put it in the local `.env` or the deployed backend's runtime settings and restart the API after a config change. PostgreSQL preserves the count across staging and production API restarts. Local counts reset when the API restarts.

Each quota check adds one PostgreSQL write. Revisit Redis later if monitoring shows those writes adding material request latency or consuming database capacity needed by the application. A deployment switching from Redis starts with fresh counters.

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
