---
name: run-tests
description: Choose, run and diagnose this backend's tests and lint checks. Use after changing code, when asked to run tests or check that something works, or when CI fails.
---

# Run tests

Start narrow, then widen:

```bash
# One file, class or test
APP_ENV=testing uv run --locked pytest tests/unit/test_retry.py -q

# All offline tests
make test-unit

# One integration file, then everything CI runs (needs PostgreSQL)
APP_ENV=testing uv run --locked pytest tests/integration/test_jobs_api.py -q
make test

# The lint check CI enforces
uv run --locked ruff check --select F app tests alembic
```

Always set `APP_ENV=testing` when calling pytest directly. Without it, settings load from `.env`, which may hold real credentials.

Run `make test` for changes to models, migrations, services, routes, auth or jobs. `make test-unit` is enough for self-contained logic such as chunking or query classification.

## Integration tests

They use the Compose PostgreSQL on port 5434, in a temporary schema that is removed afterwards. If the connection is refused, run `make db-up`. If Docker is not running, ask the user to start it, and report the integration tests as not run.

## Diagnosing failures

| Symptom | Likely cause |
| --- | --- |
| `relation` or `column ... does not exist` | A model changed without a migration. Use the `db-migration` skill. |
| `AttributeError` mentioning `AsyncOpenAI` or `QdrantClient` during setup | The broken `mock_openai` or `mock_qdrant` fixture. Patch the name where it is used. |
| `MissingGreenlet` | A lazy-loaded relationship. Load it in the query. |
| Unexpected 429 | Rate-limit counters on `app.state.rate_limiter` are shared by every request to the same app. |
| A job stays `queued` in an API test | The `client` fixture does not start workers. See `tests/integration/test_job_recovery.py`. |

Fix the cause instead of loosening an assertion or skipping the test. If a failure looks unrelated to the change, confirm that before calling it pre-existing.

Report the pass and fail counts, and say which suites were not run. The `evaluation` tests assert placeholder values, so never cite them as evidence of retrieval quality.
