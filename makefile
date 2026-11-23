UV_RUN = uv run --locked
COMPOSE = docker compose --env-file /dev/null
APP_ENV ?= local
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

.PHONY: help setup dev db-up db-down down backend backend-local backend-prod \
	test test-unit test-cov lint format type-check db-migrate db-rollback db-revision \
	logs logs-backend clean reset

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_ -]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install locked development dependencies and initialize .env
	@test -e .env || cp .env.example .env
	uv sync --locked

dev: setup ## Wait for infrastructure, migrate PostgreSQL, and start the reload server
	$(MAKE) db-up
	APP_ENV=local $(UV_RUN) alembic -x local_only=true upgrade head
	$(MAKE) backend

db-up: ## Start PostgreSQL, Redis, and Qdrant and wait for health checks
	$(COMPOSE) up -d --wait --wait-timeout 90

db-down down: ## Stop local infrastructure and keep its volumes
	$(COMPOSE) --profile graph down

backend backend-local: ## Start the local reload server with existing infrastructure
	APP_ENV=local $(UV_RUN) uvicorn app.main:app --reload --host $(API_HOST) --port $(API_PORT)

backend-prod: ## Run the API locally with production settings supplied in the process environment
	APP_ENV=production $(UV_RUN) uvicorn app.main:app --host $(API_HOST) --port $(API_PORT) --workers 1

test: ## Run unit and integration tests with local PostgreSQL running
	APP_ENV=testing $(UV_RUN) pytest -m "not evaluation"

test-unit: ## Run tests that require no services
	APP_ENV=testing $(UV_RUN) pytest --ignore=tests/integration -m "not evaluation"

test-cov: ## Run tests with an HTML coverage report and local PostgreSQL running
	APP_ENV=testing $(UV_RUN) pytest -m "not evaluation" --cov=app --cov-report=html

lint: ## Run the linter
	$(UV_RUN) ruff check .

format: ## Format code
	$(UV_RUN) ruff format .

type-check: ## Run the type checker
	$(UV_RUN) mypy app/

db-migrate: ## Apply migrations using APP_ENV (defaults to local)
	APP_ENV=$(APP_ENV) $(UV_RUN) alembic upgrade head

db-rollback: ## Roll back one migration using APP_ENV (defaults to local)
	APP_ENV=$(APP_ENV) $(UV_RUN) alembic downgrade -1

db-revision: ## Generate a migration with MSG="describe the change"
	APP_ENV=$(APP_ENV) $(UV_RUN) alembic revision --autogenerate -m "$(MSG)"

logs: ## Follow infrastructure logs
	$(COMPOSE) logs -f

logs-backend: ## Show where to find the host-based API logs
	@echo "The API logs are in the terminal running make dev or make backend."

clean: ## Delete local infrastructure containers and volumes
	$(COMPOSE) --profile graph down -v

reset: clean ## Delete local infrastructure data, restart services, and apply migrations
	$(MAKE) db-up
	APP_ENV=local $(UV_RUN) alembic -x local_only=true upgrade head
