import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from ssl import SSLContext, create_default_context
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

BACKEND_DIR = Path(__file__).resolve().parent.parent


class EnvironmentType(StrEnum):
    """Supported deployment environments."""

    LOCAL = "local"
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Each field maps to an environment variable of the same name (uppercase).
    Example: 'app_name' → APP_NAME environment variable
    """

    # ─── Application ───────────────────────────────────────────────
    app_name: str = "Rio AI"
    app_version: str = "0.1.0"
    debug: bool = Field(default=False, validation_alias="RIOAI_DEBUG")
    environment: EnvironmentType = EnvironmentType.LOCAL

    # ─── API ───────────────────────────────────────────────────────
    api_prefix: str = "/api/v1"
    allowed_origins: list[str] = [
        "http://localhost:3000",  # Next.js dev server
        "http://localhost:5173",
        "http://localhost:8000",  # FastAPI docs
        "https://enterprise-rag-ui.vercel.app",
    ]

    # ─── Database ──────────────────────────────────────────────────
    # Format: postgresql+asyncpg://user:password@host:port/dbname
    database_url: str = "postgresql+asyncpg://cognix:cognix_dev@localhost:5434/cognix"
    database_pool_size: int = 20  # Max connections in the pool
    database_max_overflow: int = 10  # Extra connections allowed beyond pool_size
    database_pool_timeout: int = 30  # Seconds to wait for a connection

    # ─── Authentication ────────────────────────────────────────────
    secret_key: str = "CHANGE-ME-IN-PRODUCTION-USE-OPENSSL-RAND"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    invitation_expire_days: int = 7

    # ─── Embeddings ────────────────────────────────────────────
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 100  # Chunks per API call

    # ─── LLM ────────────────────────────────────────────────────
    openai_api_key: str = ""
    llm_model: str = "gpt-4o"
    llm_max_tokens: int = 1500
    llm_temperature: float = 0.5  # Low = more deterministic
    llm_top_p: float = 1.0

    # ─── Tracing (Arize AX) ────────────────────────────────────
    # Tracing is on only when both the space ID and API key are set
    arize_space_id: str = ""
    arize_api_key: str = ""
    arize_project_name: str = "rioai"

    # ---- Token budgeting ----
    max_context_tokens: int = 4000
    max_content_token: int = 4000
    max_history_tokens: int = 2000
    max_history_messages: int = 10

    # -------RAG Settings -------------------
    rag_top_k: int = 5
    rag_score_threshold: float = (
        0.2  # min similarity (0.2 is practical for question-to-chunk cosine similarity)
    )

    # ─── Query classification ─────────────────────────────────
    # Rules classify first; below this confidence an LLM call decides instead.
    # Plain questions that match no rule get 0.70, so most of them use the LLM.
    classifier_llm_fallback: bool = True
    classifier_llm_threshold: float = Field(default=0.75, ge=0, le=1)
    classifier_llm_model: str = "gpt-4o-mini"

    # ─── Reranking (local cross-encoder) ──────────────────────
    # On by default; off in tests so no model is loaded or downloaded.
    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=30, gt=0)  # results fetched per search to rerank
    rerank_min_score: float | None = Field(default=None, ge=0, le=1)  # drop chunks below this
    rerank_cache_dir: str = ""  # model files; "" uses fastembed's default cache

    # ─── Qdrant Settings ─────────────────────────────────────
    qdrant_url: str = Field(
        default="",
        validation_alias=AliasChoices("QDRANT_URL", "QDRANT_CLUSTER", "CLUSTER"),
    )
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""  # For Qdrant Cloud
    qdrant_collection_name: str = "cognix_documents"
    qdrant_https: bool | None = None

    # storage settings
    storage_backend: str = Field(
        default_factory=lambda: "s3" if os.getenv("FASTAPICLOUD_DEPLOYMENT_ID") else "local"
    )
    storage_local_path: str = str((BACKEND_DIR / "uploads").resolve())

    # S3-compatible storage. Neon exposes its connection settings as AWS_* variables.
    s3_bucket_name: str = ""
    s3_region: str = Field(
        default="us-east-1", validation_alias=AliasChoices("s3_region", "AWS_REGION")
    )
    s3_access_key: str = Field(
        default="", validation_alias=AliasChoices("s3_access_key", "AWS_ACCESS_KEY_ID")
    )
    s3_secret_key: str = Field(
        default="",
        validation_alias=AliasChoices("s3_secret_key", "AWS_SECRET_ACCESS_KEY"),
    )
    s3_endpoint_url: str = Field(
        default="",
        validation_alias=AliasChoices("s3_endpoint_url", "AWS_ENDPOINT_URL_S3"),
    )

    # upload limits
    max_upload_size_mb: int = 50  # maximum file size in MB

    allowed_file_types: str = (
        ".pdf, .docx, .doc, .txt, .md, .csv, .xlsx, .xls, .pptx, .ppt, "
        ".html, .htm, .json, .xml, .rtf, .odt, .epub"
    )

    # ─── Chunking Settings ────────────────────────────────────
    chunk_size: int = 500  # Target chunk size in tokens
    chunk_overlap: int = 50  # Overlap between chunks in tokens
    max_chunks_per_document: int = 5000  # Safety limit

    # ─── Search Settings ──────────────────────────────────────
    search_score_threshold: float = 0.2  # Minimum similarity score (0.0 - 1.0)

    # Processing
    max_extraction_size_mb: int = 100  # Max file size for extraction

    # ─── Pipeline Settings ───────────────────────────────────
    pipeline_max_retries: int = 3
    pipeline_base_delay_seconds: float = 2.0  # Base delay for exponential backoff
    pipeline_max_delay_seconds: float = 60.0  # Cap on backoff delay
    pipeline_max_concurrent_jobs: int = 5  # Max parallel jobs per worker
    pipeline_job_timeout_seconds: int = Field(default=600, gt=0)

    # ─── Rate Limiting ───────────────────────────────────────
    rate_limit_requests_per_minute: int = Field(
        default=60,
        gt=0,
        validation_alias=AliasChoices("rate_limit_requests_per_minute", "rate_limit_per_minute"),
    )
    rate_limit_uploads_per_hour: int = Field(default=20, gt=0)
    rate_limit_ai_requests_per_minute: int = Field(default=30, gt=0)
    daily_query_ip_limit_enabled: bool = True

    # ─── Webhook Settings ────────────────────────────────────
    webhook_timeout_seconds: int = 10
    webhook_max_retries: int = 3

    @property
    def max_upload_size_bytes(self) -> int:
        """Convert MB limit to bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def allowed_extensions(self) -> set[str]:
        """Parse allowed file types into a set"""
        return {ext.strip() for ext in self.allowed_file_types.split(",")}

    @property
    def sqlalchemy_database_url(self) -> URL:
        """Normalize PostgreSQL URLs for SQLAlchemy's asyncpg dialect."""
        url = make_url(self.database_url)
        if url.drivername in {"postgres", "postgresql"}:
            url = url.set(drivername="postgresql+asyncpg")

        if (url.host or "").endswith(".neon.tech"):
            # asyncpg cannot consume libpq's channel_binding parameter. Verify
            # the Neon hostname and certificate with the system trust store.
            return url.difference_update_query(["ssl", "sslmode", "sslrootcert", "channel_binding"])

        ssl = url.query.get("ssl", url.query.get("sslmode"))
        if ssl is None and self.environment in (
            EnvironmentType.STAGING,
            EnvironmentType.PRODUCTION,
        ):
            ssl = "require"
        if ssl is not None:
            ssl = {"true": "require", "false": "disable"}.get(ssl, ssl)
            url = url.difference_update_query(["sslmode"]).update_query_dict({"ssl": ssl})
        return url

    @property
    def sqlalchemy_database_connect_args(self) -> dict[str, SSLContext]:
        url = make_url(self.database_url)
        if not (url.host or "").endswith(".neon.tech"):
            return {}
        root_cert = url.query.get("sslrootcert")
        cafile = root_cert if isinstance(root_cert, str) and root_cert != "system" else None
        return {"ssl": create_default_context(cafile=cafile)}

    @property
    def qdrant_endpoint(self) -> str:
        """REST base URL shared by readiness and the Qdrant SDK."""
        if self.qdrant_url:
            return self.qdrant_url.rstrip("/")
        https = self.qdrant_https
        if https is None:
            https = bool(self.qdrant_api_key) and self.qdrant_host not in (
                "localhost",
                "127.0.0.1",
                "::1",
            )
        scheme = "https" if https else "http"
        host = self.qdrant_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"{scheme}://{host}:{self.qdrant_port}"

    log_level: str = "INFO"
    log_format: str = "json"

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    @field_validator("qdrant_url")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        if value:
            url = urlsplit(value)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "QDRANT_URL must be an HTTP(S) base URL without credentials or a query"
                )
        return value

    @field_validator("storage_backend")
    @classmethod
    def validate_storage_backend(cls, value: str) -> str:
        backend = value.strip().lower()
        if backend not in {"local", "s3"}:
            raise ValueError("STORAGE_BACKEND must be local or s3")
        return backend

    @model_validator(mode="after")
    def validate_object_storage(self) -> Settings:
        if self.storage_backend != "s3":
            return self

        for name in ("s3_bucket_name", "s3_access_key", "s3_secret_key", "s3_region"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name.upper()} must be set when STORAGE_BACKEND=s3")
        if not self.s3_endpoint_url:
            if self.s3_region == "auto":
                raise ValueError("S3_ENDPOINT_URL must be set when S3_REGION=auto")
            return self

        endpoint = urlsplit(self.s3_endpoint_url)
        schemes = (
            {"https"}
            if self.environment in (EnvironmentType.STAGING, EnvironmentType.PRODUCTION)
            else {"http", "https"}
        )
        if (
            endpoint.scheme not in schemes
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path not in {"", "/"}
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("S3_ENDPOINT_URL must be an S3 API base URL")
        return self

    @model_validator(mode="after")
    def validate_deployment_settings(self) -> Settings:
        if self.environment not in (
            EnvironmentType.STAGING,
            EnvironmentType.PRODUCTION,
        ):
            return self

        if self.debug:
            raise ValueError("RIOAI_DEBUG must be false in staging and production")
        if len(self.secret_key.strip()) < 32 or self.secret_key in {
            Settings.model_fields["secret_key"].default,
            "dev-secret-key-change-in-production",
        }:
            raise ValueError("SECRET_KEY must be a random string of at least 32 characters")
        if not self.openai_api_key.strip() or self.openai_api_key == "sk-your-key-here":
            raise ValueError("OPENAI_API_KEY must be set in staging and production")
        if (
            not self.database_url.strip()
            or self.database_url == Settings.model_fields["database_url"].default
        ):
            raise ValueError("DATABASE_URL must point to the deployment database")
        if not self.qdrant_url and (not self.qdrant_host or self.qdrant_host == "localhost"):
            raise ValueError(
                "QDRANT_URL or QDRANT_HOST must identify the deployment Qdrant instance"
            )
        return self


class LocalSettings(Settings):
    debug: bool = Field(default=True, validation_alias="RIOAI_DEBUG")
    log_level: str = "DEBUG"
    log_format: str = "text"
    daily_query_ip_limit_enabled: bool = False
    rate_limit_requests_per_minute: int = Field(
        default=300,
        gt=0,
        validation_alias=AliasChoices("rate_limit_requests_per_minute", "rate_limit_per_minute"),
    )


class TestingSettings(Settings):
    log_level: str = "WARNING"
    log_format: str = "text"
    rerank_enabled: bool = False  # Tests stub the reranker; never load the real model
    classifier_llm_fallback: bool = False  # Never call the real OpenAI API


class DeploymentSettings(Settings):
    allowed_origins: list[str] = Field(default_factory=list)


_ENVIRONMENT_ALIASES = {
    "loc": "local",
    "dev": "development",
    "stage": "staging",
    "prod": "production",
    "test": "testing",
}


@lru_cache
def get_settings(env: str | None = None) -> Settings:
    """Load one settings snapshot. Only local processes read dotenv files."""
    name = (env or os.getenv("APP_ENV") or os.getenv("ENVIRONMENT") or "local").strip().lower()
    try:
        environment = EnvironmentType(_ENVIRONMENT_ALIASES.get(name, name))
    except ValueError:
        raise ValueError(
            "APP_ENV must be local, development, staging, production, or testing"
        ) from None

    if environment == EnvironmentType.LOCAL:
        return LocalSettings(
            environment=environment,
            _env_file=(BACKEND_DIR / ".env", BACKEND_DIR / ".env.local"),
        )
    if environment == EnvironmentType.TESTING:
        return TestingSettings(environment=environment, _env_file=None)
    return DeploymentSettings(environment=environment, _env_file=None)
