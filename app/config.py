from functools import lru_cache
from pathlib import Path

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Each field maps to an environment variable of the same name (uppercase).
    Example: 'app_name' → APP_NAME environment variable
    """

    # ─── Application ───────────────────────────────────────────────
    app_name: str = "Cognix"
    app_version: str = "0.1.0"
    debug: bool = False  # NEVER True in production!
    environment: str = "development"  # development, staging, production

    # ─── API ───────────────────────────────────────────────────────
    api_prefix: str = "/api/v1"
    allowed_origins: list[str] = [
        "http://localhost:3000",  # Next.js dev server
        "http://localhost:5173",
        "http://localhost:8000",  # FastAPI docs
    ]

    # ─── Database ──────────────────────────────────────────────────
    # Format: postgresql+asyncpg://user:password@host:port/dbname
    database_url: str = "postgresql+asyncpg://cognix:cognix_dev@localhost:5434/cognix"
    database_pool_size: int = 20  # Max connections in the pool
    database_max_overflow: int = 10  # Extra connections allowed beyond pool_size
    database_pool_timeout: int = 30  # Seconds to wait for a connection

    # ─── Redis ─────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl_seconds: int = 3600  # Default cache TTL: 1 hour

    # ─── Authentication ────────────────────────────────────────────
    secret_key: str = "CHANGE-ME-IN-PRODUCTION-USE-OPENSSL-RAND"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 300
    refresh_token_expire_days: int = 7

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

    # ---- Token budgeting ----
    max_context_tokens: int = 4000
    max_content_token: int = 4000
    max_history_tokens: int = 2000
    max_history_messages: int = 10

    # -------RAG Settings -------------------
    rag_top_k: int = 5
    rag_score_threshold: float = 0.2 # min similarity (0.2 is practical for question-to-chunk cosine similarity)

    # ─── Qdrant Settings ─────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str = ""  # For Qdrant Cloud
    qdrant_collection_name: str = "cognix_documents"

    # storage settings
    storage_backend: str = "local"  # local or s3
    storage_local_path: str = str((BACKEND_DIR / "uploads").resolve())

    # s3 settings(for production)
    s3_bucket_name: str = ""
    s3_region: str = "us-east-1"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_endpoint_url: str = ""  # For S3-compatible services (MinIO, etc.)

    # upload limits
    max_upload_size_mb: int = 50  # maximum file size in MB

    allowed_file_types: str = (
        ".pdf, .docx, .doc, .txt, .md, .csv, .xlsx, .xls, .pptx, .ppt, "
        ".html, .htm, .json, .xml, .rtf, .odt, .epub"
    )

    # ─── Chunking Settings ────────────────────────────────────
    chunk_size: int = 500         # Target chunk size in tokens
    chunk_overlap: int = 50       # Overlap between chunks in tokens
    max_chunks_per_document: int = 5000  # Safety limit
    
    # ─── Search Settings ──────────────────────────────────────
    search_score_threshold: float = 0.2  # Minimum similarity score (0.0 - 1.0)
    
    # Processing
    max_extraction_size_mb: int = 100  # Max file size for extraction

        # ─── Pipeline Settings ───────────────────────────────────
    pipeline_max_retries: int = 3
    pipeline_base_delay_seconds: float = 2.0   # Base delay for exponential backoff
    pipeline_max_delay_seconds: float = 60.0   # Cap on backoff delay
    pipeline_max_concurrent_jobs: int = 5      # Max parallel jobs per worker
    
    # ─── Rate Limiting ───────────────────────────────────────
    rate_limit_requests_per_minute: int = 60
    rate_limit_uploads_per_hour: int = 20
    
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

    # ─── Logging ───────────────────────────────────────────────────
    log_level: str = "INFO"
    log_format: str = "json"  # "json" for production, "text" for development

    # ─── Rate Limiting ─────────────────────────────────────────────
    rate_limit_per_minute: int = 60

    model_config = SettingsConfigDict(
        env_file=".env",  # Read from .env file
        env_file_encoding="utf-8",
        case_sensitive=False,  # APP_NAME and app_name both work
        extra="ignore",  # Don't fail on unknown env vars
    )

    @field_validator("openai_api_key")
    def validate_openai_api_key(cls, v: str) -> str:
        if not v.startswith("sk-"):
            raise ValueError("OpenAI API key must start with 'sk-'")
        return v

    @model_validator(mode="after")
    def validate_environment(self) -> "Settings":
        if self.environment == "production" and self.openai_api_key == "":
            raise ValueError("OpenAI API key must be set in production")
        return self


@lru_cache()  # Singleton pattern — only creates Settings once
def get_settings() -> Settings:
    """
    Returns the application settings.

    Uses @lru_cache to ensure we only read env vars once.
    This is important because:
    1. Reading env vars repeatedly is wasteful
    2. Settings should be immutable during the app's lifetime
    3. If we read them multiple times, we might get inconsistent values
    if someone changes an env var while the app is running
    """
    return Settings()
