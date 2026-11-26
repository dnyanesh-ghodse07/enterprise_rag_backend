import ssl

import pytest
from pydantic import ValidationError

from app import config


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BACKEND_DIR", tmp_path)
    config.get_settings.cache_clear()
    for name in (
        "APP_ENV",
        "ENVIRONMENT",
        "COGNIX_DEBUG",
        "OPENAI_API_KEY",
        "QDRANT_URL",
        "QDRANT_CLUSTER",
        "CLUSTER",
        "LOG_LEVEL",
        "DATABASE_URL",
        "DAILY_QUERY_IP_LIMIT_ENABLED",
        "FASTAPICLOUD_DEPLOYMENT_ID",
        "STORAGE_BACKEND",
        "S3_BUCKET_NAME",
        "S3_ENDPOINT_URL",
        "S3_REGION",
        "S3_ACCESS_KEY",
        "S3_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    config.get_settings.cache_clear()


def test_local_dotenv_precedence_and_legacy_qdrant_alias(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "LOG_LEVEL=INFO\nCLUSTER=https://vectors.example.com:6333\n"
    )
    (tmp_path / ".env.local").write_text("LOG_LEVEL=WARNING\n")
    monkeypatch.setenv("DEBUG", "release")
    monkeypatch.setenv("QDRANT_URL", "https://override.example.com/")

    settings = config.get_settings()
    assert settings.debug is True
    assert settings.log_level == "WARNING"
    assert settings.qdrant_endpoint == "https://override.example.com"

    monkeypatch.delenv("QDRANT_URL")
    config.get_settings.cache_clear()
    assert config.get_settings().qdrant_endpoint == "https://vectors.example.com:6333"


def test_deployment_ignores_local_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=local-key\nCOGNIX_DEBUG=true\n")
    (tmp_path / ".env.production").write_text("OPENAI_API_KEY=file-key\n")
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("SECRET_KEY", "a6fddbecc39c0c84bf89cc11cbfe2c42")

    with pytest.raises(ValidationError, match="OPENAI_API_KEY must be set"):
        config.get_settings()
    assert config.get_settings("testing").openai_api_key == ""


@pytest.mark.parametrize(
    ("environment", "enabled"),
    [("local", False), ("development", True), ("staging", True), ("production", True)],
)
def test_daily_query_ip_limit_default_by_environment(monkeypatch, environment, enabled):
    monkeypatch.setenv("APP_ENV", environment)
    monkeypatch.setenv("SECRET_KEY", "example-signing-key-1234567890abcdef")
    monkeypatch.setenv("OPENAI_API_KEY", "example-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:password@db.example.com/cognix")
    monkeypatch.setenv("QDRANT_URL", "https://vectors.example.com")

    assert config.get_settings().daily_query_ip_limit_enabled is enabled


def test_unknown_environment_fails_fast(monkeypatch):
    monkeypatch.setenv("APP_ENV", "produciton")
    with pytest.raises(ValueError, match="APP_ENV"):
        config.get_settings()


def test_asyncpg_url_preserves_encoded_password_and_ssl_mode(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:p%25ss@db.example.com/app?sslmode=verify-full")
    url = config.get_settings("testing").sqlalchemy_database_url
    assert url.drivername == "postgresql+asyncpg"
    assert url.password == "p%ss"
    assert url.query == {"ssl": "verify-full"}


def test_neon_connection_url_uses_verified_tls(monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://user:p%25ss@ep-example-pooler.us-east-2.aws.neon.tech/app"
        "?sslmode=require&channel_binding=require",
    )
    settings = config.get_settings("testing")
    url = settings.sqlalchemy_database_url
    assert url.drivername == "postgresql+asyncpg"
    assert url.password == "p%ss"
    assert not url.query
    tls = settings.sqlalchemy_database_connect_args["ssl"]
    assert tls.check_hostname
    assert tls.verify_mode == ssl.CERT_REQUIRED


def test_neon_storage_uses_aws_environment_variables(monkeypatch):
    endpoint = "https://br-example.storage.c-2.us-east-2.aws.neon.tech"
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET_NAME", "documents")
    monkeypatch.setenv("AWS_ENDPOINT_URL_S3", endpoint)
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")

    settings = config.get_settings("testing")
    assert settings.s3_endpoint_url == endpoint
    assert settings.s3_region == "us-east-2"
    assert settings.s3_access_key == "test-access-key"
    assert settings.s3_secret_key == "test-secret-key"

    monkeypatch.setenv("S3_REGION", "us-west-2")
    assert config.Settings().s3_region == "us-west-2"


def test_fastapi_cloud_validates_s3_settings_when_backend_is_omitted(monkeypatch):
    assert config.get_settings("development").storage_backend == "local"

    monkeypatch.setenv("FASTAPICLOUD_DEPLOYMENT_ID", "test-deployment")
    config.get_settings.cache_clear()
    with pytest.raises(ValidationError, match="S3_BUCKET_NAME must be set"):
        config.get_settings("development")

    monkeypatch.setenv("S3_BUCKET_NAME", "documents")
    monkeypatch.setenv("S3_REGION", "us-east-1")
    monkeypatch.setenv("S3_ACCESS_KEY", "test-access-key")
    monkeypatch.setenv("S3_SECRET_KEY", "test-secret-key")
    assert config.get_settings("development").storage_backend == "s3"
