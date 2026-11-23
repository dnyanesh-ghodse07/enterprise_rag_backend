"""Resolve the configured document storage backend."""

from functools import lru_cache

from app.config import get_settings
from app.core.storage.base import StorageBackend
from app.core.storage.local import LocalStorage
from app.core.storage.s3 import S3Storage


@lru_cache
def get_storage() -> StorageBackend:
    settings = get_settings()
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return LocalStorage(root_path=settings.storage_local_path)
