"""Storage operations shared by local and object storage."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import BinaryIO


class StorageBackend(ABC):
    @abstractmethod
    async def save(self, key: str, content: bytes | BinaryIO) -> str:
        """Save content and return its storage key."""

    @abstractmethod
    async def get(self, key: str) -> bytes:
        """Read the stored object, raising FileNotFoundError if absent."""

    @abstractmethod
    def open_download(self, key: str) -> AbstractAsyncContextManager[Path | AsyncIterator[bytes]]:
        """Provide a local path or a managed byte stream for a download."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete the object if it exists."""

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check whether the key exists."""

    @abstractmethod
    async def get_size(self, key: str) -> int:
        """Return the stored size in bytes."""

    @abstractmethod
    async def check_ready(self) -> None:
        """Raise if the configured storage is unavailable."""

    def generate_key(
        self, tenant_id: str, document_id: str, version: int, filename: str
    ) -> str:
        return f"tenants/{tenant_id}/documents/{document_id}/v{version}/{filename}"
