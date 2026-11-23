"""Private object storage using the S3 API."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import BinaryIO

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from botocore.response import StreamingBody
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from app.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.storage.base import StorageBackend


@contextmanager
def _storage_errors(action: str, *, key: str | None = None) -> Iterator[None]:
    try:
        yield
    except ClientError as exc:
        if key is not None and exc.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(key) from exc
        raise ExternalServiceError("object storage", action) from exc
    except BotoCoreError as exc:
        raise ExternalServiceError("object storage", action) from exc


class S3Storage(StorageBackend):
    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket_name
        endpoint = settings.s3_endpoint_url or None
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"} if endpoint else None,
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                connect_timeout=3,
                read_timeout=30,
                retries={"mode": "standard", "total_max_attempts": 3},
            ),
        )

    async def save(self, key: str, content: bytes | BinaryIO) -> str:
        with _storage_errors("Upload failed"):
            await run_in_threadpool(
                self.client.put_object,
                Bucket=self.bucket,
                Key=key,
                Body=content,
                ContentType="application/octet-stream",
            )
        return key

    @asynccontextmanager
    async def _open_object(self, key: str) -> AsyncIterator[StreamingBody]:
        with _storage_errors("Download failed", key=key):
            response = await run_in_threadpool(self.client.get_object, Bucket=self.bucket, Key=key)
        body = response["Body"]
        try:
            yield body
        finally:
            await run_in_threadpool(body.close)

    @asynccontextmanager
    async def open_download(self, key: str) -> AsyncIterator[AsyncIterator[bytes]]:
        async with self._open_object(key) as body:
            yield iterate_in_threadpool(body.iter_chunks(64 * 1024))

    async def get(self, key: str) -> bytes:
        async with self._open_object(key) as body:
            with _storage_errors("Download failed"):
                return await run_in_threadpool(body.read)

    async def delete(self, key: str) -> None:
        with _storage_errors("Delete failed"):
            await run_in_threadpool(self.client.delete_object, Bucket=self.bucket, Key=key)

    async def exists(self, key: str) -> bool:
        try:
            await self.get_size(key)
        except FileNotFoundError:
            return False
        return True

    async def get_size(self, key: str) -> int:
        with _storage_errors("Could not read object metadata", key=key):
            metadata = await run_in_threadpool(self.client.head_object, Bucket=self.bucket, Key=key)
        return metadata["ContentLength"]

    async def check_ready(self) -> None:
        with _storage_errors("Bucket is unavailable"):
            await run_in_threadpool(self.client.list_objects_v2, Bucket=self.bucket, MaxKeys=1)
