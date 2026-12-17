from io import BytesIO
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from app.config import Settings
from app.core.storage.local import LocalStorage
from app.core.storage.s3 import S3Storage
from app.core.vector_store import SearchResult, SearchResults
from app.models import Document, DocumentVersion, Job, Tenant
from app.services.search_service import SearchService


@pytest.fixture(params=["local", "neon"])
def document_storage(request, tmp_path):
    if request.param == "local":
        yield LocalStorage(str(tmp_path))
        return

    storage = S3Storage(
        Settings(
            storage_backend="s3",
            s3_bucket_name="documents",
            s3_endpoint_url="https://br-example.storage.c-2.us-east-2.aws.neon.tech",
            s3_region="us-east-2",
            s3_access_key="test-access-key",
            s3_secret_key="test-secret-key",
        )
    )
    data = BytesIO(b"hello")
    with Stubber(storage.client) as stub:
        for key in ("owned.txt", "other.txt"):
            stub.add_response(
                "put_object",
                {},
                {
                    "Bucket": "documents",
                    "Key": key,
                    "Body": b"hello",
                    "ContentType": "application/octet-stream",
                },
            )
        stub.add_response(
            "head_object",
            {"ContentLength": 5},
            {"Bucket": "documents", "Key": "owned.txt"},
        )
        stub.add_response(
            "get_object",
            {"Body": StreamingBody(data, 5)},
            {"Bucket": "documents", "Key": "owned.txt"},
        )
        yield storage
        stub.assert_no_pending_responses()
    assert data.closed


async def test_download_and_job_access_require_active_tenant_document(
    client,
    auth_headers,
    db_session,
    test_user,
    monkeypatch,
    document_storage,
):
    storage = document_storage
    monkeypatch.setattr("app.api.v1.documents.get_storage", lambda: storage)
    monkeypatch.setattr("app.services.document_service.get_storage", lambda: storage)
    other_tenant = Tenant(name="Other Organization", slug=f"other-{uuid4().hex}")
    db_session.add(other_tenant)
    await db_session.flush()
    owner = test_user["user"]
    documents = [
        Document(
            title=title,
            filename=f"{title}.txt",
            mime_type="text/plain",
            file_size=5,
            storage_key=f"{title}.txt",
            checksum="0" * 64,
            tenant_id=tenant_id,
            uploaded_by=owner.id,
        )
        for title, tenant_id in (("owned", owner.tenant_id), ("other", other_tenant.id))
    ]
    db_session.add_all(documents)
    await db_session.flush()
    owned, other = documents
    db_session.add_all(
        [
            DocumentVersion(
                document_id=document.id,
                version_number=1,
                storage_key=document.storage_key,
                file_size=5,
                mime_type="text/plain",
                checksum="0" * 64,
                uploaded_by=owner.id,
            )
            for document in documents
        ]
    )
    foreign_job = Job(
        tenant_id=other.tenant_id,
        document_id=other.id,
        user_id=owner.id,
        document_version=1,
        job_type="document_processing",
    )
    db_session.add(foreign_job)
    await db_session.flush()
    for document in documents:
        await storage.save(document.storage_key, b"hello")

    download = await client.get(f"/api/v1/documents/{owned.id}/download", headers=auth_headers)
    assert download.status_code == 200
    assert download.json()["download_url"] == "/api/v1/documents/files/owned.txt"
    response = await client.get(download.json()["download_url"], headers=auth_headers)
    assert (response.status_code, response.content) == (200, b"hello")
    if isinstance(storage, LocalStorage):
        partial = await client.get(
            download.json()["download_url"], headers={**auth_headers, "Range": "bytes=1-2"}
        )
        assert (partial.status_code, partial.content) == (206, b"el")
    assert (
        await client.get("/api/v1/documents/files/other.txt", headers=auth_headers)
    ).status_code == 404
    assert (
        await client.get(f"/api/v1/jobs/{foreign_job.id}", headers=auth_headers)
    ).status_code == 404
    assert (
        await client.post(f"/api/v1/jobs/process/{other.id}", headers=auth_headers)
    ).status_code == 404

    first = await client.post(f"/api/v1/jobs/process/{owned.id}", headers=auth_headers)
    second = await client.post(f"/api/v1/jobs/process/{owned.id}", headers=auth_headers)
    assert first.status_code == second.status_code == 202
    assert first.json()["job_id"] == second.json()["job_id"]

    archive = await client.delete(f"/api/v1/documents/{owned.id}", headers=auth_headers)
    assert archive.status_code == 200
    assert (
        await client.get("/api/v1/documents/files/owned.txt", headers=auth_headers)
    ).status_code == 404


async def test_vector_search_checks_archival_and_current_version(
    db_session, test_user, monkeypatch
):
    tenant_id = test_user["user"].tenant_id
    active = Document(
        tenant_id=tenant_id,
        title="Current",
        filename="active.txt",
        mime_type="text/plain",
        file_size=1,
        storage_key="active",
        checksum="0" * 64,
        current_version=2,
    )
    archived = Document(
        tenant_id=tenant_id,
        title="Archive",
        filename="archived.txt",
        mime_type="text/plain",
        file_size=1,
        storage_key="archive",
        checksum="0" * 64,
        is_active=False,
    )
    db_session.add_all([active, archived])
    await db_session.flush()
    from app.models.document_chunk import DocumentChunk

    current = DocumentChunk(
        document_id=active.id,
        tenant_id=tenant_id,
        version=2,
        chunk_index=0,
        content="bounded context",
        token_count=2,
        checksum="0" * 64,
    )
    db_session.add(current)
    await db_session.flush()
    hits = [
        SearchResult(str(uuid4()), str(archived.id), str(tenant_id), "archived", 0.99),
        SearchResult(str(uuid4()), str(active.id), str(tenant_id), "old version", 0.98, version=1),
        SearchResult(
            str(uuid4()),
            str(active.id),
            str(tenant_id),
            "unpublished",
            0.97,
            version=2,
            metadata={"canonical_chunk": True},
        ),
        SearchResult(
            str(current.id),
            str(active.id),
            str(tenant_id),
            current.content,
            0.90,
            version=2,
            metadata={"canonical_chunk": True},
        ),
    ]
    qdrant = AsyncMock()
    qdrant.search.return_value = SearchResults(hits, "", len(hits))
    monkeypatch.setattr("app.services.search_service.QdrantService", lambda: qdrant)

    results = await SearchService(db_session).vector_search([0.1], tenant_id, limit=1)
    assert [hit.chunk_id for hit in results.results] == [str(current.id)]


async def test_concurrent_uploads_create_distinct_versions(engine, tmp_path):
    from asyncio import gather

    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.models import User, UserRole
    from app.services.document_service import DocumentService

    storage = LocalStorage(str(tmp_path))
    factory = async_sessionmaker(engine, expire_on_commit=False)
    suffix = uuid4().hex
    async with factory.begin() as db:
        tenant = Tenant(name="Versions", slug=f"versions-{suffix}")
        db.add(tenant)
        await db.flush()
        user = User(
            tenant_id=tenant.id,
            role=UserRole.EDITOR,
            email=f"{suffix}@example.com",
            full_name="Editor",
            hashed_password="unused",
        )
        document = Document(
            title="Original",
            filename="document.txt",
            mime_type="text/plain",
            file_size=5,
            storage_key="original.txt",
            checksum="0" * 64,
            tenant_id=tenant.id,
        )
        db.add_all([user, document])
        await db.flush()
        db.add(
            DocumentVersion(
                document_id=document.id,
                version_number=1,
                storage_key=document.storage_key,
                file_size=5,
                mime_type="text/plain",
                checksum="0" * 64,
                uploaded_by=user.id,
            )
        )

    async def upload(content: bytes):
        async with factory() as db:
            return await DocumentService(db, storage).upload_new_version(
                document.id,
                content,
                "document.txt",
                "text/plain",
                user,
            )

    results = await gather(upload(b"Revision A"), upload(b"Revision B"))
    assert sorted(result.version_number for result in results) == [2, 3]
    async with factory() as db:
        current = await db.get(Document, document.id)
        assert current.current_version == 3
        versions = await DocumentService(db, storage).get_versions(document.id, tenant.id)
        assert [version.version_number for version in versions] == [3, 2, 1]
