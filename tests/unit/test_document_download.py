from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from app.core.exceptions import NotFoundError
from app.core.storage.local import LocalStorage
from app.models.document import Document
from app.models.document_version import DocumentVersion
from app.services.document_service import DocumentService


@pytest.mark.parametrize("file_exists", [True, False])
async def test_download_link_checks_requested_version_file(tmp_path, file_exists):
    document = Document(id=uuid4(), tenant_id=uuid4(), filename="current.md", current_version=2)
    version = DocumentVersion(
        document_id=document.id,
        version_number=1,
        storage_key="v1/original report.md",
        file_size=6,
        mime_type="text/markdown",
    )
    storage = LocalStorage(str(tmp_path))
    db = AsyncMock()
    db.execute.side_effect = [
        Mock(scalar_one_or_none=Mock(return_value=document)),
        Mock(scalar_one_or_none=Mock(return_value=version)),
    ]
    service = DocumentService(db, storage)

    if file_exists:
        await storage.save(version.storage_key, b"report")
        download = await service.get_download_url(document.id, document.tenant_id, version=1)
        assert download.download_url.endswith("/documents/files/v1/original%20report.md")
        assert download.filename == "original report.md"
    else:
        with pytest.raises(
            NotFoundError, match="File with identifier 'requested version' not found"
        ):
            await service.get_download_url(document.id, document.tenant_id, version=1)
