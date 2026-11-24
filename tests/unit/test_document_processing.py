from unittest.mock import AsyncMock
from uuid import uuid4

from app.core.storage.local import LocalStorage
from app.models.document import Document
from app.services.embedding_service import ChunkEmbeddingService


async def test_process_and_embed_reports_missing_source_file(monkeypatch, tmp_path):
    document = Document(
        id=uuid4(),
        tenant_id=uuid4(),
        filename="report.md",
        mime_type="text/markdown",
        file_size=10,
        storage_key="missing/report.md",
    )
    storage = LocalStorage(str(tmp_path))
    monkeypatch.setattr("app.core.processing.pipeline.get_storage", lambda: storage)
    db = AsyncMock()
    db.scalar.return_value = document

    result = await ChunkEmbeddingService(db).embed_and_process(document.id, document.tenant_id)

    assert result == {
        "success": False,
        "error": "The source file is missing from storage. Restore it or upload a new version.",
    }
    db.rollback.assert_awaited_once()
    db.commit.assert_not_awaited()
