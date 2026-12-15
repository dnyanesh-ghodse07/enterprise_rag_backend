"""Agent tools read only the active documents of their own tenant."""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.core.agent.builtin_tools import create_tool_registry
from app.models import Document, Tenant

pytestmark = pytest.mark.integration


@pytest.fixture
def list_documents(db_session, test_user, monkeypatch):
    """Return the list_documents tool handler bound to the test tenant."""
    monkeypatch.setattr("app.core.agent.builtin_tools.SearchService", MagicMock())
    registry = create_tool_registry(db_session, test_user["tenant"].id)
    return registry.get("list_documents").handler


def _document(title, tenant_id, **fields):
    return Document(
        title=title,
        filename=f"{title}.txt",
        mime_type="text/plain",
        file_size=5,
        storage_key=f"{uuid4()}.txt",
        checksum="0" * 64,
        tenant_id=tenant_id,
        **fields,
    )


async def test_list_documents_excludes_deleted_and_other_tenants(
    list_documents, db_session, test_user
):
    other_tenant = Tenant(name="Other Organization", slug=f"other-{uuid4().hex}")
    db_session.add(other_tenant)
    await db_session.flush()
    tenant_id = test_user["tenant"].id
    db_session.add_all(
        [
            _document("Travel Policy", tenant_id),
            _document("Deleted Memo", tenant_id, is_active=False),
            _document("Competitor Secrets", other_tenant.id),
        ]
    )
    await db_session.flush()

    assert await list_documents() == (
        "Available documents (1):\n• Travel Policy (text/plain, 0.0MB, v1)"
    )


async def test_list_documents_when_all_are_deleted(list_documents, db_session, test_user):
    db_session.add(_document("Deleted Memo", test_user["tenant"].id, is_active=False))
    await db_session.flush()

    assert await list_documents() == "No documents have been uploaded yet."


async def test_list_documents_reports_the_full_total(list_documents, db_session, test_user):
    tenant_id = test_user["tenant"].id
    db_session.add_all([_document(f"Document {i}", tenant_id) for i in range(51)])
    await db_session.flush()

    result = await list_documents()

    assert result.splitlines()[0] == "Available documents (51, showing the 50 most recent):"
    assert result.count("\n• ") == 50
