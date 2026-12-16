"""Keyword search uses PostgreSQL full-text search."""

from uuid import uuid4

import pytest

from app.models import Document, Tenant
from app.models.document_chunk import DocumentChunk
from app.services.search_service import SearchService

pytestmark = pytest.mark.integration

TRAVEL_TEXT = "Meals have a daily limit of 50 euros while on travel."


@pytest.fixture
def tenant_id(test_user):
    return test_user["tenant"].id


@pytest.fixture
def add_chunk(db_session):
    """Create a document with one chunk and return the chunk."""

    async def _add_chunk(tenant_id, content, *, title="Policy", chunk_version=1, **document_fields):
        document = Document(
            title=title,
            filename="policy.txt",
            mime_type="text/plain",
            file_size=1,
            storage_key=f"{uuid4()}.txt",
            checksum="0" * 64,
            tenant_id=tenant_id,
            **document_fields,
        )
        db_session.add(document)
        await db_session.flush()
        chunk = DocumentChunk(
            document_id=document.id,
            tenant_id=tenant_id,
            version=chunk_version,
            chunk_index=0,
            content=content,
            token_count=1,
            checksum="0" * 64,
        )
        db_session.add(chunk)
        await db_session.flush()
        return chunk

    return _add_chunk


@pytest.fixture
def search_ids(db_session, tenant_id):
    """Return the IDs of the matching chunks, best first."""

    async def _search_ids(query, **options):
        results = await SearchService(db_session).keyword_search(query, tenant_id, **options)
        return [result.chunk_id for result in results.results]

    return _search_ids


async def test_matches_words_that_are_apart(db_session, tenant_id, add_chunk):
    chunk = await add_chunk(tenant_id, TRAVEL_TEXT, title="Travel Policy")
    await add_chunk(tenant_id, "Office opening hours.")

    results = await SearchService(db_session).keyword_search("travel meal limit", tenant_id)

    assert [result.chunk_id for result in results.results] == [str(chunk.id)]
    assert results.results[0].document_title == "Travel Policy"


async def test_long_question_matches_when_some_words_are_missing(
    tenant_id, add_chunk, search_ids
):
    chunk = await add_chunk(tenant_id, "Policy HR-2024-17 covers trips.")
    await add_chunk(tenant_id, "Office opening hours.")

    question = "What is the maximum reimbursement for policy HR-2024-17 when going abroad?"

    assert await search_ids(question) == [str(chunk.id)]


async def test_prefers_chunks_with_every_word(tenant_id, add_chunk, search_ids):
    chunk = await add_chunk(tenant_id, TRAVEL_TEXT)
    await add_chunk(tenant_id, "Travel travel travel.")

    assert await search_ids("travel meal limit") == [str(chunk.id)]


async def test_exact_id_does_not_match_a_similar_id(tenant_id, add_chunk, search_ids):
    chunk = await add_chunk(tenant_id, "ERR-4021 means the payment timed out.")
    await add_chunk(tenant_id, "ERR-4022 means the card was declined.")

    assert await search_ids("What is ERR-4021?") == [str(chunk.id)]


async def test_excluded_words_do_not_match_everything(tenant_id, add_chunk, search_ids):
    await add_chunk(tenant_id, "Office opening hours.")

    assert await search_ids("missing words -hotel") == []


@pytest.mark.parametrize("query", ["the", "   ", "%", "'&|!"])
async def test_query_without_searchable_words_finds_nothing(
    tenant_id, add_chunk, search_ids, query
):
    await add_chunk(tenant_id, "The office is 100% open.")

    assert await search_ids(query) == []


async def test_hides_chunks_the_tenant_must_not_see(
    db_session, tenant_id, add_chunk, search_ids
):
    other_tenant = Tenant(name="Other Organization", slug=f"other-{uuid4().hex}")
    db_session.add(other_tenant)
    await db_session.flush()
    await add_chunk(other_tenant.id, TRAVEL_TEXT)
    await add_chunk(tenant_id, TRAVEL_TEXT, is_active=False)
    await add_chunk(tenant_id, TRAVEL_TEXT, chunk_version=1, current_version=2)

    assert await search_ids("travel meal limit") == []
    # Some words are missing here, so this covers the second attempt too
    assert await search_ids("travel meal limit abroad") == []


async def test_document_filter(tenant_id, add_chunk, search_ids):
    wanted = await add_chunk(tenant_id, TRAVEL_TEXT)
    other = await add_chunk(tenant_id, TRAVEL_TEXT)

    assert await search_ids("travel limit", document_ids=[wanted.document_id]) == [str(wanted.id)]
    assert set(await search_ids("travel limit", document_ids=[])) == {
        str(wanted.id),
        str(other.id),
    }
