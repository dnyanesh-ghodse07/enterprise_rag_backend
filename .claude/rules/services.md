---
paths:
  - "app/services/**/*.py"
---

# Services

- Every query on tenant-owned data filters on `tenant_id`, including lookups by primary key, counts, joins, updates and deletes. Filter each joined tenant-owned table too.
- When a request supplies the ID of a related record (such as `collection_id`), check that it belongs to the tenant before storing it.
- Return `NotFoundError` for another tenant's record, so callers cannot tell that it exists.
- Documents and collections are soft-deleted. Filter on `is_active`, and delete by setting it to false.
- `get_session` does not commit. Use `flush()` to get generated IDs and commit once, when the whole operation has succeeded.
- Raise exceptions from `app/core/exceptions.py`, not `HTTPException`. `NotFoundError(resource="Document", ...)` derives the public code `DOCUMENT_NOT_FOUND` from `resource`, so use a single word or underscores and do not rename existing ones.
- Lazy loading fails under async SQLAlchemy. Load relationships in the query, for example with `selectinload`.
- Run blocking or CPU-heavy work with `asyncio.to_thread`. Job workers share the API's event loop.
