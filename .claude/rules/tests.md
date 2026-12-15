---
paths:
  - "tests/**/*.py"
---

# Tests

- `tests/unit/` must pass without any services. Tests using `client`, `db_session`, `test_user` or `auth_headers` need PostgreSQL: put them in `tests/integration/` with `pytestmark = pytest.mark.integration`.
- Do not use the `mock_openai` or `mock_qdrant` fixtures in `conftest.py`. They patch names that do not exist and fail during setup. Patch the name where it is used instead, for example `app.services.search_service.EmbeddingService`.
- Never call real OpenAI or Qdrant services.
- `test_user` is an admin. For viewer and editor cases, create a user as `_make_user` does in `tests/integration/test_invitations_api.py`.
- Cover tenant isolation for new tenant-owned data: a user from a second tenant must get a 404.
- For failures, assert the status and `response.json()["error"]["code"]`, not the message.
