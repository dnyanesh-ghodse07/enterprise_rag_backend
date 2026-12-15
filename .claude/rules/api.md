---
paths:
  - "app/api/**/*.py"
  - "app/schemas/**/*.py"
---

# API routes and schemas

- Keep routes thin: build the service with the request's session, call one method, return its result. Queries and business rules belong in `app/services/`.
- Choose access with the type aliases in `app/api/deps.py`: `CurrentUser` for reads, `EditorUser` for changes to content, `AdminUser` for managing members. A route without one of these is public.
- Pass `user.tenant_id` to the service. Request schemas must not accept `tenant_id`, `user_id` or `created_by`.
- Routes that call OpenAI or process documents need a tenant limit: `dependencies=[Depends(limit_user_work)]`, `limit_editor_work` for editor routes, or `limit_upload` for uploads.
- Declare literal paths before parameterized ones in the same router (`/stats` before `/{document_id}`).
- Response schemas list fields explicitly. Never return `hashed_password`, `token_hash` or `storage_key`.
- Wrap every `StreamingResponse` event generator in `stream_with_errors`.
