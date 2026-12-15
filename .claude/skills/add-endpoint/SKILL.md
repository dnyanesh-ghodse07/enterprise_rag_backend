---
name: add-endpoint
description: Add or extend an API endpoint in this FastAPI backend, covering the schema, service, route, access control, rate limits and tests. Use when asked to add a route, endpoint, CRUD resource or API feature.
---

# Add an endpoint

Use collections as the reference: `app/schemas/collection.py`, `app/services/collection_service.py` and `app/api/v1/collections.py`.

1. **Settle the contract.** Decide the path, method, minimum role, status code and failure codes. If the request does not say who may call it, use `CurrentUser` for reads and `EditorUser` for writes, and tell the user what you chose.
2. **Model.** If the data needs a new table or column, use the `db-migration` skill first.
3. **Schemas** in `app/schemas/`. Use separate create, update and response models. Bound strings and lists with `Field` limits. Update fields are optional; use `model_dump(exclude_unset=True)` when the difference between omitted and null matters.
4. **Service** in `app/services/`. Take `tenant_id` as an argument, filter every query on it, raise exceptions from `app/core/exceptions.py`, and commit once at the end.
5. **Route** in `app/api/v1/`:

   ```python
   @router.post(
       "",
       response_model=WidgetResponse,
       status_code=status.HTTP_201_CREATED,
       summary="Create a widget",
   )
   async def create_widget(
       data: WidgetCreate,
       user: EditorUser,
       db: AsyncSession = Depends(get_session),
   ) -> WidgetResponse:
       """Create a widget for the current tenant."""
       return await WidgetService(db).create_widget(data, user)
   ```

   Add a tenant rate limit if it calls OpenAI or processes documents. Register a new router in `app/api/router.py`.
6. **Tests** in `tests/integration/`. Cover success, no token (401), a role that is too low (403), invalid input (422), and another tenant's record (404). Skip cases that do not apply.
7. **Verify** with the `run-tests` skill.

In the summary, give the method, path, required role and any new error codes, since the frontend in `../frontend` depends on them.
