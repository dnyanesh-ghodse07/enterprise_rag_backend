---
paths:
  - "app/models/**/*.py"
  - "alembic/**/*.py"
---

# Models and migrations

- Every model change needs a migration in the same change. Use the `db-migration` skill.
- Extend `BaseModel`, which supplies the UUIDv7 `id`, `created_at` and `updated_at`.
- Tenant-owned tables need `tenant_id` as a non-null, indexed foreign key to `tenants.id` with `ondelete="CASCADE"`.
- Use `DateTime(timezone=True)` and `datetime.now(UTC)`.
- Enums store lowercase values through `values_callable`; see `User.role`.
- Do not edit a committed migration. Add a new one.
