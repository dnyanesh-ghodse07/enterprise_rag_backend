---
name: db-migration
description: Create, review and verify an Alembic migration for this backend without touching a remote database. Use when changing SQLAlchemy models, adding tables, columns, indexes or enums, or fixing migration errors.
---

# Create a database migration

The configured `DATABASE_URL` may point to a remote database. Pass `-x local_only=true` to every Alembic command that connects: it stops unless the host is localhost. If it stops, tell the user. Do not remove the flag or change `.env`.

1. **Change the model** in `app/models/`. Import new models in `app/models/__init__.py`, or autogenerate will not see them.
2. **Bring the local database up to date.** Run `make db-up` if PostgreSQL is not running, then:

   ```bash
   APP_ENV=local uv run --locked alembic -x local_only=true upgrade head
   ```

3. **Generate the migration:**

   ```bash
   APP_ENV=local uv run --locked alembic -x local_only=true revision --autogenerate -m "add widgets table"
   ```

4. **Review the file.** Autogenerate gets these wrong:
   - A rename appears as a drop and an add, which loses data. Use `op.alter_column(..., new_column_name=...)`.
   - A new non-null column fails on tables with rows. Add a `server_default`, or add it as nullable, backfill, then set `nullable=False`.
   - Reusing an existing enum type needs `postgresql.ENUM(..., create_type=False)`; see `c7e1a9d4f210_create_invitations_table.py`.
   - Dropping a table leaves its enum type behind. Drop the type in `downgrade` if this migration created it.
   - Changes to enum values are not detected. Write them by hand.
   - Backfills use SQL through `op.execute`. Do not import application models, which will change later.
5. **Test both directions** on the local database:

   ```bash
   APP_ENV=local uv run --locked alembic -x local_only=true upgrade head
   APP_ENV=local uv run --locked alembic -x local_only=true downgrade -1
   APP_ENV=local uv run --locked alembic -x local_only=true upgrade head
   APP_ENV=local uv run --locked alembic -x local_only=true check
   ```

   If the downgrade would delete existing local data, ask before running it. `check` should report `No new upgrade operations detected.`
6. **Run the integration tests.** They apply every migration to an empty schema: `APP_ENV=testing uv run --locked pytest tests/integration`.

`alembic heads` must show one head. If merging branches produced two, point the newer uncommitted migration's `down_revision` at the other head.

Do not run `make db-migrate` or migrate a deployed database unless the user asks. Migrations run before the new API version is deployed, so the old version must keep working against the new schema. Split removals and renames across releases, and tell the user when a migration needs this.
