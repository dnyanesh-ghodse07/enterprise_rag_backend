"""Persist processing claims and enforce unique document versions."""

import sqlalchemy as sa

from alembic import op

revision = "8ad6f53d91c2"
down_revision = "4fbfc7831def"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("refresh_tokens", sa.Column("session_id", sa.Uuid(), nullable=True))
    op.execute("""
        WITH RECURSIVE sessions AS (
            SELECT token.id, token.id AS session_id, token.replaced_by_id
            FROM refresh_tokens token WHERE NOT EXISTS (
                SELECT 1 FROM refresh_tokens preceding WHERE preceding.replaced_by_id = token.id
            )
            UNION
            SELECT token.id, sessions.session_id, token.replaced_by_id
            FROM refresh_tokens token JOIN sessions ON token.id = sessions.replaced_by_id
        )
        UPDATE refresh_tokens token SET session_id = sessions.session_id
        FROM sessions WHERE token.id = sessions.id
    """)
    op.execute("UPDATE refresh_tokens SET session_id = id WHERE session_id IS NULL")
    op.alter_column("refresh_tokens", "session_id", nullable=False)
    op.create_index("ix_refresh_tokens_session_id", "refresh_tokens", ["session_id"])
    # Preserve the canonical version and give any pre-existing duplicate rows new numbers.
    op.execute("""
        WITH ranked AS (
            SELECT v.id, v.document_id, v.version_number,
                   row_number() OVER (
                       PARTITION BY v.document_id, v.version_number
                       ORDER BY (v.version_number = d.current_version
                                 AND v.storage_key = d.storage_key) DESC,
                                v.created_at DESC, v.id DESC
                   ) AS position,
                   greatest(d.current_version, max(v.version_number) OVER (
                       PARTITION BY v.document_id
                   )) AS latest
            FROM document_versions v JOIN documents d ON d.id = v.document_id
        ), recovered AS (
            SELECT id, latest + row_number() OVER (
                PARTITION BY document_id ORDER BY version_number, id
            ) AS version_number
            FROM ranked WHERE position > 1
        )
        UPDATE document_versions v SET version_number = recovered.version_number
        FROM recovered WHERE v.id = recovered.id
    """)
    op.create_unique_constraint(
        "uq_document_versions_number", "document_versions", ["document_id", "version_number"]
    )
    op.create_index("ix_document_versions_storage_key", "document_versions", ["storage_key"])
    op.add_column("jobs", sa.Column("document_version", sa.Integer()))
    op.add_column("jobs", sa.Column("available_at", sa.DateTime(timezone=True)))
    op.add_column("jobs", sa.Column("lease_until", sa.DateTime(timezone=True)))
    op.add_column("jobs", sa.Column("claim_id", sa.Uuid()))
    op.execute("""
        UPDATE jobs SET document_version = documents.current_version
        FROM documents
        WHERE jobs.document_id = documents.id AND jobs.tenant_id = documents.tenant_id
          AND jobs.status IN ('queued', 'processing', 'retrying')
    """)
    op.execute("UPDATE jobs SET status = 'queued' WHERE status = 'processing'")


def downgrade() -> None:
    op.drop_column("jobs", "claim_id")
    op.drop_column("jobs", "lease_until")
    op.drop_column("jobs", "available_at")
    op.drop_column("jobs", "document_version")
    op.drop_index("ix_document_versions_storage_key", table_name="document_versions")
    op.drop_constraint("uq_document_versions_number", "document_versions", type_="unique")
    op.drop_index("ix_refresh_tokens_session_id", table_name="refresh_tokens")
    op.drop_column("refresh_tokens", "session_id")
