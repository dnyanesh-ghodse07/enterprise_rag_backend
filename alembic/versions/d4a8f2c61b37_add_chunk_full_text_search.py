"""Add a full-text search column and index to document chunks."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "d4a8f2c61b37"
down_revision = "c7e1a9d4f210"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # PostgreSQL fills existing rows, which locks the table while it is rewritten.
    op.add_column(
        "document_chunks",
        sa.Column(
            "content_tsv",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', content)", persisted=True),
            nullable=True,
            comment="Searchable words of the content, maintained by PostgreSQL",
        ),
    )
    op.create_index(
        "ix_document_chunks_content_tsv",
        "document_chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_document_chunks_content_tsv", table_name="document_chunks")
    op.drop_column("document_chunks", "content_tsv")
