"""Store the citations of assistant messages so chat history can show them."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "e3f7b1a9c254"
down_revision = "d4a8f2c61b37"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Nullable, so existing rows are not rewritten; older answers have no stored sources.
    op.add_column(
        "messages",
        sa.Column(
            "sources",
            postgresql.JSONB(),
            nullable=True,
            comment="Citations shown with the answer; index matches [n] in content",
        ),
    )


def downgrade() -> None:
    op.drop_column("messages", "sources")
