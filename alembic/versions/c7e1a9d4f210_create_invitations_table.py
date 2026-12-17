"""Create invitations table for joining an existing tenant."""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "c7e1a9d4f210"
down_revision = "b54c2131930a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Reuse the user_role enum created by the initial schema.
    user_role = postgresql.ENUM("viewer", "editor", "admin", name="user_role", create_type=False)

    op.create_table(
        "invitations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Uuid(), nullable=False, comment="Tenant the invitee will join"),
        sa.Column(
            "email",
            sa.String(length=255),
            nullable=False,
            comment="Email address the invitation was sent to (lowercased)",
        ),
        sa.Column("role", user_role, nullable=False, comment="Role the invitee gets on acceptance"),
        sa.Column(
            "token_hash",
            sa.String(length=255),
            nullable=False,
            comment="SHA-256 hash of the invitation token",
        ),
        sa.Column(
            "invited_by_id", sa.Uuid(), nullable=True, comment="Admin who created the invitation"
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["invited_by_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_invitations_tenant_id", "invitations", ["tenant_id"])
    op.create_index("ix_invitations_email", "invitations", ["email"])
    op.create_index("ix_invitations_token_hash", "invitations", ["token_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_invitations_token_hash", table_name="invitations")
    op.drop_index("ix_invitations_email", table_name="invitations")
    op.drop_index("ix_invitations_tenant_id", table_name="invitations")
    op.drop_table("invitations")
