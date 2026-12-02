"""
Invitation model: lets a tenant admin bring new users into their tenant.

FLOW:
  1. Admin creates an invitation (email + role). A random token is generated,
     only its SHA-256 hash is stored, and the raw token is shown to the admin once.
  2. The invitee opens /accept-invite?token=..., picks a name and password.
  3. A User is created in the invitation's tenant with the invitation's role.

SECURITY:
- tenant_id and role come from this row, never from the invitee's request.
- Tokens are single-use (accepted_at), revocable (revoked_at) and expire.
"""

from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import DateTime, Enum, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import BaseModel
from app.models.user import UserRole

if TYPE_CHECKING:
    from app.models.tenant import Tenant
    from app.models.user import User


class Invitation(BaseModel):
    __tablename__ = "invitations"

    tenant_id: Mapped[UUID] = mapped_column(
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Tenant the invitee will join",
    )
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="Email address the invitation was sent to (lowercased)",
    )
    role: Mapped[UserRole] = mapped_column(
        Enum(
            UserRole,
            name="user_role",
            values_callable=lambda enum_class: [e.value for e in enum_class],
            create_type=False,
        ),
        nullable=False,
        comment="Role the invitee gets on acceptance",
    )
    token_hash: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False,
        index=True,
        comment="SHA-256 hash of the invitation token",
    )
    invited_by_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        comment="Admin who created the invitation",
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    accepted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    tenant: Mapped["Tenant"] = relationship("Tenant", lazy="selectin")
    invited_by: Mapped["User | None"] = relationship("User", lazy="selectin")

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) > self.expires_at

    @property
    def is_pending(self) -> bool:
        return self.accepted_at is None and self.revoked_at is None and not self.is_expired

    @property
    def status(self) -> str:
        if self.accepted_at is not None:
            return "accepted"
        if self.revoked_at is not None:
            return "revoked"
        if self.is_expired:
            return "expired"
        return "pending"

    def __repr__(self) -> str:
        return f"<Invitation(id={self.id}, email={self.email}, tenant_id={self.tenant_id}, status={self.status})>"
