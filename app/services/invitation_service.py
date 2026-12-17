"""
Invitation service: how an admin brings new users into their tenant.

RULES:
- Only admins create, list or revoke invitations (enforced by the route dependency).
- tenant_id always comes from the admin (on create) or the stored invitation
  (on accept). The invitee can never choose a tenant or a role.
- Raw tokens are returned once on creation; only their SHA-256 hash is stored.
- Re-inviting the same email replaces any pending invite for that tenant.
"""

import logging
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.exceptions import NotFoundError, RioAIError, ValidationError
from app.core.security import hash_password, hash_token
from app.models import Invitation, User, UserRole
from app.schemas.auth import TokenResponse
from app.schemas.invitation import (
    InvitationAccept,
    InvitationCreate,
    InvitationCreatedResponse,
    InvitationPreview,
    InvitationResponse,
)
from app.services.auth_service import AuthService

logger = logging.getLogger(__name__)
settings = get_settings()


class InvalidInvitationError(RioAIError):
    """One generic error for unknown, expired, revoked or used tokens (no oracle)."""

    def __init__(self) -> None:
        super().__init__(
            message="This invitation link is invalid or has expired. Ask your admin for a new one.",
            code="INVITATION_INVALID",
            status_code=400,
        )


def _to_response(invitation: Invitation) -> InvitationResponse:
    return InvitationResponse(
        id=invitation.id,
        email=invitation.email,
        role=invitation.role.value,
        status=invitation.status,
        expires_at=invitation.expires_at,
        created_at=invitation.created_at,
        accepted_at=invitation.accepted_at,
        invited_by_name=invitation.invited_by.full_name if invitation.invited_by else None,
    )


class InvitationService:
    def __init__(self, db: AsyncSession):
        self.db = db

    # ─── Admin side ───────────────────────────────────────────

    async def create(self, admin: User, data: InvitationCreate) -> InvitationCreatedResponse:
        if await self._email_registered(data.email):
            raise ValidationError(
                message="A user with this email already exists",
                details={"field": "email"},
            )

        now = datetime.now(timezone.utc)

        # Re-invite: revoke any still-pending invitation for this email in this tenant.
        pending = await self.db.execute(
            select(Invitation).where(
                Invitation.tenant_id == admin.tenant_id,
                Invitation.email == data.email,
                Invitation.accepted_at.is_(None),
                Invitation.revoked_at.is_(None),
            )
        )
        for old in pending.scalars():
            old.revoked_at = now

        token = secrets.token_urlsafe(32)
        invitation = Invitation(
            tenant_id=admin.tenant_id,
            email=data.email,
            role=UserRole(data.role),
            token_hash=hash_token(token),
            invited_by_id=admin.id,
            expires_at=now + timedelta(days=settings.invitation_expire_days),
        )
        self.db.add(invitation)
        await self.db.flush()
        await self.db.refresh(invitation)
        await self.db.commit()

        logger.info(
            "tenant.invitation.created",
            extra={
                "invitation_id": invitation.id,
                "tenant_id": admin.tenant_id,
                "invited_by": admin.id,
                "role": data.role,
            },
        )
        return InvitationCreatedResponse(**_to_response(invitation).model_dump(), token=token)

    async def list_for_tenant(self, admin: User) -> list[InvitationResponse]:
        result = await self.db.execute(
            select(Invitation)
            .where(Invitation.tenant_id == admin.tenant_id)
            .order_by(Invitation.created_at.desc())
            .limit(200)
        )
        return [_to_response(inv) for inv in result.scalars()]

    async def revoke(self, admin: User, invitation_id: UUID) -> None:
        result = await self.db.execute(
            select(Invitation)
            .where(Invitation.id == invitation_id, Invitation.tenant_id == admin.tenant_id)
            .with_for_update()
        )
        invitation = result.scalar_one_or_none()
        if invitation is None:
            raise NotFoundError("Invitation", invitation_id)
        if not invitation.is_pending:
            raise ValidationError(message=f"Invitation is already {invitation.status}")

        invitation.revoked_at = datetime.now(timezone.utc)
        await self.db.commit()
        logger.info(
            "tenant.invitation.revoked",
            extra={
                "invitation_id": invitation.id,
                "tenant_id": admin.tenant_id,
                "revoked_by": admin.id,
            },
        )

    # ─── Invitee side (public, token-authenticated) ───────────

    async def preview(self, token: str) -> InvitationPreview:
        invitation = await self._get_pending(token, lock=False)
        return InvitationPreview(
            email=invitation.email,
            role=invitation.role.value,
            tenant_name=invitation.tenant.name,
            expires_at=invitation.expires_at,
        )

    async def accept(self, data: InvitationAccept) -> TokenResponse:
        # Row lock makes accepting the same token twice impossible.
        invitation = await self._get_pending(data.token, lock=True)

        if await self._email_registered(invitation.email):
            raise ValidationError(
                message="An account with this email already exists. Sign in instead.",
                details={"field": "email"},
            )

        user = User(
            email=invitation.email,
            full_name=data.full_name.strip(),
            hashed_password=hash_password(data.password),
            tenant_id=invitation.tenant_id,
            role=invitation.role,
        )
        self.db.add(user)
        try:
            await self.db.flush()
        except IntegrityError:
            # Lost a race with a concurrent registration of the same email.
            await self.db.rollback()
            raise ValidationError(
                message="An account with this email already exists. Sign in instead.",
                details={"field": "email"},
            )

        invitation.accepted_at = datetime.now(timezone.utc)
        user.last_login_at = invitation.accepted_at
        tokens = await AuthService(self.db).issue_session(user)
        await self.db.commit()

        logger.info(
            "tenant.invitation.accepted",
            extra={
                "invitation_id": invitation.id,
                "tenant_id": invitation.tenant_id,
                "user_id": user.id,
            },
        )
        return tokens

    # ─── Helpers ──────────────────────────────────────────────

    async def _get_pending(self, token: str, *, lock: bool) -> Invitation:
        query = select(Invitation).where(Invitation.token_hash == hash_token(token))
        if lock:
            query = query.with_for_update(of=Invitation)
        invitation = (await self.db.execute(query)).scalar_one_or_none()
        if invitation is None or not invitation.is_pending or not invitation.tenant.is_active:
            raise InvalidInvitationError()
        return invitation

    async def _email_registered(self, email: str) -> bool:
        result = await self.db.execute(
            select(User.id).where(func.lower(User.email) == email.lower())
        )
        return result.first() is not None
