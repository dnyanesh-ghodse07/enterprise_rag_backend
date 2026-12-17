import logging
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import HTTPException, status
from sqlalchemy import select

from app.core.exceptions import NotFoundError, ValidationError
from app.models.user import User, UserRole
from app.schemas.invitation import MemberUpdate
from app.schemas.user import UserResponse
from app.services.auth_service import AuthService

logger = logging.getLogger(__name__)


class UserService:
    """
    USER SERVICE
    """

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_users(self, user):
        # is user admin
        if user.role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have enough permission",
            )

        result = await self.db.execute(
            select(User).where(User.tenant_id == user.tenant_id).order_by(User.created_at)
        )
        users = result.scalars().all()
        return [UserResponse.model_validate(user) for user in users]

    async def update_member(self, admin: User, user_id: UUID, data: MemberUpdate) -> UserResponse:
        """
        Change a member's role or active status. Admin-only (route enforces it).

        RULES:
        - Target must be in the admin's tenant (otherwise 404, no cross-tenant leak)
        - Admins cannot change their own role or deactivate themselves,
          which also guarantees a tenant always keeps at least one admin
        - Deactivating revokes all of the member's sessions immediately
        """
        result = await self.db.execute(
            select(User)
            .where(User.id == user_id, User.tenant_id == admin.tenant_id)
            .with_for_update(of=User)
        )
        member = result.scalar_one_or_none()
        if member is None:
            raise NotFoundError("User", user_id)

        if member.id == admin.id:
            raise ValidationError(message="You cannot change your own role or status")

        if data.role is not None:
            member.role = UserRole(data.role)

        if data.is_active is not None and data.is_active != member.is_active:
            member.is_active = data.is_active
            if not data.is_active:
                await AuthService(self.db).revoke_all_sessions(member.id)

        await self.db.commit()
        logger.info(
            "tenant.member.updated",
            extra={
                "tenant_id": admin.tenant_id,
                "user_id": member.id,
                "updated_by": admin.id,
                "role": member.role.value,
                "is_active": member.is_active,
            },
        )
        return UserResponse.model_validate(member)
