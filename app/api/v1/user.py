"""
Tenant member management.

ENDPOINTS (all admin-only except GET / which checks admin in the service):
  GET    /api/v1/users/                         → List members of my tenant
  PATCH  /api/v1/users/{user_id}                → Change a member's role / active status
  POST   /api/v1/users/invitations              → Invite someone to my tenant
  GET    /api/v1/users/invitations              → List invitations for my tenant
  DELETE /api/v1/users/invitations/{id}         → Revoke a pending invitation
"""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AdminUser, CurrentUser
from app.core.database import get_session
from app.schemas.auth import MessageResponse
from app.schemas.invitation import (
    InvitationCreate,
    InvitationCreatedResponse,
    InvitationResponse,
    MemberUpdate,
)
from app.schemas.user import UserResponse
from app.services.invitation_service import InvitationService
from app.services.user_service import UserService

router = APIRouter()


@router.get(
    "/",
    response_model=list[UserResponse],
    status_code=status.HTTP_200_OK,
    summary="Get all users",
    description="Get all users under tenant for the admin",
)
async def get_users(
    user: CurrentUser,
    db: AsyncSession = Depends(get_session),
) -> list[UserResponse]:
    service = UserService(db)
    result = await service.get_users(user)
    return result


@router.post(
    "/invitations",
    response_model=InvitationCreatedResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Invite a user to your organization",
    description=(
        "Creates a single-use invitation in the admin's tenant. The raw `token` is "
        "returned only in this response; build the link as `/accept-invite?token=<token>`."
    ),
)
async def create_invitation(
    data: InvitationCreate,
    admin: AdminUser,
    db: AsyncSession = Depends(get_session),
) -> InvitationCreatedResponse:
    return await InvitationService(db).create(admin, data)


@router.get(
    "/invitations",
    response_model=list[InvitationResponse],
    summary="List invitations for your organization",
)
async def list_invitations(
    admin: AdminUser,
    db: AsyncSession = Depends(get_session),
) -> list[InvitationResponse]:
    return await InvitationService(db).list_for_tenant(admin)


@router.delete(
    "/invitations/{invitation_id}",
    response_model=MessageResponse,
    summary="Revoke a pending invitation",
)
async def revoke_invitation(
    invitation_id: UUID,
    admin: AdminUser,
    db: AsyncSession = Depends(get_session),
) -> MessageResponse:
    await InvitationService(db).revoke(admin, invitation_id)
    return MessageResponse(message="Invitation revoked")


@router.patch(
    "/{user_id}",
    response_model=UserResponse,
    summary="Update a member's role or active status",
)
async def update_member(
    user_id: UUID,
    data: MemberUpdate,
    admin: AdminUser,
    db: AsyncSession = Depends(get_session),
) -> UserResponse:
    return await UserService(db).update_member(admin, user_id, data)
