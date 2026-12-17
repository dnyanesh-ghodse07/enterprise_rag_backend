"""Request/response schemas for tenant invitations and member management."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.schemas.auth import validate_password_strength

RoleName = Literal["viewer", "editor", "admin"]


class InvitationCreate(BaseModel):
    email: EmailStr = Field(..., examples=["bob@acme.com"])
    role: RoleName = Field(default="viewer", description="Role granted when the invite is accepted")

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class InvitationResponse(BaseModel):
    id: UUID
    email: str
    role: str
    status: Literal["pending", "accepted", "revoked", "expired"]
    expires_at: datetime
    created_at: datetime
    accepted_at: datetime | None = None
    invited_by_name: str | None = None

    model_config = ConfigDict(from_attributes=True)


class InvitationCreatedResponse(InvitationResponse):
    """Returned only once, on creation: includes the raw token for the invite link."""

    token: str = Field(..., description="Raw invitation token. Not retrievable again.")


class InvitationPreview(BaseModel):
    """Public info shown on the accept page before the invitee signs up."""

    email: str
    role: str
    tenant_name: str
    expires_at: datetime


class InvitationTokenBody(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)


class InvitationAccept(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)
    full_name: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        return validate_password_strength(v)


class MemberUpdate(BaseModel):
    role: RoleName | None = None
    is_active: bool | None = None
