"""
Authentication API endpoints.

ENDPOINTS:
  POST /api/v1/auth/register  → Create account + organization
  POST /api/v1/auth/login     → Authenticate and get tokens
  POST /api/v1/auth/refresh   → Exchange refresh token for new tokens
  POST /api/v1/auth/logout    → Revoke refresh token
  GET  /api/v1/auth/me        → Get current user info
  POST /api/v1/auth/invitations/preview → Show who invited you (public, token in body)
  POST /api/v1/auth/accept-invite       → Join a tenant via invitation (public)

DESIGN PRINCIPLES:
- Thin routes: validate input, call service, format output
- No business logic in routes
- Consistent error responses
- OpenAPI documentation with examples
"""

from fastapi import APIRouter, Depends, status, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser
from app.core.database import get_session
from app.schemas.auth import (
    MessageResponse,
    TokenRefresh,
    TokenResponse,
    UserLogin,
    UserRegister,
    UserResponse,
    PasswordChange
)
from app.schemas.invitation import InvitationAccept, InvitationPreview, InvitationTokenBody
from app.services.auth_service import AuthService
from app.services.invitation_service import InvitationService

router = APIRouter()


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new account and organization",
    description=(
        "Creates a new organization (tenant) and the first admin user. "
        "Returns access and refresh tokens for immediate authentication."
    ),
    responses={
        201: {"description": "Account created successfully"},
        422: {"description": "Validation error (duplicate email/slug, weak password)"},
    },
)
async def register(
    data: UserRegister,
    db: AsyncSession = Depends(get_session),
) -> TokenResponse:
    """
    Register a new user and organization.
    
    This endpoint is PUBLIC (no authentication required).
    It creates both a tenant and the first admin user.
    
    REQUEST BODY:
    {
        "email": "alice@acme.com",
        "password": "MyStr0ngP@ssword!",
        "full_name": "Alice Johnson",
        "tenant": {
            "name": "Acme Corporation",
            "slug": "acme-corp"
        }
    }
    
    RESPONSE:
    {
        "access_token": "eyJhbGciOiJIUzI1NiJ9...",
        "refresh_token": "eyJhbGciOiJIUzI1NiJ9...",
        "token_type": "bearer",
        "expires_in": 1800
    }
    """
    service = AuthService(db)
    return await service.register(data)


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Login with email and password",
    description="Authenticates a user and returns access and refresh tokens.",
    responses={
        200: {"description": "Login successful"},
        401: {"description": "Invalid credentials"},
    },
)
async def login(
    request: Request,
    data: UserLogin,
    db: AsyncSession = Depends(get_session),
) -> TokenResponse:
    """
    Authenticate and receive tokens.
    
    REQUEST:
    {
        "email": "alice@acme.com",
        "password": "MyStr0ngP@ssword!"
    }
    
    RESPONSE:
    {
        "access_token": "eyJ...",
        "refresh_token": "eyJ...",
        "token_type": "bearer",
        "expires_in": 1800
    }
    
    SECURITY NOTES:
    - Returns same error for "user not found" and "wrong password"
    - Rate limiting should be applied to this endpoint (Day 14)
    - Consider adding CAPTCHA after N failed attempts
    """
    service = AuthService(db)
    return await service.login(
        data.email, 
        data.password,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Refresh access token",
    description=(
        "Exchange a valid refresh token for new access and refresh tokens. "
        "The old refresh token is immediately invalidated (rotation)."
    ),
    responses={
        200: {"description": "Tokens refreshed successfully"},
        401: {"description": "Invalid or expired refresh token"},
    },
)
async def refresh_token(
    request: Request,
    data: TokenRefresh,
    db: AsyncSession = Depends(get_session),
) -> TokenResponse:
    """
    Refresh tokens using token rotation.
    
    REQUEST:
    {
        "refresh_token": "eyJ..."
    }
    
    RESPONSE:
    {
        "access_token": "eyJ... (NEW)",
        "refresh_token": "eyJ... (NEW, old one is revoked)",
        "token_type": "bearer",
        "expires_in": 1800
    }
    """
    service = AuthService(db)
    return await service.refresh_token(
        data.refresh_token,
        ip_address=request.client.host if request.client else None,
    )


@router.post(
    "/logout",
    response_model=MessageResponse,
    summary="Log out of the current session",
    description="Revokes the token session presented by the client.",
    responses={
        200: {"description": "Logged out successfully"},
    },
)
async def logout(
    data: TokenRefresh,
    db: AsyncSession = Depends(get_session),
) -> MessageResponse:
    """Revoke the session attached to the supplied refresh token."""
    service = AuthService(db)
    await service.logout(data.refresh_token)
    return MessageResponse(
        message="Successfully logged out",
        detail="Session revoked.",
    )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user information",
    description="Returns the profile of the currently authenticated user.",
    responses={
        200: {"description": "User profile"},
        401: {"description": "Not authenticated"},
    },
)
async def get_me(user: CurrentUser) -> UserResponse:
    """
    Get the current authenticated user's profile.
    
    This endpoint demonstrates:
    1. Protected route (requires valid JWT)
    2. CurrentUser dependency (auto-resolves user from JWT)
    3. Response model (UserResponse excludes password)
    
    The 'user' parameter is injected by get_current_user dependency.
    If the JWT is invalid, this function NEVER executes.
    """
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.value,
        is_active=user.is_active,
        tenant_id=user.tenant_id,
        tenant_name=user.tenant.name if user.tenant else None,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )

@router.post(
    "/change-password",
    response_model=MessageResponse,
    summary="Change current password",
        responses={
        200: {"description": "Password changed"},
        401: {"description": "Not authenticated"},
    },
)
async def change_password(user: CurrentUser, data: PasswordChange, db: AsyncSession = Depends(get_session),) -> None:
    services = AuthService(db)
    await services.change_password(user, data.current_password, data.new_password)

    return MessageResponse(
        message='Password Changed Successfully !',
        description=''
    )


@router.post(
    "/invitations/preview",
    response_model=InvitationPreview,
    summary="Preview an invitation",
    description=(
        "Public. Returns the organization, email and role for a valid invitation token. "
        "The token is sent in the body (not the URL) so it stays out of access logs."
    ),
    responses={400: {"description": "Invitation invalid, used, revoked or expired"}},
)
async def preview_invitation(
    data: InvitationTokenBody,
    db: AsyncSession = Depends(get_session),
) -> InvitationPreview:
    return await InvitationService(db).preview(data.token)


@router.post(
    "/accept-invite",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Accept an invitation and join the organization",
    description=(
        "Public. Creates the user in the invitation's tenant with the invitation's role "
        "and returns tokens, like /register."
    ),
    responses={
        400: {"description": "Invitation invalid, used, revoked or expired"},
        422: {"description": "Weak password or email already registered"},
    },
)
async def accept_invitation(
    data: InvitationAccept,
    db: AsyncSession = Depends(get_session),
) -> TokenResponse:
    return await InvitationService(db).accept(data)
