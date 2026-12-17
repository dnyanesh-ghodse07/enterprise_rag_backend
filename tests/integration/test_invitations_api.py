"""
Integration tests for the tenant invitation flow and member management.

Covers:
- Admin invites → invitee previews → accepts → lands in the admin's tenant with the invited role
- Tokens are single-use, revocable, expire, and re-inviting replaces the old link
- Non-admins cannot invite; admins cannot touch other tenants or demote themselves
- Deactivating a member kills their sessions
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.security import create_access_token, hash_password, hash_token
from app.models import Invitation, Tenant, User, UserRole

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PASSWORD = "Str0ngPassword"


async def _invite(client: AsyncClient, headers: dict, email="bob@example.com", role="editor"):
    res = await client.post(
        "/api/v1/users/invitations", json={"email": email, "role": role}, headers=headers
    )
    assert res.status_code == 201, res.text
    return res.json()


async def _accept(client: AsyncClient, token: str, name="Bob"):
    return await client.post(
        "/api/v1/auth/accept-invite",
        json={"token": token, "full_name": name, "password": PASSWORD},
    )


async def _make_user(db_session, tenant_id, email, role=UserRole.VIEWER) -> tuple[User, dict]:
    user = User(
        id=uuid4(),
        email=email,
        hashed_password=hash_password(PASSWORD),
        full_name=email.split("@")[0],
        tenant_id=tenant_id,
        role=role,
    )
    db_session.add(user)
    await db_session.flush()
    token = create_access_token(user_id=user.id, tenant_id=tenant_id, role=role.value)
    return user, {"Authorization": f"Bearer {token}"}


class TestInviteAndAccept:
    async def test_full_flow_joins_admins_tenant_with_invited_role(
        self, client: AsyncClient, auth_headers, test_user, db_session
    ):
        invite = await _invite(client, auth_headers, email="Bob@Example.com", role="editor")
        assert invite["status"] == "pending"
        assert invite["email"] == "bob@example.com"
        assert invite["invited_by_name"] == "Test User"
        token = invite["token"]

        # Only the hash is stored
        stored = (await db_session.execute(select(Invitation))).scalar_one()
        assert stored.token_hash == hash_token(token) and stored.token_hash != token

        preview = await client.post("/api/v1/auth/invitations/preview", json={"token": token})
        assert preview.status_code == 200
        assert preview.json()["tenant_name"] == "Test Corp"
        assert preview.json()["role"] == "editor"

        res = await _accept(client, token)
        assert res.status_code == 201, res.text
        access = res.json()["access_token"]

        me = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access}"})
        assert me.status_code == 200
        assert me.json()["tenant_id"] == test_user["tenant_id"]
        assert me.json()["role"] == "editor"
        assert me.json()["email"] == "bob@example.com"

        # Invitee can now log in normally
        login = await client.post(
            "/api/v1/auth/login", json={"email": "bob@example.com", "password": PASSWORD}
        )
        assert login.status_code == 200

        listed = await client.get("/api/v1/users/invitations", headers=auth_headers)
        assert listed.json()[0]["status"] == "accepted"
        assert "token" not in listed.json()[0]

    async def test_token_is_single_use(self, client: AsyncClient, auth_headers):
        token = (await _invite(client, auth_headers))["token"]
        assert (await _accept(client, token)).status_code == 201

        again = await _accept(client, token, name="Mallory")
        assert again.status_code == 400
        assert again.json()["error"]["code"] == "INVITATION_INVALID"

    async def test_unknown_token_rejected(self, client: AsyncClient):
        res = await _accept(client, "x" * 43)
        assert res.status_code == 400
        res = await client.post("/api/v1/auth/invitations/preview", json={"token": "x" * 43})
        assert res.status_code == 400

    async def test_expired_token_rejected(self, client: AsyncClient, auth_headers, db_session):
        token = (await _invite(client, auth_headers))["token"]
        inv = (await db_session.execute(select(Invitation))).scalar_one()
        inv.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        await db_session.flush()

        assert (await _accept(client, token)).status_code == 400

    async def test_revoked_token_rejected(self, client: AsyncClient, auth_headers):
        invite = await _invite(client, auth_headers)
        res = await client.delete(f"/api/v1/users/invitations/{invite['id']}", headers=auth_headers)
        assert res.status_code == 200
        assert (await _accept(client, invite["token"])).status_code == 400

        # Revoking twice is a validation error
        res = await client.delete(f"/api/v1/users/invitations/{invite['id']}", headers=auth_headers)
        assert res.status_code == 422

    async def test_reinvite_replaces_old_link(self, client: AsyncClient, auth_headers):
        first = await _invite(client, auth_headers)
        second = await _invite(client, auth_headers)

        assert (await _accept(client, first["token"])).status_code == 400
        assert (await _accept(client, second["token"])).status_code == 201

    async def test_cannot_invite_existing_user(self, client: AsyncClient, auth_headers, test_user):
        res = await client.post(
            "/api/v1/users/invitations",
            json={"email": test_user["email"].upper(), "role": "viewer"},
            headers=auth_headers,
        )
        assert res.status_code == 422
        assert res.json()["error"]["details"]["field"] == "email"

    async def test_weak_password_rejected(self, client: AsyncClient, auth_headers):
        token = (await _invite(client, auth_headers))["token"]
        res = await client.post(
            "/api/v1/auth/accept-invite",
            json={"token": token, "full_name": "Bob", "password": "weakpassword"},
        )
        assert res.status_code == 422

    async def test_inactive_tenant_invite_rejected(
        self, client: AsyncClient, auth_headers, test_user, db_session
    ):
        token = (await _invite(client, auth_headers))["token"]
        test_user["tenant"].is_active = False
        await db_session.flush()
        assert (await _accept(client, token)).status_code == 400


class TestInvitationAuthorization:
    @pytest.mark.parametrize("role", [UserRole.VIEWER, UserRole.EDITOR])
    async def test_non_admin_cannot_invite_or_list(
        self, client: AsyncClient, test_user, db_session, role
    ):
        _, headers = await _make_user(
            db_session, test_user["tenant"].id, f"{role.value}@example.com", role
        )
        res = await client.post(
            "/api/v1/users/invitations", json={"email": "x@example.com"}, headers=headers
        )
        assert res.status_code == 403
        res = await client.get("/api/v1/users/invitations", headers=headers)
        assert res.status_code == 403

    async def test_unauthenticated_cannot_invite(self, client: AsyncClient):
        res = await client.post("/api/v1/users/invitations", json={"email": "x@example.com"})
        assert res.status_code == 401

    async def test_admin_cannot_see_or_revoke_other_tenants_invites(
        self, client: AsyncClient, auth_headers, db_session
    ):
        invite = await _invite(client, auth_headers)

        other = Tenant(id=uuid4(), name="Other Corp", slug="other-corp")
        db_session.add(other)
        await db_session.flush()
        _, other_headers = await _make_user(db_session, other.id, "eve@other.com", UserRole.ADMIN)

        assert (await client.get("/api/v1/users/invitations", headers=other_headers)).json() == []
        res = await client.delete(
            f"/api/v1/users/invitations/{invite['id']}", headers=other_headers
        )
        assert res.status_code == 404


class TestMemberManagement:
    async def test_admin_changes_role(
        self, client: AsyncClient, auth_headers, test_user, db_session
    ):
        member, _ = await _make_user(db_session, test_user["tenant"].id, "m@example.com")
        res = await client.patch(
            f"/api/v1/users/{member.id}", json={"role": "editor"}, headers=auth_headers
        )
        assert res.status_code == 200
        assert res.json()["role"] == "editor"

    async def test_deactivate_revokes_sessions(
        self, client: AsyncClient, auth_headers, test_user, db_session
    ):
        member, _ = await _make_user(db_session, test_user["tenant"].id, "m@example.com")
        login = await client.post(
            "/api/v1/auth/login", json={"email": "m@example.com", "password": PASSWORD}
        )
        member_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        assert (await client.get("/api/v1/auth/me", headers=member_headers)).status_code == 200

        res = await client.patch(
            f"/api/v1/users/{member.id}", json={"is_active": False}, headers=auth_headers
        )
        assert res.status_code == 200
        assert res.json()["is_active"] is False

        assert (await client.get("/api/v1/auth/me", headers=member_headers)).status_code == 401
        refresh = await client.post(
            "/api/v1/auth/refresh", json={"refresh_token": login.json()["refresh_token"]}
        )
        assert refresh.status_code == 401

    async def test_admin_cannot_change_self(self, client: AsyncClient, auth_headers, test_user):
        res = await client.patch(
            f"/api/v1/users/{test_user['id']}", json={"role": "viewer"}, headers=auth_headers
        )
        assert res.status_code == 422

    async def test_admin_cannot_update_other_tenant_member(
        self, client: AsyncClient, auth_headers, db_session
    ):
        other = Tenant(id=uuid4(), name="Other Corp", slug="other-corp")
        db_session.add(other)
        await db_session.flush()
        stranger, _ = await _make_user(db_session, other.id, "s@other.com")

        res = await client.patch(
            f"/api/v1/users/{stranger.id}", json={"role": "admin"}, headers=auth_headers
        )
        assert res.status_code == 404

    async def test_non_admin_cannot_update_members(
        self, client: AsyncClient, test_user, db_session
    ):
        _, headers = await _make_user(
            db_session, test_user["tenant"].id, "ed@example.com", UserRole.EDITOR
        )
        res = await client.patch(
            f"/api/v1/users/{test_user['id']}", json={"role": "viewer"}, headers=headers
        )
        assert res.status_code == 403
