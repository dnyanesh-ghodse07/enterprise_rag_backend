"""Bound multipart uploads before FastAPI parses or spools their bodies."""

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from app.api.errors import error_response


class UploadLimitMiddleware:
    def __init__(self, app: ASGIApp, prefix: str, file_limit: int) -> None:
        self.app = app
        self.documents_path = f"{prefix}/documents/"
        self.body_limit = file_limit + 1024 * 1024  # Multipart headers and form fields.

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        path = scope["path"].removeprefix(scope.get("root_path", ""))
        route = path.removeprefix(self.documents_path).rstrip("/")
        if not path.startswith(self.documents_path) or not (
            route == "upload" or route.endswith("/versions")
        ):
            await self.app(scope, receive, send)
            return

        content_length = Headers(scope=scope).get("content-length")
        if content_length is not None:
            try:
                length = int(content_length)
                if length < 0:
                    raise ValueError
            except ValueError:
                await error_response(
                    400, message="Send a valid Content-Length header."
                )(scope, receive, send)
                return
            if length > self.body_limit:
                await error_response(413)(scope, receive, send)
                return

        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.body_limit:
                    raise HTTPException(status_code=413)
            return message

        await self.app(scope, bounded_receive, send)
