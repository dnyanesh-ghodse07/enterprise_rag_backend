"""Shared response format for API failures."""

import json
import logging
from collections.abc import AsyncIterator, Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import CognixError
from app.schemas.common import ErrorDetails, ErrorResponse

logger = logging.getLogger(__name__)

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Request validation failed"},
    "default": {"model": ErrorResponse, "description": "API error"},
}

_STATUS_ERRORS = {
    400: ("BAD_REQUEST", "Check the request format and try again."),
    401: ("AUTHENTICATION_REQUIRED", "Sign in and send a valid Bearer access token."),
    403: ("FORBIDDEN", "You do not have permission to perform this action."),
    404: ("NOT_FOUND", "The requested resource could not be found. Check the URL and try again."),
    405: ("METHOD_NOT_ALLOWED", "Use an HTTP method listed in the Allow response header."),
    413: ("PAYLOAD_TOO_LARGE", "The upload is too large. Choose a smaller file and try again."),
    416: ("RANGE_NOT_SATISFIABLE", "The requested byte range is outside the file."),
    422: ("VALIDATION_ERROR", "Check the request fields and try again."),
    429: ("RATE_LIMIT_EXCEEDED", "Rate limit exceeded. Wait before retrying."),
    500: ("INTERNAL_ERROR", "An unexpected error occurred. Please try again later."),
    502: ("EXTERNAL_SERVICE_ERROR", "A required service failed. Please try again later."),
    503: ("SERVICE_UNAVAILABLE", "The service is temporarily unavailable. Try again later."),
}


def error_payload(
    status_code: int,
    *,
    code: str | None = None,
    message: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the same error envelope for JSON responses and stream events."""
    default = _STATUS_ERRORS.get(status_code)
    if default is None:
        try:
            status = HTTPStatus(status_code)
        except ValueError:
            default = ("HTTP_ERROR", "The request failed.")
        else:
            default = (status.name, f"{status.phrase}.")
    default_code, default_message = default
    return ErrorResponse(
        error=ErrorDetails(
            code=code or default_code,
            message=message or default_message,
            details=details or {},
        )
    ).model_dump(mode="json")


def error_response(
    status_code: int,
    *,
    code: str | None = None,
    message: str | None = None,
    details: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Return a structured error, preserving any protocol-specific headers."""
    return JSONResponse(
        error_payload(status_code, code=code, message=message, details=details),
        status_code=status_code,
        headers=headers,
    )


def _exception_payload(
    exc: Exception,
) -> tuple[int, dict[str, Any], Mapping[str, str] | None]:
    if isinstance(exc, CognixError):
        if exc.status_code >= 500:
            logger.error("API operation failed (%s)", exc.code, exc_info=exc)
        payload = error_payload(
            exc.status_code, code=exc.code, message=exc.message, details=exc.details
        )
        return exc.status_code, payload, None

    if isinstance(exc, HTTPException):
        headers = Headers(exc.headers)
        details = {}
        if exc.status_code == 429:
            retry_after = headers.get("retry-after", "")
            if retry_after.isdecimal():
                details["retry_after_seconds"] = int(retry_after)
        message = None
        if isinstance(exc.detail, str):
            phrase = HTTPStatus(exc.status_code).phrase if exc.status_code in HTTPStatus else ""
            if exc.detail not in ("Not authenticated", phrase):
                message = exc.detail
        elif exc.detail is not None:
            details["reason"] = exc.detail
        return (
            exc.status_code,
            error_payload(exc.status_code, message=message, details=details),
            exc.headers,
        )

    logger.error("Unhandled API error", exc_info=exc)
    return 500, error_payload(500), None


async def handle_api_exception(request: Request, exc: Exception) -> Response:
    if isinstance(exc, HTTPException) and exc.status_code < 400:
        return await http_exception_handler(request, exc)
    status_code, payload, headers = _exception_payload(exc)
    return JSONResponse(payload, status_code=status_code, headers=headers)


async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    issues = [
        {"location": error["loc"], "code": error["type"], "message": error["msg"]}
        for error in exc.errors()
    ]
    return error_response(422, details={"fields": issues})


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(CognixError, handle_api_exception)
    app.add_exception_handler(HTTPException, handle_api_exception)
    app.add_exception_handler(RequestValidationError, handle_validation_error)


class ApiErrorMiddleware:
    """Format failures outside FastAPI's endpoint exception handlers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False
        replaced = False

        async def send_with_errors(message: Message) -> None:
            nonlocal started, replaced
            if replaced:
                return
            if message["type"] == "http.response.start":
                started = True
                status_code = message["status"]
                headers = Headers(raw=message.get("headers", []))
                # FileResponse generates its own plain-text errors for invalid Range headers.
                if status_code >= 400 and headers.get("content-type", "").startswith("text/plain"):
                    code = explanation = None
                    if status_code == 400 and "range" in Headers(scope=scope):
                        code = "INVALID_RANGE"
                        explanation = "Send a valid Range header using the bytes unit."
                    response = error_response(
                        status_code,
                        code=code,
                        message=explanation,
                        headers={
                            key: value
                            for key, value in headers.items()
                            if key not in {"content-type", "content-length"}
                        },
                    )
                    replaced = True
                    await response(scope, receive, send)
                    return
            await send(message)

        try:
            await self.app(scope, receive, send_with_errors)
        except Exception as exc:
            if started:
                raise
            response = await handle_api_exception(Request(scope), exc)
            await response(scope, receive, send)


class ApiCORSMiddleware(CORSMiddleware):
    def preflight_response(self, request_headers: Headers) -> Response:
        response = super().preflight_response(request_headers)
        if response.status_code < 400:
            return response
        return error_response(
            response.status_code,
            code="CORS_PREFLIGHT_REJECTED",
            message=response.body.decode(),
            headers={
                key: value
                for key, value in response.headers.items()
                if key not in {"content-type", "content-length"}
            },
        )


async def stream_with_errors(events: AsyncIterator[str]) -> AsyncIterator[str]:
    """Send a terminal error event when an SSE response has already started."""
    try:
        async for event in events:
            yield event
    except Exception as exc:  # noqa: BLE001 - handles any failure after the SSE headers are sent
        _, payload, _ = _exception_payload(exc)
        yield f"data: {json.dumps({'type': 'error', **payload})}\n\n"
