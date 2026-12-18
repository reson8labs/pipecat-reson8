#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 errors, with the status code Pipecat uses to classify them."""

import contextlib

import aiohttp
from websockets.exceptions import InvalidStatus

_STATUS_HINTS = {
    400: "invalid parameter or unknown custom_model_id",
    401: "missing or invalid credentials",
    402: "credit limit exceeded",
    404: "not found",
    413: "audio too large or too long",
    429: "concurrent connection limit exceeded",
    503: "temporarily unavailable",
}

# Websocket close reasons Reson8 documents, for readable logs.
CLOSE_REASONS = {
    "internal_error": "unexpected server failure",
    "internal_timeout": "an internal service didn't recover in time",
    "try_again_later": "temporarily unavailable",
    "message_backlog": "the client didn't read messages for 10 seconds",
}


class Reson8Error(Exception):
    """An error response from the Reson8 API.

    Attributes:
        status_code: HTTP status. Pipecat classifies the error from it (401 as
            authentication, 402 as quota, and so on).
        code: Reson8's machine-readable ``code``, e.g. ``audio_too_long``.
        detail: Reson8's explanation, when it gave one.
        retry_after: Seconds to wait before retrying, from ``Retry-After``.
    """

    def __init__(
        self,
        status_code: int,
        code: str | None = None,
        detail: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Initialize the error."""
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.retry_after = retry_after
        reason = detail or code or _STATUS_HINTS.get(status_code) or "no reason given"
        label = f" {code}" if code and code != reason else ""
        super().__init__(f"Reson8 API error (HTTP {status_code}{label}): {reason}")


async def error_from_response(response: aiohttp.ClientResponse) -> Reson8Error:
    """Build a ``Reson8Error`` from an HTTP error response (RFC 7807 body)."""
    code = detail = None
    with contextlib.suppress(Exception):
        body = await response.json(content_type=None)
        if isinstance(body, dict):
            code = body.get("code")
            detail = body.get("detail") or body.get("title")
    retry_after = None
    with contextlib.suppress(ValueError):
        retry_after = float(response.headers.get("Retry-After", ""))
    return Reson8Error(response.status, code, detail, retry_after)


def describe_refusal(exception: Exception) -> str | None:
    """Describe Reson8 refusing a websocket upgrade, if that is what failed.

    Reson8 gives the reason in the ``X-Error-Message`` response header.
    """
    if isinstance(exception, InvalidStatus):
        status = exception.response.status_code
        reason = exception.response.headers.get("X-Error-Message")
        detail = reason or _STATUS_HINTS.get(status) or "no reason given"
        return f"Reson8 refused the connection (HTTP {status}): {detail}"
    return None
