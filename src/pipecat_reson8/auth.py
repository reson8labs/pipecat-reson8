#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 credentials: API key, access token, token provider, or none (self-hosted)."""

import inspect
import os
from collections.abc import Awaitable, Callable

from pipecat_reson8.version import __version__

TokenProvider = Callable[[], Awaitable[str] | str]


class Reson8Auth:
    """Builds the ``Authorization`` header for Reson8 requests.

    Pick one:

    - ``api_key``: server-side use. Falls back to ``RESON8_API_KEY``.
    - ``token_provider``: a function (sync or async) returning a short-lived
      access token. Called on every connection and request, so reconnects
      always use a fresh token. Use this where the API key must not be present.
    - ``access_token``: a fixed access token. Tokens expire after 10 minutes,
      so a reconnect after that is refused; prefer ``token_provider``.
    - ``self_hosted=True``: ignore ``RESON8_API_KEY``. Explicit credentials
      are still sent, for example to an authenticated gateway.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        self_hosted: bool = False,
    ) -> None:
        """Initialize the credentials.

        Raises:
            ValueError: With no credentials and ``self_hosted`` unset.
        """
        self.self_hosted = self_hosted
        self._token_provider = token_provider
        self._access_token = access_token
        self._api_key = None
        if not token_provider and not access_token:
            self._api_key = api_key or (None if self_hosted else os.getenv("RESON8_API_KEY"))
        if not (self._api_key or access_token or token_provider or self_hosted):
            raise ValueError(
                "Reson8 needs credentials: pass api_key=... or set RESON8_API_KEY, pass "
                "token_provider=... or access_token=..., or set self_hosted=True"
            )

    @property
    def has_credentials(self) -> bool:
        """Whether requests carry authorization, without calling a token provider."""
        return bool(self._token_provider or self._access_token or self._api_key)

    @property
    def api_key(self) -> str | None:
        """The API key, when authenticating with one."""
        return self._api_key

    async def headers(self) -> dict[str, str]:
        """Headers for a websocket upgrade or HTTP request."""
        headers = {"User-Agent": f"pipecat-reson8/{__version__}"}
        if self._token_provider:
            token = self._token_provider()
            if inspect.isawaitable(token):
                token = await token
            headers["Authorization"] = f"Bearer {token}"
        elif self._access_token:
            headers["Authorization"] = f"Bearer {self._access_token}"
        elif self._api_key:
            headers["Authorization"] = f"ApiKey {self._api_key}"
        return headers
