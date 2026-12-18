"""Live tests against Reson8: `uv run pytest -m e2e`, with RESON8_API_KEY set or in .env."""

import os
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from dotenv import dotenv_values
from live_bot import Credentials
from loguru import logger

from pipecat_reson8 import Reson8Client

if TYPE_CHECKING:
    from loguru import Message

ENV_FILE = Path(__file__).parents[2] / ".env"


def _setting(name: str) -> str | None:
    return os.environ.get(name) or dotenv_values(ENV_FILE).get(name) or None


@pytest.fixture(scope="session")
def credentials() -> Credentials:
    api_key = _setting("RESON8_API_KEY")
    if not api_key:
        pytest.fail("The e2e tests need RESON8_API_KEY, set or in .env", pytrace=False)
    return Credentials(api_key=api_key, base_url=_setting("RESON8_BASE_URL"))


@pytest.fixture(scope="session", autouse=True)
def log_level() -> None:
    logger.remove()
    logger.add(sys.stderr, level=os.environ.get("E2E_LOG_LEVEL", "WARNING"))


@pytest.fixture(autouse=True)
def no_key_in_logs(credentials: Credentials) -> Iterator[None]:
    """Fails the test if the API key shows up in a log line at any level."""
    leaks: set[str] = set()

    def find_key(message: "Message") -> None:
        if credentials.api_key in message:
            record = message.record
            leaks.add(f"{record['name']}:{record['function']}:{record['line']}")

    handler = logger.add(find_key, level="TRACE", format="{message} {extra}")
    yield
    logger.remove(handler)
    assert not leaks, f"The API key appeared in log lines from {sorted(leaks)}"


@pytest.fixture
async def reson8(credentials: Credentials) -> AsyncIterator[Reson8Client]:
    async with Reson8Client(api_key=credentials.api_key, base_url=credentials.base_url) as client:
        yield client
