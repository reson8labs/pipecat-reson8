"""Reson8's REST endpoints, called live through Reson8Client."""

import re

import pytest
from live_bot import FIXTURE, Credentials
from pipecat.transcriptions.language import Language

from pipecat_reson8 import Reson8Client

pytestmark = pytest.mark.e2e

BOTH_UTTERANCES = re.compile(r"thoughts.*hope.*express.*life", re.IGNORECASE | re.DOTALL)


@pytest.mark.parametrize("model", ["rumble-2", "rumble-2-flash"])
async def test_transcribe_file(model: str, reson8: Reson8Client):
    transcript = await reson8.transcribe(FIXTURE, model=model, language=Language.EN)
    print(f"{model}: {transcript.text}")
    assert BOTH_UTTERANCES.search(transcript.text)


async def test_access_token_authenticates(credentials: Credentials, reson8: Reson8Client):
    token = await reson8.create_access_token()
    assert token.expires_in > 0
    async with Reson8Client(
        access_token=token.access_token, base_url=credentials.base_url
    ) as client:
        transcript = await client.transcribe(FIXTURE, model="rumble-2-flash")
    assert BOTH_UTTERANCES.search(transcript.text)
