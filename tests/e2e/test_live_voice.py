"""Voice calls through a real Pipecat bot, transcribed live by Reson8."""

import re
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from live_bot import Caller, Credentials, run_call
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_stop import NormalizedMatch

from pipecat_reson8 import (
    Reson8Client,
    Reson8PrerecordedSTTService,
    Reson8RealtimeSTTService,
    Reson8TurnsSTTService,
)

pytestmark = pytest.mark.e2e

MakeSTT = Callable[[Credentials, Reson8Client], STTService]


@dataclass(frozen=True)
class Scenario:
    name: str
    caller: Caller
    make_stt: MakeSTT
    local_vad: bool = False
    reson8_turns: bool = False


def turns_with_token(credentials: Credentials, reson8: Reson8Client) -> STTService:
    async def fresh_token() -> str:
        return (await reson8.create_access_token()).access_token

    return Reson8TurnsSTTService(
        token_provider=fresh_token,
        base_url=credentials.base_url,
        enable_eager_end_of_turn=True,
        settings=Reson8TurnsSTTService.Settings(language=Language.EN),
    )


def turns_phone(credentials: Credentials, reson8: Reson8Client) -> STTService:
    return Reson8TurnsSTTService(
        api_key=credentials.api_key,
        base_url=credentials.base_url,
        sample_rate=8000,
        enable_eager_end_of_turn=True,
        settings=Reson8TurnsSTTService.Settings(language=Language.EN),
    )


def turns_vad(credentials: Credentials, reson8: Reson8Client) -> STTService:
    return Reson8TurnsSTTService(
        api_key=credentials.api_key,
        base_url=credentials.base_url,
        vad_force_turn_endpoint=True,
        settings=Reson8TurnsSTTService.Settings(language=Language.EN),
    )


def realtime(credentials: Credentials, reson8: Reson8Client) -> STTService:
    return Reson8RealtimeSTTService(
        api_key=credentials.api_key,
        base_url=credentials.base_url,
        settings=Reson8RealtimeSTTService.Settings(language=Language.EN),
    )


def prerecorded_flash(credentials: Credentials, reson8: Reson8Client) -> STTService:
    return Reson8PrerecordedSTTService(
        api_key=credentials.api_key,
        base_url=credentials.base_url,
        settings=Reson8PrerecordedSTTService.Settings(model="rumble-2-flash", language=Language.EN),
    )


SCENARIOS = [
    Scenario("turns-web", "web", turns_with_token, reson8_turns=True),
    Scenario("turns-phone", "phone", turns_phone, reson8_turns=True),
    Scenario("turns-vad", "web", turns_vad, local_vad=True),
    Scenario("realtime", "web", realtime, local_vad=True),
    Scenario("prerecorded-flash", "web", prerecorded_flash, local_vad=True),
]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
async def test_both_turns_are_transcribed_and_answered(
    scenario: Scenario, credentials: Credentials, reson8: Reson8Client
):
    stt = scenario.make_stt(credentials, reson8)
    timeline = await run_call(stt, caller=scenario.caller, local_vad=scenario.local_vad)
    print(timeline.render(scenario.name))

    assert timeline.texts("error") == []

    users = timeline.texts("user")
    assert len(users) >= 2
    assert re.search(r"thoughts.*hope", users[0], re.IGNORECASE | re.DOTALL)
    assert not re.search(r"express", users[0], re.IGNORECASE)
    assert re.search(r"express.*life", " ".join(users[1:]), re.IGNORECASE | re.DOTALL)

    replies = [r.removeprefix("You said: ") for r in timeline.texts("reply")]
    assert len(replies) == len(users)
    assert all(NormalizedMatch().matches(r, u) for r, u in zip(replies, users, strict=True))
    assert timeline.texts("interrupted") == []

    for before in timeline.kinds_before_each("user"):
        assert "final" in before
        if scenario.reson8_turns:
            assert "interim" in before
