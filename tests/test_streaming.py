"""Turns and realtime services in a real Pipecat pipeline against a fake Reson8."""

import asyncio
from urllib.parse import parse_qs, urlparse

import pytest
from fake_reson8 import fake_ws, send
from loguru import logger
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTUpdateSettingsFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from pipecat_reson8 import (
    Reson8ConfigError,
    Reson8RealtimeSTTService,
    Reson8STTService,
    Reson8TurnsSTTService,
)

SR = 16000


def audio(n: int, ms: int = 10, sr: int = SR):
    return [
        InputAudioRawFrame(audio=b"\x01\x00" * (sr * ms // 1000), sample_rate=sr, num_channels=1)
        for _ in range(n)
    ]


def of(frames, cls):
    return [f for f in frames if isinstance(f, cls)]


def transcripts(frames):
    return [(f.text, f.finalized) for f in frames if isinstance(f, TranscriptionFrame)]


def query(rec, i=0):
    return {k: v[0] for k, v in parse_qs(urlparse(rec.paths[i]).query).items()}


# ---------------------------------------------------------------------------
# Turns
# ---------------------------------------------------------------------------


def turn_script(candidates):
    """turn_start on audio 1, then candidates at given audio counts, turn_end after last."""

    async def script(ws, event, rec):
        kind, n = event
        if kind != "audio":
            return
        if n == 1:
            await send(ws, type="turn_start")
        for at, text in candidates:
            if n == at:
                await send(ws, type="turn_end_candidate", text=text, language="en")
        if n == candidates[-1][0]:
            await send(ws, type="turn_end")

    return script


async def test_turns_defaults_and_full_turn():
    script = turn_script([(4, "hello there"), (8, "hello there friend")])
    async with fake_ws(script) as (url, rec):
        stt = Reson8STTService(api_key="test-key", base_url=url)
        down, _ = await run_test(stt, frames_to_send=[*audio(20), SleepFrame(sleep=0.4)])

    q = query(rec)
    assert urlparse(rec.paths[0]).path == "/v1/speech-to-text/turns"
    assert q["model"] == "rumble-2"
    assert q["encoding"] == "pcm_s16le"
    assert q["sample_rate"] == "16000"
    assert q["include_language"] == "true"
    # No unset parameters reach Reson8.
    assert "phrases" not in q
    assert "eager_turn_probability" not in q
    assert rec.headers[0]["Authorization"] == "ApiKey test-key"
    assert rec.headers[0]["User-Agent"].startswith("pipecat-reson8/")
    # 10 ms frames batched to >= 20 ms messages.
    assert rec.min_message >= SR * 2 * 20 // 1000

    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["hello there friend"]
    assert finals[0].finalized
    assert finals[0].language == Language.EN
    assert [f.text for f in of(down, InterimTranscriptionFrame)] == [
        "hello there",
        "hello there friend",
    ]
    assert len(of(down, ProposedUserStartedSpeakingFrame)) == 1
    assert len(of(down, ProposedUserStoppedSpeakingFrame)) == 1
    assert not of(down, EagerTranscriptionFrame)  # eager is opt-in


async def test_turns_eager_changed_candidate_cancels_unchanged_keeps():
    script = turn_script([(3, "book a table"), (5, "book a table"), (8, "book a table for two")])
    async with fake_ws(script) as (url, _rec):
        stt = Reson8TurnsSTTService(api_key="k", base_url=url, enable_eager_end_of_turn=True)
        down, _ = await run_test(stt, frames_to_send=[*audio(20), SleepFrame(sleep=0.4)])
    # The repeat of unchanged text isn't answered again.
    assert [f.text for f in of(down, EagerTranscriptionFrame)] == [
        "book a table",
        "book a table for two",
    ]
    # The changed text withdrew the first reply.
    assert len(of(down, UserTurnResponseCancelFrame)) == 1
    assert of(down, TranscriptionFrame)[0].text == "book a table for two"


async def test_turns_settings_reach_url():
    script = turn_script([(2, "x")])
    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(
            api_key="k",
            base_url=url,
            sample_rate=8000,
            settings=Reson8TurnsSTTService.Settings(
                languages=[Language.NL, Language.EN_GB],
                phrases=["Reson8"],
                filler_mode="clean",
                eager_turn_probability=0.6,
                final_turn_probability=0.9,
                include_words=True,
            ),
        )
        await run_test(stt, frames_to_send=[*audio(4, sr=8000), SleepFrame(sleep=0.2)])
    q = query(rec)
    assert q["model"] == "rumble-2"
    assert q["sample_rate"] == "8000"
    assert q["language"] == "nl,en"
    assert q["phrases"] == "Reson8"
    assert q["filler_mode"] == "clean"
    assert q["eager_turn_probability"] == "0.6"
    assert q["final_turn_probability"] == "0.9"
    assert q["include_words"] == "true"
    assert q["include_timestamps"] == "true"


async def test_turns_vad_force_endpoint_flushes():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "audio" and value == 1:
            await send(ws, type="turn_start")
        elif kind == "control" and value.get("type") == "flush_request":
            await send(ws, type="turn_end_candidate", text="cancel my order", language="en")
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="k", base_url=url, vad_force_turn_endpoint=True)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(6),
                SleepFrame(sleep=0.2),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.3),
            ],
        )
    assert {"type": "flush_request"} in rec.control
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["cancel my order"]
    assert finals[0].finalized
    assert not of(down, ProposedUserStartedSpeakingFrame)
    assert not of(down, ProposedUserStoppedSpeakingFrame)


async def test_turns_open_turn_flushed_on_end():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "audio" and value == 1:
            await send(ws, type="turn_start")
            await send(ws, type="turn_end_candidate", text="last words", language="en")
        elif kind == "control" and value.get("type") == "flush_request":
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, _rec):
        stt = Reson8TurnsSTTService(api_key="k", base_url=url)
        down, _ = await run_test(stt, frames_to_send=[*audio(4), SleepFrame(sleep=0.2)])
    assert [f.text for f in of(down, TranscriptionFrame)] == ["last words"]


async def test_turns_drop_mid_turn_salvages_and_reconnects():
    state = {"dropped": False}

    async def script(ws, event, rec):
        kind, n = event
        if kind == "audio" and n == 1 and not state["dropped"]:
            await send(ws, type="turn_start")
            await send(ws, type="turn_end_candidate", text="partial words", language="en")
        elif kind == "audio" and n == 3 and not state["dropped"]:
            state["dropped"] = True
            await ws.close(code=1011, reason="internal_error")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(
            api_key="k",
            base_url=url,
            reconnect_backoff_min_wait=0.05,
            reconnect_backoff_max_wait=0.1,
        )
        down, _ = await run_test(
            stt, frames_to_send=[*audio(8), SleepFrame(sleep=0.6), *audio(4), SleepFrame(sleep=0.2)]
        )
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["partial words"]
    assert not finals[0].finalized
    assert len(of(down, ProposedUserStoppedSpeakingFrame)) == 1
    assert len(rec.paths) == 2


async def test_turns_settings_update_mid_turn_waits_for_turn_end():
    async def script(ws, event, rec):
        kind, n = event
        if kind != "audio" or len(rec.paths) > 1:
            return
        if n == 1:
            await send(ws, type="turn_start")
            await send(ws, type="turn_end_candidate", text="book a table", language="en")
        elif n == 6:
            await send(ws, type="turn_end_candidate", text="book a table for two", language="en")
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="k", base_url=url)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(4),
                SleepFrame(sleep=0.1),
                STTUpdateSettingsFrame(delta=Reson8TurnsSTTService.Settings(language="de")),
                *audio(20),
                SleepFrame(sleep=0.2),
                UserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
            ],
        )
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["book a table for two"]
    assert finals[0].finalized
    assert len(of(down, ProposedUserStoppedSpeakingFrame)) == 1
    assert len(rec.paths) == 2
    assert query(rec, 1)["language"] == "de"


async def test_token_provider_called_per_connection():
    calls = []

    async def provider():
        calls.append(1)
        return f"tok-{len(calls)}"

    async def script(ws, event, rec):
        pass

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(token_provider=provider, base_url=url)
        await run_test(
            stt,
            frames_to_send=[
                *audio(2),
                STTUpdateSettingsFrame(delta=Reson8TurnsSTTService.Settings(language="de")),
                SleepFrame(sleep=0.3),
            ],
        )
    assert [h["Authorization"] for h in rec.headers] == ["Bearer tok-1", "Bearer tok-2"]
    assert query(rec, 1)["language"] == "de"


async def test_invalid_settings_update_is_rejected_without_reconnect():
    async def script(ws, event, rec):
        pass

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="k", base_url=url)
        _, up = await run_test(
            stt,
            frames_to_send=[
                *audio(2),
                STTUpdateSettingsFrame(
                    delta=Reson8TurnsSTTService.Settings(model="rumble-2-flash")
                ),
                SleepFrame(sleep=0.2),
            ],
        )
    assert len(rec.paths) == 1
    errors = of(up, ErrorFrame)
    assert errors
    assert "rumble-2-flash" in errors[0].error


async def test_handshake_refusal_reports_reason_and_stops():
    async with fake_ws(None, reject_status=401) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="bad", base_url=url)
        _, up = await run_test(stt, frames_to_send=[SleepFrame(sleep=0.2)])
    errors = of(up, ErrorFrame)
    assert errors
    assert "HTTP 401" in errors[0].error
    assert "invalid api key" in errors[0].error
    assert len(rec.paths) == 1  # bad credentials aren't retried


def test_turns_rejects_unsupported_config():
    with pytest.raises(Reson8ConfigError, match="not available on the turns endpoint"):
        Reson8TurnsSTTService(
            api_key="k", settings=Reson8TurnsSTTService.Settings(model="rumble-2-flash")
        )
    with pytest.raises(Reson8ConfigError, match="below"):
        Reson8TurnsSTTService(
            api_key="k", settings=Reson8TurnsSTTService.Settings(final_turn_probability=0.2)
        )
    with pytest.raises(ValueError, match="vad_force_turn_endpoint"):
        Reson8TurnsSTTService(
            api_key="k", vad_force_turn_endpoint=True, enable_eager_end_of_turn=True
        )


@pytest.mark.parametrize("key", ["model", "phrases", "encoding", "channels"])
def test_extra_cannot_override_reserved_parameters(key):
    with pytest.raises(Reson8ConfigError, match=key):
        Reson8TurnsSTTService(
            api_key="test",
            settings=Reson8TurnsSTTService.Settings(extra={key: "override"}),
        )


async def test_turns_vad_stop_before_turn_start_only_flushes_once():
    async def script(ws, event, rec):
        if event[0] == "control":
            await asyncio.sleep(0.15)
            await send(ws, type="turn_start")
            await send(ws, type="turn_end_candidate", text="yes")
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="test", base_url=url, vad_force_turn_endpoint=True)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(3),
                SleepFrame(sleep=0.1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
            ],
        )
    assert rec.control == [{"type": "flush_request"}]
    assert rec.audio_bytes == 3 * 320
    assert transcripts(down) == [("yes", True)]


async def test_turns_end_precedes_server_turn_start():
    async def script(ws, event, rec):
        if event == ("audio", 5):
            await asyncio.sleep(0.2)
            await send(ws, type="turn_start")
        if event[0] == "control":
            await send(ws, type="turn_end_candidate", text="yes")
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="test", base_url=url)
        # One 10 ms frame remains in the batcher after five 20 ms messages.
        down, _ = await run_test(stt, frames_to_send=[*audio(11), SleepFrame(sleep=0.05)])
    assert rec.audio_bytes == 11 * 320
    assert transcripts(down) == [("yes", True)]


async def test_turns_end_salvages_candidate_when_server_never_commits():
    async def script(ws, event, rec):
        if event[0] == "control":
            await send(ws, type="turn_start")
            await send(ws, type="turn_end_candidate", text="partial")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="test", base_url=url)
        stt._FLUSH_TIMEOUT = 0.25
        down, _ = await run_test(stt, frames_to_send=audio(1))
    assert rec.audio_bytes == 320
    assert transcripts(down) == [("partial", False)]
    assert len(of(down, ProposedUserStoppedSpeakingFrame)) == 1


# ---------------------------------------------------------------------------
# Realtime
# ---------------------------------------------------------------------------


async def test_realtime_interim_final_flush_and_diarization():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "audio" and value == 2:
            await send(ws, type="transcript", text="hi", is_final=False, language="")
        elif kind == "audio" and value == 3:
            await send(
                ws, type="transcript", text="hi there", is_final=True, language="en", speaker_id=0
            )
        elif kind == "control" and value.get("type") == "flush_request":
            await send(
                ws,
                type="transcript",
                text="fine thanks",
                is_final=True,
                language="en",
                speaker_id=1,
            )
            await send(
                ws, type="transcript", text="and you", is_final=True, language="en", speaker_id=1
            )
            await send(ws, type="flush_confirmation", id=value.get("id"))

    async with fake_ws(script) as (url, rec):
        stt = Reson8RealtimeSTTService(
            api_key="k",
            base_url=url,
            settings=Reson8RealtimeSTTService.Settings(
                diarize=True, max_speakers=2, language=Language.EN, phrases=["Reson8"]
            ),
        )
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(10),
                SleepFrame(sleep=0.2),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.3),
            ],
        )

    q = query(rec)
    assert urlparse(rec.paths[0]).path == "/v1/speech-to-text/realtime"
    assert q["include_interim"] == "true"
    assert q["diarize"] == "true"
    assert q["max_speakers"] == "2"
    assert q["language"] == "en"
    assert q["phrases"] == "Reson8"

    assert [f.text for f in of(down, InterimTranscriptionFrame)] == ["hi"]
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["hi there", "fine thanks", "and you"]
    # Only the last transcript of the flush closes the turn.
    assert [f.finalized for f in finals] == [False, False, True]
    assert [f.speaker.number for f in finals] == [1, 2, 2]


async def test_realtime_empty_flush_confirms_finalization():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "control" and value.get("type") == "flush_request":
            await send(ws, type="flush_confirmation", id=value.get("id"))

    async with fake_ws(script) as (url, _rec):
        stt = Reson8RealtimeSTTService(api_key="k", base_url=url)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(4),
                SleepFrame(sleep=0.1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.2),
            ],
        )
    assert of(down, TranscriptionFinalizedFrame)


async def test_realtime_flush_talked_past_finalizes_nothing():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "control" and value.get("type") == "flush_request":
            await asyncio.sleep(0.15)
            await send(ws, type="transcript", text="first part", is_final=True, language="en")
            await send(ws, type="flush_confirmation", id=value.get("id"))

    async with fake_ws(script) as (url, _rec):
        stt = Reson8RealtimeSTTService(api_key="k", base_url=url)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(4),
                SleepFrame(sleep=0.1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
                VADUserStartedSpeakingFrame(),
                SleepFrame(sleep=0.3),
            ],
        )
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["first part"]
    assert not finals[0].finalized


async def test_realtime_flushes_on_end():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "control" and value.get("type") == "flush_request":
            await send(ws, type="transcript", text="goodbye", is_final=True, language="en")
            await send(ws, type="flush_confirmation", id=value.get("id"))

    async with fake_ws(script) as (url, _rec):
        stt = Reson8RealtimeSTTService(api_key="k", base_url=url, flush_on_vad_stop=False)
        down, _ = await run_test(stt, frames_to_send=[*audio(4), SleepFrame(sleep=0.1)])
    assert [f.text for f in of(down, TranscriptionFrame)] == ["goodbye"]


async def test_realtime_drop_before_flush_confirmation_keeps_finals():
    async def script(ws, event, rec):
        kind, value = event
        if kind == "control" and value.get("type") == "flush_request" and len(rec.paths) == 1:
            await send(ws, type="transcript", text="see you", is_final=True, language="en")
            await ws.close(code=1011, reason="internal_timeout")

    async with fake_ws(script) as (url, rec):
        stt = Reson8RealtimeSTTService(
            api_key="k",
            base_url=url,
            reconnect_backoff_min_wait=0.05,
            reconnect_backoff_max_wait=0.1,
        )
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(4),
                SleepFrame(sleep=0.1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.4),
            ],
        )
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["see you"]
    assert not finals[0].finalized
    assert len(rec.paths) == 2


def test_realtime_rejects_flash():
    with pytest.raises(Reson8ConfigError):
        Reson8RealtimeSTTService(
            api_key="k", settings=Reson8RealtimeSTTService.Settings(model="rumble-2-flash")
        )


async def test_realtime_end_waits_for_existing_vad_flush():
    async def script(ws, event, rec):
        if event[0] == "control":
            await send(ws, type="transcript", text="goodbye", is_final=True)
            await asyncio.sleep(0.25)
            await send(ws, type="flush_confirmation", id=event[1]["id"])

    async with fake_ws(script) as (url, rec):
        stt = Reson8RealtimeSTTService(api_key="test", base_url=url)
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(6),
                SleepFrame(sleep=0.1),
                VADUserStoppedSpeakingFrame(),
                SleepFrame(sleep=0.05),
            ],
        )
    assert len(rec.control) == 1
    assert transcripts(down) == [("goodbye", True)]


async def test_realtime_end_salvages_final_if_confirmation_never_arrives():
    async def script(ws, event, rec):
        if event[0] == "control":
            await send(ws, type="transcript", text="goodbye", is_final=True)

    async with fake_ws(script) as (url, _):
        stt = Reson8RealtimeSTTService(api_key="test", base_url=url)
        stt._FLUSH_TIMEOUT = 0.25
        down, _ = await run_test(stt, frames_to_send=[*audio(6), SleepFrame(sleep=0.1)])
    assert transcripts(down) == [("goodbye", False)]


async def test_caption_settings_change_flushes_the_old_connection():
    async def script(ws, event, rec):
        if event[0] == "control":
            if len(rec.paths) == 1:
                await send(ws, type="transcript", text="last caption", is_final=True)
            await send(ws, type="flush_confirmation", id=event[1]["id"])

    async with fake_ws(script) as (url, rec):
        stt = Reson8RealtimeSTTService(
            api_key="test",
            base_url=url,
            flush_on_vad_stop=False,
            settings=Reson8RealtimeSTTService.Settings(language="en"),
        )
        down, _ = await run_test(
            stt,
            frames_to_send=[
                *audio(6),
                SleepFrame(sleep=0.1),
                STTUpdateSettingsFrame(delta=stt.Settings(language="de")),
                SleepFrame(sleep=0.1),
            ],
        )
    assert len(rec.paths) == 2
    assert [text for text, _ in transcripts(down)] == ["last caption"]
    assert of(down, TranscriptionFrame)[0].language == Language.EN
    assert query(rec, 1)["language"] == "de"


@pytest.mark.parametrize("service", [Reson8TurnsSTTService, Reson8RealtimeSTTService])
def test_streaming_rejects_plaintext_credentials(service):
    with pytest.raises(Reson8ConfigError, match="WSS"):
        service(base_url="ws://localhost.example", access_token="test")  # noqa: S106


@pytest.mark.parametrize("service", [Reson8TurnsSTTService, Reson8RealtimeSTTService])
async def test_malformed_messages_do_not_leak_text_or_break_stream(service):
    async def script(ws, event, rec):
        if event == ("audio", 1):
            await ws.send("private malformed data")
            await ws.send("[]")
            await ws.send(b"binary")
            if service is Reson8TurnsSTTService:
                await send(ws, type="turn_start")
                await send(ws, type="turn_end_candidate", text="private speech")
                await send(ws, type="turn_end")
            else:
                await send(ws, type="transcript", text="private speech", is_final=True)
        if event[0] == "control" and "id" in event[1]:
            await send(ws, type="flush_confirmation", id=event[1]["id"])

    logs = []
    handler = logger.add(logs.append, level="TRACE", filter="pipecat_reson8")
    try:
        async with fake_ws(script) as (url, _):
            stt = service(api_key="test", base_url=url)
            down, _ = await run_test(stt, frames_to_send=[*audio(2), SleepFrame(sleep=0.2)])
    finally:
        logger.remove(handler)
    assert [f.text for f in of(down, TranscriptionFrame)] == ["private speech"]
    assert "ignoring malformed JSON" in "".join(logs)
    assert "private" not in "".join(logs)


async def test_turns_watchdog_drains_audio_and_stops_with_receive_loop():
    async def script(ws, event, rec):
        if event == ("audio", 1):
            await send(ws, type="turn_start")
        elif event == ("audio", 3):
            await send(ws, type="turn_end_candidate", text="done")
            await send(ws, type="turn_end")

    async with fake_ws(script) as (url, rec):
        stt = Reson8TurnsSTTService(api_key="test", base_url=url, watchdog_min_timeout=0.05)
        down, _ = await run_test(stt, frames_to_send=[*audio(3), SleepFrame(sleep=0.4)])
    # 30 ms of input followed by the watchdog's half-second of silence.
    assert rec.audio_bytes == 3 * 320 + SR
    assert transcripts(down) == [("done", True)]
    assert stt._receive_task is None
