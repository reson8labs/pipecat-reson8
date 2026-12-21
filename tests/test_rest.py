"""Prerecorded service, REST client, models and helpers."""

from unittest.mock import AsyncMock

import pytest
from fake_reson8 import fake_rest
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from pipecat_reson8 import (
    MODELS,
    Reson8Client,
    Reson8ConfigError,
    Reson8Error,
    Reson8PrerecordedSTTService,
    models_for,
)
from pipecat_reson8._wire import language_codes, to_reson8_language

SR = 16000


def utterance(ms=300):
    frames: list[Frame] = [VADUserStartedSpeakingFrame()]
    frames += [
        InputAudioRawFrame(audio=b"\x01\x00" * (SR // 100), sample_rate=SR, num_channels=1)
        for _ in range(ms // 10)
    ]
    frames += [VADUserStoppedSpeakingFrame(), SleepFrame(sleep=0.3)]
    return frames


def of(frames, cls):
    return [f for f in frames if isinstance(f, cls)]


# ---------------------------------------------------------------------------
# Prerecorded service
# ---------------------------------------------------------------------------


async def test_prerecorded_service_flash_sends_only_supported_params():
    async with fake_rest(lambda q, body: {"text": "turn the lights on"}) as (url, rec, _):
        stt = Reson8PrerecordedSTTService(
            api_key="k",
            base_url=url,
            settings=Reson8PrerecordedSTTService.Settings(model="rumble-2-flash", language="en"),
        )
        down, _ = await run_test(stt, frames_to_send=utterance())
    req = rec.requests[0]
    assert req["query"] == {"model": "rumble-2-flash", "language": "en"}
    assert req["body"][:4] == b"RIFF"  # segments go as WAV
    assert req["headers"]["Content-Type"] == "application/octet-stream"
    finals = of(down, TranscriptionFrame)
    assert [f.text for f in finals] == ["turn the lights on"]
    assert finals[0].finalized
    assert finals[0].language == Language.EN


async def test_prerecorded_service_diarized_segments():
    def answer(q, body):
        assert q["diarize"] == "true"
        return {
            "text": "hello hi",
            "segments": [
                {"text": "hello", "speaker_id": 0, "language": "en"},
                {"text": "hi", "speaker_id": 1, "language": "en"},
            ],
        }

    async with fake_rest(answer) as (url, _rec, _):
        stt = Reson8PrerecordedSTTService(
            api_key="k", base_url=url, settings=Reson8PrerecordedSTTService.Settings(diarize=True)
        )
        down, _ = await run_test(stt, frames_to_send=utterance())
    finals = of(down, TranscriptionFrame)
    assert [(f.text, f.speaker.number, f.finalized) for f in finals] == [
        ("hello", 1, False),
        ("hi", 2, True),
    ]


async def test_prerecorded_service_reports_api_errors():
    problem = {"code": "audio_too_long", "detail": "Audio exceeds 4 hours"}
    async with fake_rest(status=413, problem=problem) as (url, _rec, _):
        stt = Reson8PrerecordedSTTService(api_key="k", base_url=url)
        _, up = await run_test(stt, frames_to_send=utterance())
    errors = of(up, ErrorFrame)
    assert errors
    assert "HTTP 413" in errors[0].error
    assert "Audio exceeds 4 hours" in errors[0].error


def test_prerecorded_service_rejects_flash_with_diarize():
    with pytest.raises(Reson8ConfigError, match="rumble-2-flash"):
        Reson8PrerecordedSTTService(
            api_key="k",
            settings=Reson8PrerecordedSTTService.Settings(model="rumble-2-flash", diarize=True),
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


async def test_client_transcribe_file_with_options(tmp_path):
    path = tmp_path / "call.wav"
    path.write_bytes(b"RIFF....fake")

    def answer(q, body):
        return {
            "text": "hi there",
            "start_ms": 0,
            "duration_ms": 900,
            "segments": [
                {
                    "text": "hi",
                    "speaker_id": 0,
                    "words": [{"text": "hi", "start_ms": 0, "confidence": 0.9}],
                },
                {"text": "there", "speaker_id": 1},
            ],
        }

    async with (
        fake_rest(answer) as (url, rec, _),
        Reson8Client(api_key="k", base_url=url) as client,
    ):
        t = await client.transcribe(
            path,
            languages=[Language.NL, "en"],
            diarize=True,
            max_speakers=2,
            include_confidence=True,
            number_format="words",
        )
    q = rec.requests[0]["query"]
    assert q["language"] == "nl,en"
    assert q["max_speakers"] == "2"
    assert q["include_words"] == "true"
    assert q["include_confidence"] == "true"
    assert q["number_format"] == "words"
    assert rec.requests[0]["body"] == b"RIFF....fake"
    assert [s.speaker_id for s in t.segments] == [0, 1]
    assert t.segments[0].words[0].confidence == 0.9


async def test_client_raw_pcm_and_errors():
    problem = {"code": "invalid_audio", "detail": "Audio can't be decoded"}
    async with (
        fake_rest(status=400, problem=problem) as (url, rec, _),
        Reson8Client(api_key="k", base_url=url) as client,
    ):
        with pytest.raises(Reson8Error) as err:
            await client.transcribe(b"\x00" * 100, encoding="mulaw", sample_rate=8000)
    assert err.value.status_code == 400
    assert err.value.code == "invalid_audio"
    q = rec.requests[0]["query"]
    assert q["encoding"] == "mulaw"
    assert q["sample_rate"] == "8000"


async def test_client_validates_before_sending():
    async with Reson8Client(api_key="k", base_url="http://127.0.0.1:1") as client:
        with pytest.raises(Reson8ConfigError):
            await client.transcribe(b"x", model="rumble-2-flash", include_words=True)


async def test_client_access_token():
    async with fake_rest() as (url, _rec, _):
        async with Reson8Client(api_key="good", base_url=url) as client:
            token = await client.create_access_token()
        async with Reson8Client(api_key="bad", base_url=url) as client:
            with pytest.raises(Reson8Error) as err:
                await client.create_access_token()
    assert token.access_token == "tok-1"  # noqa: S105
    assert token.expires_in == 600
    assert err.value.status_code == 401


async def test_client_custom_models_and_sync():
    async with (
        fake_rest() as (url, _rec, _models),
        Reson8Client(api_key="k", base_url=url) as client,
    ):
        m = await client.sync_custom_model("Menu", ["pad thai", "tom yum"])
        assert m.phrase_count == 2
        m = await client.sync_custom_model("Menu", ["pad thai", "green curry", "massaman"])
        assert m.phrase_count == 3
        assert set(await client.list_phrases(m.id, page_size=2)) == {
            "pad thai",
            "green curry",
            "massaman",
        }
        assert await client.add_phrases(m.id, ["massaman", "larb"]) == (1, 1)
        assert [x.name for x in await client.list_custom_models()] == ["Menu"]
        await client.delete_custom_model(m.id)
        assert await client.list_custom_models() == []


# ---------------------------------------------------------------------------
# Models and helpers
# ---------------------------------------------------------------------------


def test_model_registry():
    assert set(MODELS) == {"rumble-2", "rumble-2-flash"}
    assert models_for("turns") == ["rumble-2"]
    assert models_for("prerecorded") == ["rumble-2", "rumble-2-flash"]
    assert len(MODELS["rumble-2"].languages) == 56
    assert len(MODELS["rumble-2-flash"].languages) == 45


def test_unknown_model_passes_through():
    stt = Reson8PrerecordedSTTService(
        api_key="k", settings=Reson8PrerecordedSTTService.Settings(model="rumble-3")
    )
    assert stt._settings.model == "rumble-3"


def test_language_mapping():
    assert to_reson8_language(Language.EN_GB) == "en"
    assert to_reson8_language(Language.PT_BR) == "pt"
    assert to_reson8_language(Language.ZH_HK) == "yue"
    assert to_reson8_language(Language.NB_NO) == "nb"
    assert to_reson8_language("fy") == "fy"
    assert language_codes(Language.EN, [Language.EN_US, "nl"]) == ["en", "nl"]


def test_credentials(monkeypatch):
    monkeypatch.delenv("RESON8_API_KEY", raising=False)
    with pytest.raises(ValueError, match="needs credentials"):
        Reson8PrerecordedSTTService()
    assert Reson8PrerecordedSTTService(self_hosted=True)
    monkeypatch.setenv("RESON8_API_KEY", "env-key")
    assert Reson8PrerecordedSTTService()._auth.api_key == "env-key"
    assert Reson8PrerecordedSTTService(self_hosted=True)._auth.api_key is None


def test_self_hosted_rejects_phrases():
    with pytest.raises(Reson8ConfigError, match="self-hosted"):
        Reson8PrerecordedSTTService(
            self_hosted=True, settings=Reson8PrerecordedSTTService.Settings(phrases=["x"])
        )


async def test_sync_rejects_a_bare_string_before_modifying_the_catalog():
    async with (
        fake_rest() as (url, rec, _),
        Reson8Client(api_key="test", base_url=url) as client,
    ):
        model = await client.sync_custom_model("Menu", ["pad thai", "green curry"])
        rec.requests.clear()
        with pytest.raises(TypeError, match="list of strings"):
            await client.sync_custom_model("Menu", "pizza")
        assert not any(r["method"] == "POST" for r in rec.requests)
        assert set(await client.list_phrases(model.id)) == {"pad thai", "green curry"}


async def test_flash_rejects_explicit_timestamps_before_upload(monkeypatch):
    async with Reson8Client(api_key="test") as client:
        request = AsyncMock(return_value={})
        monkeypatch.setattr(client, "_request", request)
        with pytest.raises(Reson8ConfigError):
            await client.transcribe(b"audio", model="rumble-2-flash", include_timestamps=True)
        request.assert_not_awaited()


@pytest.mark.parametrize("invalid", [["x" * 256], ["one", "two", "three"]])
async def test_sync_validates_catalog_before_requests(monkeypatch, invalid):
    monkeypatch.setattr("pipecat_reson8.client.MAX_CUSTOM_PHRASES", 2)
    async with fake_rest() as (url, rec, _), Reson8Client(api_key="test", base_url=url) as client:
        with pytest.raises(Reson8ConfigError):
            await client.sync_custom_model("Menu", invalid)
        assert not rec.requests


async def test_sync_makes_only_the_space_needed_before_adding(monkeypatch):
    monkeypatch.setattr("pipecat_reson8.client.MAX_CUSTOM_PHRASES", 3)
    async with fake_rest() as (url, rec, _), Reson8Client(api_key="test", base_url=url) as client:
        model = await client.sync_custom_model("Menu", ["a", "b", "c"])
        rec.requests.clear()
        await client.sync_custom_model("Menu", ["c", "d", "d"])
        writes = [r for r in rec.requests if r["method"] == "POST"]
        assert [r["body"]["phrases"] for r in writes] == [["a"], ["d"], ["b"]]
        assert set(await client.list_phrases(model.id)) == {"c", "d"}


async def test_sync_restores_phrases_after_failed_replacement(monkeypatch):
    monkeypatch.setattr("pipecat_reson8.client.MAX_CUSTOM_PHRASES", 2)
    async with fake_rest() as (url, _, _), Reson8Client(api_key="test", base_url=url) as client:
        model = await client.sync_custom_model("Menu", ["a", "b"])
        add = client.add_phrases

        async def reject_new(model_id, phrases):
            if "c" in phrases:
                raise Reson8Error(503)
            return await add(model_id, phrases)

        monkeypatch.setattr(client, "add_phrases", reject_new)
        with pytest.raises(Reson8Error, match="503"):
            await client.sync_custom_model("Menu", ["b", "c"])
        assert set(await client.list_phrases(model.id)) == {"a", "b"}


async def test_extra_allows_new_parameters_and_rejects_reserved_ones():
    async with fake_rest() as (url, rec, _), Reson8Client(api_key="test", base_url=url) as client:
        with pytest.raises(Reson8ConfigError, match="sample_rate"):
            await client.transcribe(b"audio", extra={"sample_rate": 8000})
        await client.transcribe(b"audio", extra={"future_feature": True})
        assert len(rec.requests) == 1
        assert rec.requests[0]["query"]["future_feature"] == "true"


@pytest.mark.parametrize("scheme", ["http", "ws"])
def test_remote_plaintext_rejects_credentials_before_calling_provider(monkeypatch, scheme):
    monkeypatch.setenv("RESON8_BASE_URL", f"{scheme}://gateway.example")
    monkeypatch.setenv("RESON8_API_KEY", "cloud-key")
    with pytest.raises(Reson8ConfigError, match="HTTPS"):
        Reson8Client()
    with pytest.raises(Reson8ConfigError, match="HTTPS"):
        Reson8Client(self_hosted=True, api_key="gateway-key")
    provider = AsyncMock()
    with pytest.raises(Reson8ConfigError, match="HTTPS"):
        Reson8PrerecordedSTTService(token_provider=provider)
    provider.assert_not_called()


async def test_self_hosted_ignores_environment_but_accepts_explicit_gateway_auth(monkeypatch):
    monkeypatch.setenv("RESON8_API_KEY", "cloud-key")
    local = Reson8Client(self_hosted=True, base_url="http://internal.example")
    assert "Authorization" not in await local._auth.headers()
    gateway = Reson8Client(
        self_hosted=True, base_url="https://internal.example", api_key="explicit"
    )
    assert (await gateway._auth.headers())["Authorization"] == "ApiKey explicit"


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_authenticated_local_development(host):
    assert Reson8Client(api_key="test", base_url=f"http://{host}:8765")


@pytest.mark.parametrize("url", ["ftp://host", "https://user@host", "https://host?key=value"])
def test_rejects_invalid_base_url(url):
    with pytest.raises(Reson8ConfigError):
        Reson8Client(base_url=url, api_key="test")
