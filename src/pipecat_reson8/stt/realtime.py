#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 realtime speech-to-text (the realtime endpoint).

For live captions, dictation, meeting transcription with speaker labels, and
voice agents whose turns are decided by the pipeline (VAD plus smart turn)
rather than by Reson8.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from websockets.protocol import State

from pipecat_reson8._wire import AudioBatcher, build_query, ws_url
from pipecat_reson8.auth import TokenProvider
from pipecat_reson8.errors import describe_refusal
from pipecat_reson8.models import DEFAULT_MODEL, REALTIME
from pipecat_reson8.stt.base import Reson8STTMixin
from pipecat_reson8.stt.settings import Reson8RealtimeSTTSettings

# Estimated P99 from VAD stop to the finalized transcript after a flush. Not a
# measured figure; pass ttfs_p99_latency to override once measured.
REALTIME_TTFS_P99 = 0.6


class Reson8RealtimeSTTService(Reson8STTMixin, WebsocketSTTService):
    """Reson8 realtime streaming speech-to-text.

    Audio streams continuously. Reson8 returns final transcripts as it
    segments speech, and interim ones when ``interim_results`` is on. With
    ``diarize``, each final ``TranscriptionFrame`` carries the ``speaker`` who
    dominated it.

    When the pipeline's VAD reports the user stopped speaking, the service
    sends a ``flush_request`` so the last words come back at once, and marks
    the transcript that completes the flush as finalized, which lets the user
    aggregator close the turn without waiting.

    Model: ``rumble-2``.

    Event handlers, in addition to the STT service ones:

    - ``on_transcript(service, frame)``: every final transcript.
    - ``on_flush_complete(service)``: Reson8 confirmed a flush.

    Example::

        stt = Reson8RealtimeSTTService(
            settings=Reson8RealtimeSTTService.Settings(
                language=Language.EN, diarize=True, max_speakers=2
            ),
        )
    """

    Settings = Reson8RealtimeSTTSettings
    _settings: Settings  # ty: ignore[incompatible-mutable-override]
    _ENDPOINT = REALTIME

    _FLUSH_TIMEOUT = 2.0

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        base_url: str | None = None,
        self_hosted: bool = False,
        sample_rate: int | None = None,
        flush_on_vad_stop: bool = True,
        settings: Settings | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the Reson8 realtime STT service.

        Args:
            api_key: Reson8 API key. Falls back to ``RESON8_API_KEY``.
            access_token: A fixed short-lived access token.
            token_provider: Function returning a fresh access token, called on
                every connection.
            base_url: API base URL, for a regional or self-hosted endpoint.
            self_hosted: Target a self-hosted deployment: no authentication.
            sample_rate: Sample rate sent to Reson8. ``None`` uses the
                pipeline's input rate.
            flush_on_vad_stop: Send a ``flush_request`` on each
                ``VADUserStoppedSpeakingFrame``. Turn off for captioning
                without a VAD, where nothing waits on a finalized transcript.
            settings: Runtime-updatable settings.
            **kwargs: Passed to ``WebsocketSTTService``.

        Raises:
            Reson8ConfigError: If the settings don't fit the model or endpoint.
            ValueError: With no credentials.
        """
        resolved, auth = self._prepare(
            self.Settings,
            settings,
            DEFAULT_MODEL,
            api_key=api_key,
            access_token=access_token,
            token_provider=token_provider,
            self_hosted=self_hosted,
        )
        if resolved.interim_results is None:
            resolved.interim_results = True

        kwargs.setdefault("ttfs_p99_latency", REALTIME_TTFS_P99)
        super().__init__(settings=resolved, sample_rate=sample_rate, **kwargs)
        self._setup_reson8(auth, base_url)
        self._flush_on_vad_stop = flush_on_vad_stop

        self._receive_task: asyncio.Task | None = None
        self._batcher = AudioBatcher()
        # Finals that arrive while a flush is pending are held until Reson8
        # confirms it, so the last of them can be marked finalized.
        self._pending_flush_id: str | None = None
        self._held_finals: list[dict[str, Any]] = []
        self._flush_done = asyncio.Event()
        self._flush_done.set()
        self._audio_since_flush = False

        self._register_event_handler("on_transcript")
        self._register_event_handler("on_flush_complete")

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _build_url(self) -> str:
        options = self._settings.to_options()
        options["include_interim"] = bool(options.get("include_interim"))
        query = build_query(
            options,
            encoding="pcm_s16le",
            sample_rate=self.sample_rate,
            channels=1,
            default_details=True,
        )
        return ws_url(self._base_url, "/speech-to-text/realtime", query)

    def _is_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _send(self, message: bytes | str) -> None:
        websocket = self._websocket
        if websocket is None:
            raise ConnectionError("Reson8 websocket not connected")
        await websocket.send(message)

    async def setup(self, setup: FrameProcessorSetup) -> None:
        """Set up the service and connect."""
        await super().setup(setup)
        await self._connect()

    async def stop(self, frame: EndFrame) -> None:
        """Flush buffered audio so the last words are delivered, then stop."""
        await self._flush_and_wait()
        await super().stop(frame)

    async def _do_reconnect(self) -> None:
        # Pipecat buffers incoming audio for the duration of a settings reconnect.
        await self._flush_and_wait()
        await super()._do_reconnect()

    async def _flush_and_wait(self) -> None:
        """Drain this connection, including a flush already sent by the VAD."""
        if self._is_open():
            try:
                if self._audio_since_flush:
                    await self.flush()
                if not self._flush_done.is_set():
                    await asyncio.wait_for(self._flush_done.wait(), timeout=self._FLUSH_TIMEOUT)
            except Exception as e:
                logger.debug(f"{self}: flush before disconnect didn't complete: {e}")
        if self._pending_flush_id is not None:
            await self._release_held_finals()

    async def _connect(self) -> None:
        await super()._connect()
        await self._connect_websocket()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self) -> None:
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task, timeout=2.0)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self) -> None:
        try:
            if self._is_open():
                return
            self._batcher.clear()
            self._audio_since_flush = False
            await self._release_held_finals()
            logger.debug(f"{self}: connecting to Reson8 ({self._settings.model})")
            self._connected_languages = self._settings.to_options()["language"]
            self._websocket = await self._websocket_connect(
                self._build_url(), additional_headers=await self._auth.headers()
            )
            await self._call_event_handler("on_connected")
        except Exception as e:
            message = describe_refusal(e) or f"Unable to connect to Reson8: {e}"
            self._websocket = None
            await self.push_error(error_msg=message, exception=e)
            await self._call_event_handler("on_connection_error", message)

    async def _disconnect_websocket(self) -> None:
        try:
            await self.stop_all_metrics()
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing Reson8 websocket: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _on_settings_changed(self, changed: dict[str, Any]) -> None:
        await self._request_reconnect()

    # ------------------------------------------------------------------
    # Audio and flushing
    # ------------------------------------------------------------------

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Stream audio to Reson8. Results arrive on the receive loop."""
        if self._is_open():
            try:
                for chunk in self._batcher.add(audio, self.sample_rate):
                    await self._send(chunk)
                self._audio_since_flush = True
            except Exception as e:
                yield ErrorFrame(error=f"Reson8 send failed: {e}")
                return
        yield None

    async def flush(self) -> None:
        """Ask Reson8 to finalize the audio sent so far."""
        if not self._is_open():
            return
        pending = self._batcher.drain()
        if pending:
            await self._send(pending)
        self._audio_since_flush = False
        self._flush_done.clear()
        self._pending_flush_id = uuid.uuid4().hex[:12]
        self.request_finalize()
        await self._send(json.dumps({"type": "flush_request", "id": self._pending_flush_id}))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Flush on VAD stop so the last words come back finalized."""
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            await self.start_processing_metrics()
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self._flush_on_vad_stop:
            await self.flush()

    # ------------------------------------------------------------------
    # Receiving
    # ------------------------------------------------------------------

    async def _receive_messages(self) -> None:
        if not self._websocket:
            raise ConnectionError("Reson8 websocket not connected")
        async for message in self._websocket:
            if not isinstance(message, str):
                continue
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: unparseable message: {message[:200]}")
                continue
            if not isinstance(data, dict):
                continue
            match data.get("type"):
                case "transcript":
                    await self._on_transcript(data)
                case "flush_confirmation":
                    await self._on_flush_confirmation(data)

    async def _on_transcript(self, data: dict[str, Any]) -> None:
        text = data.get("text") or ""
        if not text:
            return
        # Without include_interim there is no is_final field: every result is final.
        if not data.get("is_final", True):
            await self.push_frame(
                InterimTranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    self._frame_language(data.get("language")),
                    result=data,
                )
            )
            return
        if self._pending_flush_id is not None:
            self._held_finals.append(data)
            return
        await self._push_final(data, finalized=False)

    async def _on_flush_confirmation(self, data: dict[str, Any]) -> None:
        if self._pending_flush_id is None or data.get("id") != self._pending_flush_id:
            return
        self._pending_flush_id = None
        held, self._held_finals = self._held_finals, []
        # VAD start clears the request: a flush the user talked past finalizes nothing.
        finalize = self._finalize_requested
        self.confirm_finalize()
        if not held:
            await self._push_transcription_finalized()
        for index, item in enumerate(held):
            await self._push_final(item, finalized=finalize and index == len(held) - 1)
        # A newer flush may have started while frames were being delivered.
        if self._pending_flush_id is None:
            self._flush_done.set()
        await self._call_event_handler("on_flush_complete")

    async def _release_held_finals(self) -> None:
        """Deliver received text without claiming the server confirmed its boundary."""
        self._pending_flush_id = None
        self._finalize_requested = False
        held, self._held_finals = self._held_finals, []
        for item in held:
            await self._push_final(item, finalized=False)
        self._flush_done.set()

    async def _push_final(self, data: dict[str, Any], *, finalized: bool) -> None:
        text = data.get("text") or ""
        language = self._frame_language(data.get("language"))
        # STTService finalizes the next TranscriptionFrame after
        # confirm_finalize(); only the last held final may close the turn.
        if not finalized:
            pending, self._finalize_pending = self._finalize_pending, False
        frame = TranscriptionFrame(
            text,
            self._user_id,
            time_now_iso8601(),
            language,
            result=data,
            finalized=finalized,
            speaker=self._speaker(data.get("speaker_id")),
        )
        await self.emit_stt_usage_metrics()
        await self.stop_processing_metrics()
        await self.push_frame(frame)
        if not finalized:
            self._finalize_pending = pending
        await self._handle_transcription(text, True, language)
        await self._call_event_handler("on_transcript", frame)

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ) -> None:
        """Hook for tracing."""
        pass
