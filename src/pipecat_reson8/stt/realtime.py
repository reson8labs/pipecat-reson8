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
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

from pipecat_reson8.auth import TokenProvider
from pipecat_reson8.models import DEFAULT_MODEL, REALTIME
from pipecat_reson8.stt.settings import Reson8RealtimeSTTSettings
from pipecat_reson8.stt.websocket import Reson8WebsocketSTTService

# Estimated P99 from VAD stop to the finalized transcript after a flush. Not a
# measured figure; pass ttfs_p99_latency to override once measured.
REALTIME_TTFS_P99 = 0.6


class Reson8RealtimeSTTService(Reson8WebsocketSTTService):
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
            self_hosted: Ignore the environment API key. Explicit credentials still apply.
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

        # Finals that arrive while a flush is pending are held until Reson8
        # confirms it, so the last of them can be marked finalized.
        self._pending_flush_id: str | None = None
        self._held_finals: list[dict[str, Any]] = []
        self._flush_done = asyncio.Event()
        self._flush_done.set()

        self._register_event_handler("on_transcript")
        self._register_event_handler("on_flush_complete")

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def _reset_stream(self) -> None:
        await self._release_held_finals()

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

    async def flush(self) -> None:
        """Ask Reson8 to finalize the audio sent so far."""
        if not self._is_open():
            return
        await self._send_pending_audio()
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

    async def _handle_message(self, data: dict[str, Any]) -> None:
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
