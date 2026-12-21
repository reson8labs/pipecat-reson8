#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 speech-to-text with server-side turn detection (the turns endpoint)."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from websockets.protocol import State

from pipecat_reson8._wire import AudioBatcher, build_query, ws_url
from pipecat_reson8.auth import TokenProvider
from pipecat_reson8.errors import describe_refusal
from pipecat_reson8.models import DEFAULT_MODEL, TURNS
from pipecat_reson8.stt.base import Reson8STTMixin
from pipecat_reson8.stt.settings import Reson8TurnsSTTSettings


class Reson8TurnsSTTService(Reson8STTMixin, EagerEndOfTurnSTTServiceMixin, WebsocketSTTService):
    """Reson8 streaming speech-to-text with built-in turn detection.

    The service for voice agents. Reson8 decides when the user starts and
    stops speaking, combining acoustic cues with the meaning of what was said,
    so the pipeline needs no local VAD or turn analyzer. The service recommends
    turn strategies to the user aggregator that follow Reson8's events.

    How Reson8's events map to Pipecat:

    - ``turn_start``: proposes a user turn start, which interrupts the bot
      when ``should_interrupt`` is set. Reson8 sends it once speech
      transcribes to actual words, so coughs and noise don't interrupt.
    - ``turn_end_candidate``: the transcript so far, when Reson8 thinks the
      turn may be over. Pushed as an ``InterimTranscriptionFrame``. With
      ``enable_eager_end_of_turn`` it is also answered speculatively: the LLM
      starts on a reply, which is dropped if a later candidate has different
      text (the user kept talking) and kept if the text is unchanged.
    - ``turn_end``: commits the last candidate, pushed as a finalized
      ``TranscriptionFrame``, and proposes the user turn stop.

    Model: ``rumble-2``. The turns endpoint doesn't support diarization or
    ``rumble-2-flash``.

    Event handlers, in addition to the STT service ones:

    - ``on_turn_start(service)``
    - ``on_turn_end_candidate(service, transcript)``
    - ``on_turn_end(service, transcript)``

    Example::

        stt = Reson8TurnsSTTService(
            enable_eager_end_of_turn=True,
            settings=Reson8TurnsSTTService.Settings(language=Language.EN),
        )
    """

    Settings = Reson8TurnsSTTSettings
    _settings: Settings  # ty: ignore[incompatible-mutable-override]
    _ENDPOINT = TURNS

    # How long to wait for Reson8 to close a turn after a flush on shutdown.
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
        should_interrupt: bool = True,
        enable_eager_end_of_turn: bool = False,
        vad_force_turn_endpoint: bool = False,
        watchdog_min_timeout: float = 0.5,
        settings: Settings | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the Reson8 turns STT service.

        Args:
            api_key: Reson8 API key. Falls back to ``RESON8_API_KEY``.
            access_token: A fixed short-lived access token (expires in 10
                minutes; prefer ``token_provider``).
            token_provider: Function returning a fresh access token, called on
                every connection.
            base_url: API base URL, for a regional or self-hosted endpoint.
                Falls back to ``RESON8_BASE_URL``, then ``https://api.reson8.dev``.
            self_hosted: Target a self-hosted deployment: no authentication.
            sample_rate: Sample rate sent to Reson8, e.g. 8000 for telephony.
                ``None`` uses the pipeline's input rate.
            should_interrupt: Whether a user turn start interrupts the bot.
                Ignored with ``vad_force_turn_endpoint=True``.
            enable_eager_end_of_turn: Start generating a reply on Reson8's
                early end-of-turn candidates. Lower response latency, at the
                cost of LLM calls for candidates the user talks past.
            vad_force_turn_endpoint: Let the pipeline's own turn strategies
                (VAD, smart turn) decide when the user stops speaking. Each
                ``VADUserStoppedSpeakingFrame`` asks Reson8 to close the turn
                at once, and this service stops proposing turn boundaries.
            watchdog_min_timeout: Seconds without audio during a turn before
                silence is sent, so a turn whose audio stopped (a muted mic)
                still ends.
            settings: Runtime-updatable settings.
            **kwargs: Passed to ``WebsocketSTTService`` (``keepalive_timeout``,
                ``reconnect_on_error``, ...).

        Raises:
            Reson8ConfigError: If the settings don't fit the model or endpoint.
            ValueError: With no credentials, or with both
                ``enable_eager_end_of_turn`` and ``vad_force_turn_endpoint``.
        """
        if vad_force_turn_endpoint and enable_eager_end_of_turn:
            raise ValueError(
                "enable_eager_end_of_turn is not supported with vad_force_turn_endpoint=True, "
                "where the pipeline's turn strategies decide when the turn ends"
            )
        resolved, auth = self._prepare(
            self.Settings,
            settings,
            DEFAULT_MODEL,
            api_key=api_key,
            access_token=access_token,
            token_provider=token_provider,
            self_hosted=self_hosted,
        )

        if vad_force_turn_endpoint:
            kwargs.setdefault("ttfs_p99_latency", 0.6)
        super().__init__(
            settings=resolved,
            sample_rate=sample_rate,
            enable_eager_end_of_turn=enable_eager_end_of_turn,
            **kwargs,
        )
        self._setup_reson8(auth, base_url)

        self._should_interrupt = should_interrupt
        self._vad_force_turn_endpoint = vad_force_turn_endpoint
        self._watchdog_min_timeout = watchdog_min_timeout

        self._receive_task: asyncio.Task | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._batcher = AudioBatcher()
        self._last_send_time: float | None = None

        self._user_is_speaking = False
        self._candidate: dict[str, Any] | None = None
        self._turn_ended = asyncio.Event()
        self._turn_ended.set()
        self._audio_since_flush = False

        self._register_event_handler("on_turn_start")
        self._register_event_handler("on_turn_end_candidate")
        self._register_event_handler("on_turn_end")

    # ------------------------------------------------------------------
    # Service metadata
    # ------------------------------------------------------------------

    @property
    def supports_ttfs(self) -> bool:
        """TTFS applies only when VAD, not Reson8, marks the end of speech."""
        return self._vad_force_turn_endpoint

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Recommend turn strategies that leave turn detection to Reson8."""
        frame = super().service_metadata_frame()
        if not self._vad_force_turn_endpoint:
            frame.user_turn_strategies = self.eager_user_turn_strategies(
                enable_interruptions=self._should_interrupt
            ) or ExternalUserTurnStrategies(enable_interruptions=self._should_interrupt)
        return frame

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _build_url(self) -> str:
        query = build_query(
            self._settings.to_options(),
            encoding="pcm_s16le",
            sample_rate=self.sample_rate,
            channels=1,
            default_details=True,
        )
        return ws_url(self._base_url, "/speech-to-text/turns", query)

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
        """Close the turn in progress so its transcript is delivered, then stop."""
        await self._flush_and_wait()
        await super().stop(frame)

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
        if self._watchdog_task:
            await self.cancel_task(self._watchdog_task, timeout=2.0)
            self._watchdog_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self) -> None:
        try:
            if self._is_open():
                return
            self._user_is_speaking = False
            self._candidate = None
            self._batcher.clear()
            self._audio_since_flush = False
            self._finalize_requested = False
            self._turn_ended.set()
            url = self._build_url()
            logger.debug(f"{self}: connecting to Reson8 ({self._settings.model})")
            self._connected_languages = self._settings.to_options()["language"]
            self._websocket = await self._websocket_connect(
                url, additional_headers=await self._auth.headers()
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
                logger.debug(f"{self}: disconnecting from Reson8")
                await self._websocket.close()
        except Exception as e:
            await self.push_error(error_msg=f"Error closing Reson8 websocket: {e}", exception=e)
        finally:
            self._websocket = None
            await self._call_event_handler("on_disconnected")

    async def _on_settings_changed(self, changed: dict[str, Any]) -> None:
        # Reson8 reads settings from the connection URL.
        await self._request_reconnect()

    # ------------------------------------------------------------------
    # Audio
    # ------------------------------------------------------------------

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Stream audio to Reson8. Results arrive on the receive loop."""
        if self._is_open():
            try:
                self._audio_since_flush = True
                for chunk in self._batcher.add(audio, self.sample_rate):
                    await self._send(chunk)
                self._last_send_time = time.monotonic()
            except Exception as e:
                yield ErrorFrame(error=f"Reson8 send failed: {e}")
                return
        yield None

    async def _send_pending_audio(self) -> None:
        pending = self._batcher.drain()
        if pending:
            await self._send(pending)

    async def _watchdog_task_handler(self) -> None:
        """Send silence when audio stops mid-turn, so Reson8 can end the turn."""
        while True:
            await asyncio.sleep(0.1)
            if not (self._is_open() and self._user_is_speaking and self._last_send_time):
                continue
            if time.monotonic() - self._last_send_time <= self._watchdog_min_timeout:
                continue
            logger.debug(f"{self}: no audio mid-turn, sending silence")
            try:
                await self._send_pending_audio()
                silence = b"\x00" * (int(self.sample_rate * 0.5) * 2)
                await self._send(silence)
                self._record_stt_audio_usage(silence)
            except Exception as e:
                logger.warning(f"{self}: failed to send silence: {e}")
            self._last_send_time = time.monotonic()

    # ------------------------------------------------------------------
    # Turn control
    # ------------------------------------------------------------------

    async def force_end_turn(self) -> None:
        """Ask Reson8 to close the current turn now, e.g. on push-to-talk release.

        Speech may already be buffered before the server announces turn_start.
        """
        if not self._is_open():
            return
        if not self._audio_since_flush and (not self._user_is_speaking or self._finalize_requested):
            return
        self._turn_ended.clear()
        await self._send_pending_audio()
        self._audio_since_flush = False
        self.request_finalize()
        await self._send(json.dumps({"type": "flush_request"}))

    async def _flush_and_wait(self) -> None:
        if not self._is_open():
            return
        try:
            await self.force_end_turn()
            await asyncio.wait_for(self._turn_ended.wait(), timeout=self._FLUSH_TIMEOUT)
        except TimeoutError:
            logger.debug(f"{self}: no turn_end within {self._FLUSH_TIMEOUT}s of flushing")
        except Exception as e:
            logger.debug(f"{self}: flush on stop failed: {e}")
        await self._end_turn_cut_short()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Process frames, closing the turn on VAD stop when VAD drives turns."""
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and self._vad_force_turn_endpoint:
            await self.force_end_turn()

    # ------------------------------------------------------------------
    # Receiving
    # ------------------------------------------------------------------

    async def _receive_messages(self) -> None:
        if not self._websocket:
            raise ConnectionError("Reson8 websocket not connected")
        if not self._watchdog_task or self._watchdog_task.done():
            self._watchdog_task = self.create_task(self._watchdog_task_handler())
        try:
            async for message in self._websocket:
                if not isinstance(message, str):
                    continue
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    logger.warning(f"{self}: unparseable message: {message[:200]}")
                    continue
                if isinstance(data, dict):
                    await self._handle_message(data)
        finally:
            # A turn lives in one connection, so it ends when the connection does.
            if not self._disconnecting:
                await self._end_turn_cut_short()

    async def _handle_message(self, data: dict[str, Any]) -> None:
        match data.get("type"):
            case "turn_start":
                await self._on_turn_start()
            case "turn_end_candidate":
                await self._on_turn_end_candidate(data)
            case "turn_end":
                await self._on_turn_end()
            case other:
                logger.trace(f"{self}: ignoring message type {other!r}")

    async def _on_turn_start(self) -> None:
        if self._user_is_speaking:
            # Not expected mid-turn, but if it happens the candidate is stale.
            self._candidate = None
            await self._cancel_eager_end_of_turn()
            return
        logger.debug(f"{self}: user started speaking")
        self._turn_ended.clear()
        self._user_is_speaking = True
        self._candidate = None
        self._last_send_time = time.monotonic()
        if not self._vad_force_turn_endpoint:
            # A reconnect would drop the turn; UserStoppedSpeakingFrame re-enables it.
            self._can_reconnect = False
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        await self._call_event_handler("on_turn_start")

    async def _on_turn_end_candidate(self, data: dict[str, Any]) -> None:
        if not self._user_is_speaking:
            await self._on_turn_start()
        text = data.get("text") or ""
        previous = (self._candidate or {}).get("text")
        self._candidate = data
        if not text:
            return
        language = self._frame_language(data.get("language"))
        await self.push_frame(
            InterimTranscriptionFrame(
                text, self._user_id, time_now_iso8601(), language, result=data
            )
        )
        if text != previous:
            # The user said more since the last candidate: a reply started on
            # the old text is void. Unchanged text keeps the reply running.
            await self._cancel_eager_end_of_turn()
            await self._push_eager_end_of_turn(
                text, user_id=self._user_id, language=language, result=data
            )
        await self._call_event_handler("on_turn_end_candidate", text)

    async def _on_turn_end(self) -> None:
        self._audio_since_flush = self._batcher.has_pending
        candidate, self._candidate = self._candidate or {}, None
        self._user_is_speaking = False
        self._clear_eager_end_of_turn()
        text = candidate.get("text") or ""
        language = self._frame_language(candidate.get("language"))
        logger.debug(f"{self}: user stopped speaking: [{text}]")

        self.confirm_finalize()
        if text:
            await self.emit_stt_usage_metrics()
            await self.push_frame(
                TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    language,
                    result=candidate,
                    finalized=True,
                )
            )
            await self._handle_transcription(text, True, language)
        else:
            await self._push_transcription_finalized()

        if not self._vad_force_turn_endpoint:
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
        await self._call_event_handler("on_turn_end", text)
        self._turn_ended.set()

    async def _end_turn_cut_short(self) -> None:
        """End a turn whose connection closed before ``turn_end`` arrived.

        The last candidate is pushed as the turn's transcript, unfinalized
        since Reson8 never committed it. If the user keeps talking on the new
        connection, the rest arrives as a new turn.
        """
        if not self._user_is_speaking:
            return
        logger.debug(f"{self}: connection closed mid-turn, ending the turn")
        candidate, self._candidate = self._candidate or {}, None
        self._user_is_speaking = False
        self._clear_eager_end_of_turn()
        text = candidate.get("text") or ""
        if text:
            await self.emit_stt_usage_metrics()
            await self.push_frame(
                TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    self._frame_language(candidate.get("language")),
                    result=candidate,
                )
            )
        if not self._vad_force_turn_endpoint:
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
        self._turn_ended.set()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ) -> None:
        """Hook for tracing."""
        pass
