#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""WebSocket lifecycle shared by the Reson8 turns and realtime services."""

import asyncio
import json
import time
from abc import abstractmethod
from collections.abc import AsyncGenerator
from typing import Any

from loguru import logger
from pipecat.frames.frames import EndFrame, ErrorFrame, Frame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.stt_service import WebsocketSTTService
from websockets.protocol import State

from pipecat_reson8._wire import AudioBatcher, build_query, ws_url
from pipecat_reson8.errors import describe_refusal
from pipecat_reson8.stt.base import Reson8STTMixin


class Reson8WebsocketSTTService(Reson8STTMixin, WebsocketSTTService):
    """Stream mono PCM and dispatch JSON messages to the endpoint's state machine."""

    _FLUSH_TIMEOUT = 2.0

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(**kwargs)
        self._receive_task: asyncio.Task | None = None
        self._batcher = AudioBatcher()
        self._last_send_time: float | None = None
        self._audio_since_flush = False

    @abstractmethod
    async def _reset_stream(self) -> None:
        """Resolve any pending results and reset endpoint state for a new connection."""

    @abstractmethod
    async def _flush_and_wait(self) -> None:
        """Drain outstanding audio and deliver the remaining transcripts."""

    @abstractmethod
    async def _handle_message(self, data: dict[str, Any]) -> None:
        """Process one decoded message from the server."""

    def _build_url(self) -> str:
        options = self._settings.to_options()
        self._connected_languages = options["language"]
        query = build_query(
            options,
            encoding="pcm_s16le",
            sample_rate=self.sample_rate,
            channels=1,
            default_details=True,
        )
        return ws_url(self._base_url, f"/speech-to-text/{self._ENDPOINT}", query)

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
        """Deliver the remaining transcripts before closing the socket."""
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
        await self._disconnect_websocket()

    async def _connect_websocket(self) -> None:
        try:
            if self._is_open():
                return
            self._batcher.clear()
            self._audio_since_flush = False
            self._last_send_time = None
            self._finalize_requested = False
            await self._reset_stream()
            url = self._build_url()
            logger.debug(f"{self}: connecting to Reson8 ({self._settings.model})")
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

    async def _receive_messages(self) -> None:
        if not self._websocket:
            raise ConnectionError("Reson8 websocket not connected")
        async for message in self._websocket:
            if not isinstance(message, str):
                continue
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: ignoring malformed JSON from Reson8")
                continue
            if not isinstance(data, dict):
                continue
            await self._handle_message(data)
