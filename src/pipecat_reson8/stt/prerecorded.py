#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 segmented speech-to-text over the prerecorded endpoint.

The pipeline's VAD cuts speech into segments and each one is sent to Reson8
as a file. No websocket stays open, so nothing is billed during silence. This
is also the only way to use ``rumble-2-flash`` (Reson8's fastest model) and
patterns-free per-segment diarization in a live pipeline.
"""

from collections.abc import AsyncGenerator
from typing import Any

import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

from pipecat_reson8._wire import build_query, stringify_query
from pipecat_reson8.auth import TokenProvider
from pipecat_reson8.client import Reson8Client, Reson8Transcript
from pipecat_reson8.errors import Reson8Error
from pipecat_reson8.models import PRERECORDED
from pipecat_reson8.stt.base import Reson8STTMixin
from pipecat_reson8.stt.settings import Reson8PrerecordedSTTSettings


class Reson8PrerecordedSTTService(Reson8STTMixin, SegmentedSTTService):
    """Reson8 speech-to-text that transcribes each VAD segment as a file.

    Needs a VAD in the pipeline (on the transport or user aggregator). Each
    segment is sent as WAV once the user stops speaking, and its transcript
    comes back finalized. With ``diarize``, a segment with several speakers
    becomes one ``TranscriptionFrame`` per speaker, the last one finalized.

    Choose it over the streaming services for:

    - ``rumble-2-flash``: Reson8's fastest model, prerecorded only.
    - Usage billed on speech only, not on silence.
    - Short, sporadic utterances, such as voice commands or IVR menus.

    Models: ``rumble-2`` (default), ``rumble-2-flash`` and ``resonant-1``.

    Example::

        stt = Reson8PrerecordedSTTService(
            settings=Reson8PrerecordedSTTService.Settings(model="rumble-2-flash"),
        )
    """

    Settings = Reson8PrerecordedSTTSettings
    _settings: Settings  # ty: ignore[incompatible-mutable-override]
    _ENDPOINT = PRERECORDED

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        base_url: str | None = None,
        self_hosted: bool = False,
        sample_rate: int | None = None,
        request_timeout: float = 30.0,
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: Settings | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the Reson8 prerecorded STT service.

        Args:
            api_key: Reson8 API key. Falls back to ``RESON8_API_KEY``.
            access_token: A fixed short-lived access token.
            token_provider: Function returning a fresh access token.
            base_url: API base URL, for a regional or self-hosted endpoint.
            self_hosted: Target a self-hosted deployment: no authentication.
            sample_rate: Input sample rate. ``None`` uses the pipeline's rate.
            request_timeout: Seconds to wait for each segment's transcript.
            aiohttp_session: A session to reuse for requests.
            settings: Runtime-updatable settings.
            **kwargs: Passed to ``SegmentedSTTService``.

        Raises:
            Reson8ConfigError: If the settings don't fit the model.
            ValueError: With no credentials.
        """
        from pipecat_reson8.models import DEFAULT_MODEL

        resolved, auth = self._prepare(
            self.Settings,
            settings,
            DEFAULT_MODEL,
            api_key=api_key,
            access_token=access_token,
            token_provider=token_provider,
            self_hosted=self_hosted,
        )
        super().__init__(settings=resolved, sample_rate=sample_rate, **kwargs)
        self._setup_reson8(auth, base_url)
        self._request_timeout = request_timeout
        self._client = Reson8Client(auth=auth, base_url=self._base_url, session=aiohttp_session)

    async def cleanup(self) -> None:
        """Close the HTTP session the service created."""
        await super().cleanup()
        await self._client.close()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Transcribe one WAV segment."""
        options = self._settings.to_options()
        query = build_query(options, default_details=True)
        try:
            await self.start_processing_metrics()
            data = await self._client._request(
                "POST",
                "/speech-to-text/prerecorded",
                params=stringify_query(query),
                data=audio,
                content_type="application/octet-stream",
                request_timeout=self._request_timeout,
            )
            transcript = Reson8Transcript.from_response(data or {})
        except Reson8Error as e:
            yield ErrorFrame(error=str(e), exception=e)
            return
        except Exception as e:
            yield ErrorFrame(error=f"Reson8 transcription failed: {e}", exception=e)
            return
        finally:
            await self.stop_processing_metrics()

        for frame in self._frames(transcript):
            await self._handle_transcription(frame.text, True, frame.language)
            yield frame

    def _frames(self, transcript: Reson8Transcript) -> list[TranscriptionFrame]:
        timestamp = time_now_iso8601()
        if transcript.segments:
            return [
                TranscriptionFrame(
                    s.text,
                    self._user_id,
                    timestamp,
                    self._frame_language(s.language),
                    result=transcript.raw,
                    speaker=self._speaker(s.speaker_id),
                )
                for s in transcript.segments
                if s.text.strip()
            ]
        text = transcript.text.strip()
        if not text:
            logger.trace(f"{self}: empty transcript for segment")
            return []
        return [
            TranscriptionFrame(
                text,
                self._user_id,
                timestamp,
                self._frame_language(transcript.language),
                result=transcript.raw,
            )
        ]

    async def _on_settings_changed(self, changed: dict[str, Any]) -> None:
        # Each request reads the current settings; nothing to reconnect.
        pass

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ) -> None:
        """Hook for tracing."""
        pass
