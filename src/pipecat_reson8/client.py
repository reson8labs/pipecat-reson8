#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Async client for Reson8's REST API.

Covers what a Pipecat app needs outside the live pipeline: transcribing
recordings (post-call transcripts, archives), managing custom vocabulary, and
minting short-lived access tokens for client-side apps.
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import aiohttp
from loguru import logger
from pipecat.transcriptions.language import Language

from pipecat_reson8._wire import (
    build_query,
    http_url,
    language_codes,
    resolve_base_url,
    stringify_query,
)
from pipecat_reson8.auth import Reson8Auth, TokenProvider
from pipecat_reson8.errors import Reson8Error, error_from_response
from pipecat_reson8.models import (
    DEFAULT_MODEL,
    MAX_CUSTOM_PHRASES,
    MAX_PHRASE_CHARS,
    PRERECORDED,
    Reson8ConfigError,
    validate,
)


def _phrase_list(phrases: Sequence[str]) -> list[str]:
    # str satisfies Sequence[str]. Splitting a catalog into characters during
    # a sync would also delete almost every existing phrase.
    if isinstance(phrases, (str, bytes, bytearray)):
        raise TypeError("Pass phrases as a list of strings, even for a single phrase")
    values = list(phrases)
    if any(not isinstance(phrase, str) for phrase in values):
        raise TypeError("Each phrase must be a string")
    return values


def _open_binary(path: Path) -> BinaryIO:
    return path.open("rb")


@dataclass
class Reson8Word:
    """One word of a transcript."""

    text: str
    start_ms: int | None = None
    duration_ms: int | None = None
    confidence: float | None = None


@dataclass
class Reson8Segment:
    """One speaker's stretch of a diarized transcript."""

    text: str
    speaker_id: int
    language: str | None = None
    start_ms: int | None = None
    duration_ms: int | None = None
    words: list[Reson8Word] = field(default_factory=list)


@dataclass
class Reson8Transcript:
    """Result of a prerecorded transcription.

    Parameters:
        text: The full transcript.
        language: Detected language (not set on diarized results, where each
            segment carries its own).
        start_ms: Start of speech in the audio.
        duration_ms: Duration of the transcribed speech.
        words: Word-level detail (non-diarized results).
        segments: Per-speaker segments (diarized results).
        raw: The response as Reson8 returned it.
    """

    text: str
    language: str | None = None
    start_ms: int | None = None
    duration_ms: int | None = None
    words: list[Reson8Word] = field(default_factory=list)
    segments: list[Reson8Segment] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_response(cls, data: dict[str, Any]) -> "Reson8Transcript":
        """Parse a prerecorded response."""

        def words(items: list[dict[str, Any]] | None) -> list[Reson8Word]:
            return [
                Reson8Word(
                    text=w.get("text", ""),
                    start_ms=w.get("start_ms"),
                    duration_ms=w.get("duration_ms"),
                    confidence=w.get("confidence"),
                )
                for w in items or []
            ]

        return cls(
            text=data.get("text", ""),
            language=data.get("language") or None,
            start_ms=data.get("start_ms"),
            duration_ms=data.get("duration_ms"),
            words=words(data.get("words")),
            segments=[
                Reson8Segment(
                    text=s.get("text", ""),
                    speaker_id=s.get("speaker_id", 0),
                    language=s.get("language") or None,
                    start_ms=s.get("start_ms"),
                    duration_ms=s.get("duration_ms"),
                    words=words(s.get("words")),
                )
                for s in data.get("segments") or []
            ],
            raw=data,
        )


@dataclass
class Reson8AccessToken:
    """A short-lived access token for client-side apps."""

    access_token: str
    token_type: str
    expires_in: int


@dataclass
class Reson8CustomModel:
    """A custom model: a named collection of phrases to bias recognition toward."""

    id: str
    name: str
    description: str
    phrase_count: int

    @classmethod
    def from_response(cls, data: dict[str, Any]) -> "Reson8CustomModel":
        """Parse a custom model response."""
        return cls(
            id=data["id"],
            name=data.get("name", ""),
            description=data.get("description", ""),
            phrase_count=data.get("phraseCount", 0),
        )


class Reson8Client:
    """Async client for Reson8's REST API.

    Example::

        async with Reson8Client() as reson8:
            transcript = await reson8.transcribe("call.wav", diarize=True, max_speakers=2)
            for segment in transcript.segments:
                print(segment.speaker_id, segment.text)
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        base_url: str | None = None,
        self_hosted: bool = False,
        session: aiohttp.ClientSession | None = None,
        auth: Reson8Auth | None = None,
    ) -> None:
        """Initialize the client.

        Args:
            api_key: Reson8 API key. Falls back to ``RESON8_API_KEY``.
            access_token: A fixed short-lived access token.
            token_provider: Function returning a fresh access token.
            base_url: API base URL (a regional or self-hosted endpoint). Falls
                back to ``RESON8_BASE_URL``, then ``https://api.reson8.dev``.
            self_hosted: Ignore the environment API key. Explicit credentials still apply.
            session: An aiohttp session to reuse. The client creates and closes
                its own otherwise.
            auth: Ready-made credentials, instead of the arguments above.
        """
        self._auth = auth or Reson8Auth(
            api_key=api_key,
            access_token=access_token,
            token_provider=token_provider,
            self_hosted=self_hosted,
        )
        self._base_url = resolve_base_url(base_url, authenticated=self._auth.has_credentials)
        self._session = session
        self._owns_session = session is None

    async def __aenter__(self) -> "Reson8Client":
        """Enter the context."""
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close the client's own session."""
        await self.close()

    async def close(self) -> None:
        """Close the session, if this client created it."""
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()
        if self._owns_session:
            self._session = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: Mapping[str, object] | None = None,
        data: bytes | BinaryIO | None = None,
        content_type: str | None = None,
        request_timeout: float | None = 30.0,
    ) -> Any:  # noqa: ANN401
        headers = await self._auth.headers()
        if content_type:
            headers["Content-Type"] = content_type
        async with self._get_session().request(
            method,
            http_url(self._base_url, path),
            params=params,
            json=json,
            data=data,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=request_timeout),
        ) as response:
            if response.status >= 400:
                raise await error_from_response(response)
            if response.status == 204:
                return None
            return await response.json(content_type=None)

    # ------------------------------------------------------------------
    # Prerecorded transcription
    # ------------------------------------------------------------------

    async def transcribe(
        self,
        audio: bytes | bytearray | str | Path,
        *,
        model: str = DEFAULT_MODEL,
        language: Language | str | None = None,
        languages: Sequence[Language | str] | None = None,
        encoding: str | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        diarize: bool = False,
        max_speakers: int | None = None,
        phrases: Sequence[str] | None = None,
        custom_model_id: str | None = None,
        bias_strength: float | None = None,
        filler_mode: str | None = None,
        number_format: str | None = None,
        include_timestamps: bool = False,
        include_words: bool = False,
        include_language: bool = False,
        include_confidence: bool = False,
        extra: dict[str, Any] | None = None,
        request_timeout: float | None = None,
        max_retries: int = 1,
    ) -> Reson8Transcript:
        """Transcribe finished audio with the prerecorded endpoint.

        Args:
            audio: Audio bytes, or the path of a file (streamed from disk, up
                to 1 GB).
            model: ``rumble-2`` (default) or ``rumble-2-flash`` (fastest, plain
                text only).
            language: The audio's language. Pinning one gives the best quality.
            languages: Candidate languages, auto-detected per stretch of audio.
            encoding: ``pcm_s16le``, ``mulaw`` or ``alaw`` for raw audio, with
                ``sample_rate`` and ``channels``. Leave unset for files
                (WAV, MP3, MP4 and other containers are detected).
            sample_rate: Sample rate of raw audio.
            channels: Channel count of raw audio.
            diarize: Split the transcript into per-speaker segments.
            max_speakers: Upper bound on distinct speakers (1-8).
            phrases: Up to 250 terms to bias recognition toward.
            custom_model_id: A custom model to bias toward.
            bias_strength: Biasing strength. Reson8's default is 0.45.
            filler_mode: ``clean``, ``natural`` or ``verbatim``.
            number_format: ``digits`` or ``words`` (``rumble-2``).
            include_timestamps: Add ``start_ms`` and ``duration_ms``.
            include_words: Add word-level detail.
            include_language: Add the detected language.
            include_confidence: Add per-word confidence.
            extra: Additional query parameters. Reserved parameters cannot be overridden.
            request_timeout: Total request timeout in seconds. None waits as
                long as the transcription takes.
            max_retries: Retries when Reson8 is temporarily unavailable (503).
                Only applied to in-memory audio.

        Returns:
            The transcript.

        Raises:
            Reson8ConfigError: If the options don't fit the model.
            Reson8Error: If Reson8 rejects the request.
        """
        options = {
            "model": model,
            "language": language_codes(language, languages),
            "phrases": _phrase_list(phrases) if phrases is not None else [],
            "custom_model_id": custom_model_id,
            "bias_strength": bias_strength,
            "filler_mode": filler_mode,
            "number_format": number_format,
            "include_timestamps": include_timestamps,
            "include_words": include_words,
            "include_language": include_language,
            "include_confidence": include_confidence,
            "diarize": diarize,
            "max_speakers": max_speakers,
            "extra": extra,
        }
        validate(PRERECORDED, options, self_hosted=self._auth.self_hosted)
        params = stringify_query(
            build_query(options, encoding=encoding, sample_rate=sample_rate, channels=channels)
        )

        async def post(body: bytes | BinaryIO) -> Reson8Transcript:
            data = await self._request(
                "POST",
                "/speech-to-text/prerecorded",
                params=params,
                data=body,
                content_type="application/octet-stream",
                request_timeout=request_timeout,
            )
            return Reson8Transcript.from_response(data or {})

        if isinstance(audio, (str, Path)):
            # Streamed from disk, so not retried.
            file = await asyncio.to_thread(_open_binary, Path(audio))
            try:
                return await post(file)
            finally:
                file.close()

        body = bytes(audio)
        attempt = 0
        while True:
            try:
                return await post(body)
            except Reson8Error as e:
                if e.status_code != 503 or attempt >= max_retries:
                    raise
                attempt += 1
                delay = min(e.retry_after or 1.0, 5.0)
                logger.warning(f"Reson8 temporarily unavailable, retrying in {delay:.1f}s")
                await asyncio.sleep(delay)

    # ------------------------------------------------------------------
    # Access tokens
    # ------------------------------------------------------------------

    async def create_access_token(self) -> Reson8AccessToken:
        """Exchange the API key for a short-lived access token (10 minutes).

        Hand the token to a browser or mobile client so the API key never
        leaves your server.
        """
        data = await self._request("POST", "/auth/token")
        return Reson8AccessToken(
            access_token=data["access_token"],
            token_type=data.get("token_type", "Bearer"),
            expires_in=int(data.get("expires_in", 600)),
        )

    # ------------------------------------------------------------------
    # Custom models
    # ------------------------------------------------------------------

    async def create_custom_model(
        self, name: str, description: str, phrases: Sequence[str]
    ) -> Reson8CustomModel:
        """Create a custom model from a non-empty list of phrases."""
        data = await self._request(
            "POST",
            "/custom-model",
            json={"name": name, "description": description, "phrases": _phrase_list(phrases)},
        )
        return Reson8CustomModel.from_response(data)

    async def list_custom_models(self) -> list[Reson8CustomModel]:
        """List the organization's custom models."""
        data = await self._request("GET", "/custom-model")
        return [Reson8CustomModel.from_response(item) for item in data or []]

    async def get_custom_model(self, model_id: str) -> Reson8CustomModel:
        """Fetch one custom model."""
        return Reson8CustomModel.from_response(
            await self._request("GET", f"/custom-model/{model_id}")
        )

    async def delete_custom_model(self, model_id: str) -> None:
        """Delete a custom model and its phrases. Permanent."""
        await self._request("DELETE", f"/custom-model/{model_id}")

    async def list_phrases(self, model_id: str, *, page_size: int = 1000) -> list[str]:
        """Return every phrase in a custom model, following pagination."""
        phrases: list[str] = []
        page = 0
        while True:
            data = await self._request(
                "GET",
                f"/custom-model/{model_id}/phrases",
                params={"page": str(page), "size": str(page_size)},
            )
            batch = [p["value"] for p in data.get("phrases", [])]
            phrases.extend(batch)
            if not batch or len(phrases) >= data.get("total", 0):
                return phrases
            page += 1

    async def add_phrases(self, model_id: str, phrases: Sequence[str]) -> tuple[int, int]:
        """Add phrases to a custom model. Idempotent.

        Returns:
            ``(added, skipped)``: skipped phrases were already present.
        """
        data = await self._request(
            "POST", f"/custom-model/{model_id}/phrases", json={"phrases": _phrase_list(phrases)}
        )
        return data.get("added", 0), data.get("skipped", 0)

    async def delete_phrases(self, model_id: str, phrases: Sequence[str]) -> tuple[int, int]:
        """Remove phrases from a custom model.

        Returns:
            ``(deleted, skipped)``: skipped phrases were not present.
        """
        data = await self._request(
            "POST",
            f"/custom-model/{model_id}/phrases/delete",
            json={"phrases": _phrase_list(phrases)},
        )
        return data.get("deleted", 0), data.get("skipped", 0)

    async def sync_custom_model(
        self, name: str, phrases: Sequence[str], *, description: str = ""
    ) -> Reson8CustomModel:
        """Make the custom model called ``name`` hold exactly ``phrases``.

        Creates the model if it doesn't exist; otherwise adds the missing
        phrases and removes the ones no longer wanted. Handy for keeping
        vocabulary in step with a product catalog or a CRM.

        Updates use multiple requests. At capacity, the minimum number of
        obsolete phrases is removed first. If the addition fails, restoration
        is best effort. Avoid concurrent writers to the same model.
        """
        stripped = (phrase.strip() for phrase in _phrase_list(phrases))
        wanted = list(dict.fromkeys(phrase for phrase in stripped if phrase))
        if not wanted:
            raise ValueError("sync_custom_model needs at least one phrase")
        if len(wanted) > MAX_CUSTOM_PHRASES:
            raise Reson8ConfigError(f"A custom model accepts at most {MAX_CUSTOM_PHRASES} phrases")
        if any(len(p) > MAX_PHRASE_CHARS for p in wanted):
            raise Reson8ConfigError(f"Each phrase must be at most {MAX_PHRASE_CHARS} characters")
        existing = next((m for m in await self.list_custom_models() if m.name == name), None)
        if existing is None:
            return await self.create_custom_model(name, description or name, wanted)
        current = set(await self.list_phrases(existing.id))
        to_add = [p for p in wanted if p not in current]
        to_delete = sorted(current - set(wanted))
        overflow = max(0, len(current) + len(to_add) - MAX_CUSTOM_PHRASES)
        make_room, to_delete = to_delete[:overflow], to_delete[overflow:]
        try:
            if make_room:
                await self.delete_phrases(existing.id, make_room)
            if to_add:
                await self.add_phrases(existing.id, to_add)
        except (Exception, asyncio.CancelledError):
            # A request can fail after reaching the server. Adding the old
            # phrases back is idempotent and preserves the original error.
            if make_room:
                try:
                    await self.add_phrases(existing.id, make_room)
                except Exception:
                    logger.warning(f"Could not restore phrases for custom model {existing.id}")
            raise
        if to_delete:
            await self.delete_phrases(existing.id, to_delete)
        return await self.get_custom_model(existing.id)
