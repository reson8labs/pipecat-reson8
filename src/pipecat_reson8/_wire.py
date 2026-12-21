#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Wire-level helpers: languages, URLs, query strings, audio batching."""

import os
from collections.abc import Iterable, Mapping
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlencode, urlsplit

from loguru import logger
from pipecat.transcriptions.language import Language

from pipecat_reson8.models import DEFAULT_MODEL, Reson8ConfigError, get_model

DEFAULT_BASE_URL = "https://api.reson8.dev"
API_PREFIX = "/v1"

# Reson8 recommends 20-100 ms of audio per message and caps a message at 64 KiB.
MIN_SEND_CHUNK_MS = 20
MAX_MESSAGE_BYTES = 64 * 1024

# Reson8 codes that differ from the base of the Pipecat language code.
_LANGUAGE_OVERRIDES = {"zh-hk": "yue", "no": "nb", "tl": "fil"}


def to_reson8_language(language: Language | str) -> str:
    """Convert a Pipecat ``Language`` or a raw code to a Reson8 language code.

    Regional variants resolve to their base code (``en-GB`` -> ``en``,
    ``pt-BR`` -> ``pt``). Raw strings pass through, so codes without a Pipecat
    ``Language`` (Frisian, ``fy``) work too.
    """
    value = language.value if isinstance(language, Language) else str(language)
    value = value.strip().lower()
    if value in _LANGUAGE_OVERRIDES:
        return _LANGUAGE_OVERRIDES[value]
    base = value.split("-")[0]
    return _LANGUAGE_OVERRIDES.get(base, base)


def from_reson8_language(code: str | None) -> Language | None:
    """Convert a language code returned by Reson8 to a Pipecat ``Language``."""
    if not code:
        return None
    try:
        return Language(code)
    except ValueError:
        logger.trace(f"Reson8 language code {code!r} has no Pipecat Language")
        return None


def language_codes(
    language: Language | str | None = None,
    languages: Iterable[Language | str | None] | None = None,
) -> list[str]:
    """Merge a single language and a list of candidates into Reson8 codes."""
    candidates: list[Language | str | None] = []
    if language:
        candidates.extend(
            language.split(",")
            if isinstance(language, str) and not isinstance(language, Language)
            else [language]
        )
    if languages:
        candidates.extend(languages)
    codes: list[str] = []
    for candidate in candidates:
        if candidate is None or candidate == "":
            continue
        code = to_reson8_language(candidate)
        if code and code not in codes:
            codes.append(code)
    return codes


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_base_url(base_url: str | None, *, authenticated: bool) -> str:
    """Check the target before reading tokens or opening a connection."""
    url = (base_url or os.getenv("RESON8_BASE_URL") or DEFAULT_BASE_URL).strip()
    if "://" not in url:
        url = f"https://{url}"
    parts = urlsplit(url)
    if parts.scheme not in {"https", "wss", "http", "ws"} or not parts.hostname:
        raise Reson8ConfigError("Use an HTTP(S) or WebSocket base URL with a hostname")
    if parts.username is not None or parts.query or parts.fragment:
        raise Reson8ConfigError("The base URL cannot contain credentials, a query or a fragment")
    if authenticated and parts.scheme in {"http", "ws"} and not _is_loopback(parts.hostname):
        raise Reson8ConfigError("Credentials require HTTPS or WSS outside localhost")
    return parts.geturl().rstrip("/")


def _swap_scheme(base_url: str, secure: str, plain: str) -> str:
    scheme, sep, rest = base_url.partition("://")
    if not sep:
        return f"{secure}://{base_url}"
    if scheme in ("https", "wss"):
        return f"{secure}://{rest}"
    if scheme in ("http", "ws"):
        return f"{plain}://{rest}"
    return base_url


def ws_url(base_url: str, path: str, query: Mapping[str, Any]) -> str:
    """Build a websocket URL from a base URL given with any scheme."""
    return f"{_swap_scheme(base_url, 'wss', 'ws')}{API_PREFIX}{path}?{encode_query(query)}"


def http_url(base_url: str, path: str) -> str:
    """Build an HTTP URL from a base URL given with any scheme."""
    return f"{_swap_scheme(base_url, 'https', 'http')}{API_PREFIX}{path}"


def encode_query(query: Mapping[str, Any]) -> str:
    """Encode a query, dropping unset values and lower-casing booleans."""
    return urlencode(stringify_query(query))


def stringify_query(query: Mapping[str, Any]) -> dict[str, str]:
    """Drop unset values and render the rest as Reson8 expects them."""
    out: dict[str, str] = {}
    for key, value in query.items():
        if value is None:
            continue
        out[key] = str(value).lower() if isinstance(value, bool) else str(value)
    return out


def build_query(
    options: Mapping[str, Any],
    *,
    encoding: str | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    default_details: bool = False,
) -> dict[str, Any]:
    """Turn canonical options into Reson8 query parameters.

    Only parameters that are set are sent, so a model never receives a
    parameter it would reject.

    Args:
        options: Canonical options. Keys: ``model``, ``language`` (list of
            codes), ``phrases``, ``custom_model_id``,
            ``bias_strength``, ``filler_mode``, ``number_format``,
            ``include_timestamps``, ``include_words``, ``include_language``,
            ``include_confidence``, ``include_interim``, ``diarize``,
            ``max_speakers``, ``eager_turn_probability``,
            ``final_turn_probability``, and ``extra`` (a dict passed through).
        encoding: Audio encoding. None leaves Reson8's ``auto`` detection.
        sample_rate: Sample rate, for raw encodings.
        channels: Channel count, for raw encodings.
        default_details: Ask for the detected language and timestamps when the
            model supports them, so frames can carry them.
    """
    slug = options.get("model") or DEFAULT_MODEL
    model = get_model(slug)
    details = model is None or model.details

    query: dict[str, Any] = {
        "model": slug,
        "encoding": encoding,
        "sample_rate": sample_rate,
        "channels": channels,
    }
    codes = options.get("language") or []
    if codes:
        query["language"] = ",".join(codes)
    phrases = [v.strip() for v in (options.get("phrases") or []) if v and v.strip()]
    if phrases:
        query["phrases"] = ",".join(phrases)
    for name in (
        "custom_model_id",
        "bias_strength",
        "filler_mode",
        "number_format",
        "eager_turn_probability",
        "final_turn_probability",
        "max_speakers",
    ):
        if options.get(name) is not None:
            query[name] = options[name]

    flags = {
        name: bool(options.get(name))
        for name in (
            "include_timestamps",
            "include_words",
            "include_language",
            "include_confidence",
            "include_interim",
            "diarize",
        )
    }
    if default_details and details:
        flags["include_language"] = True
        flags["include_timestamps"] = True
    if flags["include_words"] or flags["include_confidence"]:
        # Word confidences live on words, and words are most useful timed.
        flags["include_words"] = True
        flags["include_timestamps"] = True
    for name, on in flags.items():
        if on:
            query[name] = True
    if not flags["diarize"]:
        query.pop("max_speakers", None)

    query.update(options.get("extra") or {})
    return query


class AudioBatcher:
    """Batch small PCM frames into messages of 20 ms or more, under the size cap."""

    def __init__(self, min_chunk_ms: int = MIN_SEND_CHUNK_MS) -> None:
        """Initialize the batcher.

        Args:
            min_chunk_ms: Minimum audio duration per message.
        """
        self._min_chunk_ms = min_chunk_ms
        self._buffer = bytearray()

    def add(self, audio: bytes, sample_rate: int) -> Iterable[bytes]:
        """Add 16-bit mono PCM and return the messages that are ready to send."""
        self._buffer.extend(audio)
        min_bytes = int(sample_rate * 2 * self._min_chunk_ms / 1000)
        if len(self._buffer) < min_bytes:
            return []
        return self._split(self.drain())

    @property
    def has_pending(self) -> bool:
        """Whether the next message still has unsent samples."""
        return bool(self._buffer)

    def drain(self) -> bytes:
        """Return whatever audio is buffered."""
        data = bytes(self._buffer)
        self._buffer.clear()
        return data

    def clear(self) -> None:
        """Drop buffered audio."""
        self._buffer.clear()

    @staticmethod
    def _split(data: bytes) -> list[bytes]:
        return [data[i : i + MAX_MESSAGE_BYTES] for i in range(0, len(data), MAX_MESSAGE_BYTES)]
