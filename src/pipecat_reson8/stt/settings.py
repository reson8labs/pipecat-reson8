#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Settings for the Reson8 STT services."""

from dataclasses import dataclass, field, fields
from typing import Any, Self, TypeVar

from pipecat.services.settings import STTSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

from pipecat_reson8._wire import language_codes

_T = TypeVar("_T")


def _given(value: _T | NotGiven) -> _T | None:
    return value if is_given(value) else None


@dataclass
class Reson8STTSettings(STTSettings):
    """Settings shared by every Reson8 STT service.

    All of them can be changed mid-session with ``STTUpdateSettingsFrame``.
    What a model supports is checked up front; see ``pipecat_reson8.models``.

    Parameters:
        model: ``rumble-2`` (default, recommended), ``resonant-1`` (deprecated)
            or, on the prerecorded service only, ``rumble-2-flash``.
        language: One language to transcribe. Pinning a single language gives
            the best quality. ``None`` auto-detects per utterance.
        languages: Candidate languages for multilingual conversations, e.g.
            ``[Language.NL, Language.EN]``. Reson8 picks one per utterance.
        phrases: Up to 250 terms to bias recognition toward (names, products,
            jargon). For more, use a custom model.
        custom_model_id: A custom model (a managed phrase collection) to bias
            toward. See ``Reson8Client.sync_custom_model``.
        bias_strength: How strongly to bias, non-negative. Reson8's default is
            0.45; raise it only if expected terms are still missed.
        patterns: Shapes of short structured tokens to recover, e.g.
            ``["AMZ[0-9]{6}"]`` for an order code. ``resonant-1`` only, and
            not together with ``phrases`` or ``custom_model_id``. Set it only
            while the token is expected: it can hurt accuracy otherwise.
        filler_mode: ``clean`` (drop "um", "uh"), ``verbatim`` (keep them) or
            ``natural`` (Reson8's default: the model decides).
        number_format: ``digits`` ("25", the default) or ``words``
            ("twenty-five"). ``rumble-2`` only.
        include_words: Put word-level timings in each frame's ``result``.
        include_confidence: Put per-word confidence in ``result``.
        extra: Additional query parameters, passed to Reson8 as-is.
    """

    languages: list[Language | str] | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    phrases: list[str] | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    custom_model_id: str | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    bias_strength: float | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    patterns: list[str] | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    filler_mode: str | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    number_format: str | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    include_words: bool | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    include_confidence: bool | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)

    @classmethod
    def defaults(cls, model: str) -> Self:
        """A complete settings object with nothing set but the model."""
        values: dict[str, Any] = {f.name: None for f in fields(cls) if f.init and f.name != "extra"}
        values["model"] = model
        return cls(**values)

    def to_options(self) -> dict[str, Any]:
        """The canonical options ``pipecat_reson8._wire.build_query`` takes."""
        options: dict[str, Any] = {
            name: _given(getattr(self, name, None))
            for name in (
                "model",
                "custom_model_id",
                "bias_strength",
                "filler_mode",
                "number_format",
                "include_words",
                "include_confidence",
                "eager_turn_probability",
                "final_turn_probability",
                "diarize",
                "max_speakers",
            )
        }
        options["language"] = language_codes(_given(self.language), _given(self.languages))
        options["phrases"] = list(_given(self.phrases) or [])
        options["patterns"] = list(_given(self.patterns) or [])
        options["include_interim"] = _given(getattr(self, "interim_results", None))
        options["extra"] = dict(self.extra or {})
        return options


@dataclass
class Reson8TurnsSTTSettings(Reson8STTSettings):
    """Settings for ``Reson8TurnsSTTService``.

    Thresholds are on a per-model scale and don't transfer between models, so
    start from a model's defaults and tune from there.

    Parameters:
        eager_turn_probability: End-of-turn probability (0-1) at which Reson8
            sends an early candidate. Lower gives a reply more head start but
            more discarded LLM calls. Defaults: ``rumble-2`` 0.3,
            ``resonant-1`` 0.5. Must be below ``final_turn_probability``.
        final_turn_probability: Probability at which Reson8 commits the turn.
            Lower ends turns sooner, at the risk of replying while the user is
            only pausing. Defaults: ``rumble-2`` 0.5, ``resonant-1`` 0.92.
    """

    eager_turn_probability: float | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    final_turn_probability: float | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class Reson8RealtimeSTTSettings(Reson8STTSettings):
    """Settings for ``Reson8RealtimeSTTService``.

    Parameters:
        interim_results: Push interim (partial) transcripts. Default True.
        diarize: Label each transcript with its dominant speaker.
        max_speakers: Upper bound on distinct speakers (1-8). ``None`` lets
            Reson8 decide.
    """

    interim_results: bool | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    diarize: bool | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    max_speakers: int | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)


@dataclass
class Reson8PrerecordedSTTSettings(Reson8STTSettings):
    """Settings for ``Reson8PrerecordedSTTService``.

    Parameters:
        diarize: Split each utterance into per-speaker transcripts.
        max_speakers: Upper bound on distinct speakers (1-8).
    """

    diarize: bool | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
    max_speakers: int | NotGiven | None = field(default_factory=lambda: NOT_GIVEN)
