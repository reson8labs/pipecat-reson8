#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 model registry: what each model supports, and settings validation.

Reson8 rejects a request that sets a parameter its model doesn't support, so
the services validate settings against this registry up front and report a
clear error instead of a refused connection.

A model slug that isn't in the registry (one released after this package) is
passed through as-is with a warning and no capability checks.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

PRERECORDED = "prerecorded"
REALTIME = "realtime"
TURNS = "turns"
ALL_ENDPOINTS = frozenset({PRERECORDED, REALTIME, TURNS})

DEFAULT_MODEL = "rumble-2"

MAX_INLINE_PHRASES = 250
MAX_CUSTOM_PHRASES = 50_000
MAX_PHRASE_CHARS = 255
MAX_SPEAKERS = 8
FILLER_MODES = ("clean", "natural", "verbatim")
NUMBER_FORMATS = ("digits", "words")

_RUMBLE_2_LANGUAGES = frozenset(
    (  # noqa: SIM905
        "af sq ar az eu be bn bs bg yue ca ceb zh hr cs da nl en et fil fi fr fy gl de el hi hu "
        "is id it ja jv ko lv lt mk ms mt mr nb fa pl pt ro ru sr sk sl es sv ta th tr uk vi"
    ).split()
)

_RUMBLE_2_FLASH_LANGUAGES = _RUMBLE_2_LANGUAGES - frozenset(
    ["az", "be", "bg", "et", "fy", "gl", "jv", "mr", "sk", "sl", "ta"]
)


# Only forward parameters the integration doesn't already own. In particular,
# never let extra change the audio format after the service has encoded it.
_RESERVED_QUERY_PARAMS = frozenset(
    {
        "model",
        "encoding",
        "sample_rate",
        "channels",
        "language",
        "phrases",
        "custom_model_id",
        "bias_strength",
        "filler_mode",
        "number_format",
        "include_timestamps",
        "include_words",
        "include_language",
        "include_confidence",
        "include_interim",
        "diarize",
        "max_speakers",
        "eager_turn_probability",
        "final_turn_probability",
    }
)


class Reson8ConfigError(ValueError):
    """Settings that Reson8 would reject, caught before connecting."""


@dataclass(frozen=True)
class Reson8Model:
    """What one Reson8 model supports.

    Parameters:
        slug: Value of the ``model`` query parameter.
        endpoints: Endpoints the model is served on.
        languages: Language codes the model transcribes.
        details: Timestamps, word-level detail, confidence and detected language.
        diarization: Speaker labels (realtime and prerecorded endpoints).
        biasing: Inline phrases, custom models and bias strength.
        filler_mode: Filler-word handling.
        number_format: Number formatting.
        eager_turn_probability: Default early end-of-turn threshold on the
            turns endpoint. Each model has its own scale.
        final_turn_probability: Default committed end-of-turn threshold.
        max_audio_hours: Longest prerecorded audio the model accepts.
        note: One line on what the model is for.
    """

    slug: str
    endpoints: frozenset[str]
    languages: frozenset[str]
    details: bool = True
    diarization: bool = True
    biasing: bool = True
    filler_mode: bool = True
    number_format: bool = False
    eager_turn_probability: float | None = None
    final_turn_probability: float | None = None
    max_audio_hours: int = 12
    note: str = ""


MODELS: dict[str, Reson8Model] = {
    m.slug: m
    for m in (
        Reson8Model(
            slug="rumble-2",
            endpoints=ALL_ENDPOINTS,
            languages=_RUMBLE_2_LANGUAGES,
            number_format=True,
            eager_turn_probability=0.3,
            final_turn_probability=0.5,
            note="Most accurate. Recommended for most use cases.",
        ),
        Reson8Model(
            slug="rumble-2-flash",
            endpoints=frozenset({PRERECORDED}),
            languages=_RUMBLE_2_FLASH_LANGUAGES,
            details=False,
            diarization=False,
            biasing=False,
            filler_mode=False,
            max_audio_hours=4,
            note="Fastest. Prerecorded only, plain text only.",
        ),
    )
}

_warned: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


def get_model(slug: str | None) -> Reson8Model | None:
    """Look up a model, or None for a slug this package doesn't know."""
    return MODELS.get(slug or DEFAULT_MODEL)


def models_for(endpoint: str) -> list[str]:
    """Slugs of the models served on an endpoint."""
    return [m.slug for m in MODELS.values() if endpoint in m.endpoints]


def find_issues(
    endpoint: str, options: Mapping[str, Any], *, self_hosted: bool = False
) -> list[str]:
    """Return what Reson8 would reject in these options, as readable messages.

    Args:
        endpoint: ``prerecorded``, ``realtime`` or ``turns``.
        options: Canonical options (see ``pipecat_reson8._wire``). Unset options
            are absent or None.
        self_hosted: Whether the target is a self-hosted deployment.
    """
    issues: list[str] = []
    slug = options.get("model") or DEFAULT_MODEL
    model = MODELS.get(slug)

    def is_set(name: str) -> bool:
        value = options.get(name)
        return value is not None and value is not False and value != [] and value != ""

    # --- Checks that hold for any model ---------------------------------
    conflicts = _RESERVED_QUERY_PARAMS.intersection(options.get("extra") or {})
    if conflicts:
        issues.append(f"extra cannot override reserved parameters: {', '.join(sorted(conflicts))}")
    phrases = options.get("phrases") or []
    if isinstance(phrases, (str, bytes, bytearray)) or any(not isinstance(p, str) for p in phrases):
        issues.append("Pass phrases as a list of strings, even for a single phrase")
        phrases = []
    if len(phrases) > MAX_INLINE_PHRASES:
        issues.append(
            f"{len(phrases)} inline phrases; Reson8 accepts {MAX_INLINE_PHRASES} per request. "
            "Put larger vocabularies in a custom model (custom_model_id)."
        )
    for phrase in phrases:
        if len(phrase) > MAX_PHRASE_CHARS:
            issues.append(f"phrase longer than {MAX_PHRASE_CHARS} characters: {phrase[:40]!r}...")
        if "," in phrase:
            issues.append(
                f"phrase {phrase!r} contains a comma; inline phrases are comma-separated. "
                "Put it in a custom model instead."
            )
    if is_set("bias_strength") and options["bias_strength"] < 0:
        issues.append("bias_strength must be non-negative")
    if is_set("filler_mode") and options["filler_mode"] not in FILLER_MODES:
        issues.append(f"filler_mode must be one of {', '.join(FILLER_MODES)}")
    if is_set("number_format") and options["number_format"] not in NUMBER_FORMATS:
        issues.append(f"number_format must be one of {', '.join(NUMBER_FORMATS)}")
    if options.get("max_speakers") is not None and not 1 <= options["max_speakers"] <= MAX_SPEAKERS:
        issues.append(f"max_speakers must be between 1 and {MAX_SPEAKERS}")
    if is_set("diarize") and endpoint == TURNS:
        issues.append(
            "the turns endpoint doesn't support diarization; use Reson8RealtimeSTTService"
        )
    if self_hosted and (is_set("phrases") or is_set("custom_model_id")):
        issues.append("self-hosted Reson8 doesn't support phrases or custom models")

    eager = options.get("eager_turn_probability")
    final = options.get("final_turn_probability")
    for name, value in (("eager_turn_probability", eager), ("final_turn_probability", final)):
        if value is not None and not 0 <= value <= 1:
            issues.append(f"{name} must be between 0 and 1")

    if model is None:
        _warn_once(
            f"unknown:{slug}",
            f"Reson8 model {slug!r} is not known to this version of pipecat-reson8; "
            "passing it through without capability checks",
        )
        if eager is not None and final is not None and eager >= final:
            issues.append("eager_turn_probability must be below final_turn_probability")
        return issues

    # --- Model-specific checks -----------------------------------------
    if endpoint not in model.endpoints:
        issues.append(
            f"model {slug!r} is not available on the {endpoint} endpoint "
            f"(available there: {', '.join(models_for(endpoint))})"
        )

    unsupported = {
        "details": ("include_timestamps", "include_words", "include_confidence"),
        "diarization": ("diarize",),
        "biasing": ("phrases", "custom_model_id", "bias_strength"),
        "filler_mode": ("filler_mode",),
        "number_format": ("number_format",),
    }
    for capability, names in unsupported.items():
        if getattr(model, capability):
            continue
        for name in names:
            if is_set(name):
                supporting = [m.slug for m in MODELS.values() if getattr(m, capability)]
                issues.append(
                    f"model {slug!r} doesn't support {name} (supported by: {', '.join(supporting)})"
                )

    if endpoint == TURNS and (eager is not None or final is not None):
        effective_eager = eager if eager is not None else model.eager_turn_probability
        effective_final = final if final is not None else model.final_turn_probability
        if (
            effective_eager is not None
            and effective_final is not None
            and effective_eager >= effective_final
        ):
            issues.append(
                f"eager_turn_probability ({effective_eager}) must be below "
                f"final_turn_probability ({effective_final}) for {slug!r}, whose defaults are "
                f"{model.eager_turn_probability} and {model.final_turn_probability}. "
                "Thresholds are on a per-model scale and don't transfer between models."
            )

    for code in options.get("language") or []:
        if code not in model.languages:
            _warn_once(
                f"language:{slug}:{code}",
                f"Reson8 model {slug!r} doesn't list language {code!r} as supported",
            )

    return issues


def validate(endpoint: str, options: Mapping[str, Any], *, self_hosted: bool = False) -> None:
    """Raise ``Reson8ConfigError`` if Reson8 would reject these options."""
    issues = find_issues(endpoint, options, self_hosted=self_hosted)
    if issues:
        raise Reson8ConfigError("Invalid Reson8 settings: " + "; ".join(issues))
