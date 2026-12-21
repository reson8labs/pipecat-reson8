#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Behavior shared by the Reson8 STT services."""

from typing import Any, TypeVar

from loguru import logger
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.types import is_given

from pipecat_reson8._wire import from_reson8_language, resolve_base_url, to_reson8_language
from pipecat_reson8.auth import Reson8Auth, TokenProvider
from pipecat_reson8.models import find_issues, get_model, validate
from pipecat_reson8.stt.settings import Reson8STTSettings

_SettingsT = TypeVar("_SettingsT", bound=Reson8STTSettings)


class Reson8STTMixin(STTService):
    """Credentials, settings validation and language handling for Reson8 services.

    Goes first in a service's bases, ahead of the Pipecat service class.
    """

    _ENDPOINT: str
    _settings: Reson8STTSettings  # ty: ignore[incompatible-mutable-override]

    @classmethod
    def _prepare(
        cls,
        settings_cls: type[_SettingsT],
        settings: _SettingsT | None,
        default_model: str,
        *,
        api_key: str | None,
        access_token: str | None,
        token_provider: TokenProvider | None,
        self_hosted: bool,
    ) -> tuple[_SettingsT, Reson8Auth]:
        """Resolve settings and credentials, raising on anything Reson8 would reject."""
        auth = Reson8Auth(
            api_key=api_key,
            access_token=access_token,
            token_provider=token_provider,
            self_hosted=self_hosted,
        )
        resolved = settings_cls.defaults(default_model)
        if settings is not None:
            resolved.apply_update(settings)
        if resolved.model is None:
            resolved.model = default_model
        validate(cls._ENDPOINT, resolved.to_options(), self_hosted=self_hosted)
        return resolved, auth

    def _setup_reson8(self, auth: Reson8Auth, base_url: str | None) -> None:
        self._auth = auth
        self._base_url = resolve_base_url(base_url, authenticated=self._auth.has_credentials)
        # A settings delta can arrive before the previous socket finishes
        # transcribing. Its last results still belong to its original language.
        self._connected_languages: list[str] | None = None

    def can_generate_metrics(self) -> bool:
        """Reson8 services report usage and latency metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat language to a Reson8 code."""
        return to_reson8_language(language)

    def _frame_language(self, code: str | None) -> Language | None:
        """Language for a frame: what Reson8 detected, else the pinned language."""
        language = from_reson8_language(code)
        if language is None and not code:
            codes = self._connected_languages
            if codes is None:
                codes = self._settings.to_options()["language"]
            if len(codes) == 1:
                language = from_reson8_language(codes[0])
        return language

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, refusing one Reson8 would reject.

        A rejected update is reported as an error and leaves the current
        settings (and the live connection) untouched.
        """
        candidate = self._settings.copy()
        candidate.apply_update(delta)
        issues = find_issues(
            self._ENDPOINT, candidate.to_options(), self_hosted=self._auth.self_hosted
        )
        if issues:
            await self.push_error(
                error_msg=f"{self}: settings update rejected: " + "; ".join(issues),
                category=ErrorCategory.APPLICATION,
            )
            return {}

        changed = await super()._update_settings(delta)
        if "model" in changed:
            self._warn_carried_thresholds(changed)
        if changed:
            await self._on_settings_changed(changed)
        return changed

    def _warn_carried_thresholds(self, changed: dict[str, Any]) -> None:
        slug = self._settings.model
        model = get_model(slug if is_given(slug) else None)
        for name in ("eager_turn_probability", "final_turn_probability"):
            value = getattr(self._settings, name, None)
            if value is not None and name not in changed and model is not None:
                logger.warning(
                    f"{self}: model changed to {model.slug!r} but {name}={value} was tuned "
                    f"for the previous model. Thresholds don't transfer between models; "
                    f"{model.slug!r} defaults to {getattr(model, name)}."
                )

    async def _on_settings_changed(self, changed: dict[str, Any]) -> None:
        """Hook: apply changed settings. Streaming services reconnect."""
        pass
