#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Reson8 speech-to-text for Pipecat.

Services:

- ``Reson8STTService`` (``Reson8TurnsSTTService``): voice agents, with
  Reson8's own turn detection.
- ``Reson8RealtimeSTTService``: live captions, dictation, diarization, or
  pipeline-driven turns.
- ``Reson8PrerecordedSTTService``: one request per VAD segment; the only way
  to use ``rumble-2-flash`` live.

Plus ``Reson8Client`` for post-call transcription, custom vocabulary and
access tokens.
"""

from pipecat_reson8.auth import Reson8Auth
from pipecat_reson8.client import (
    Reson8AccessToken,
    Reson8Client,
    Reson8CustomModel,
    Reson8Segment,
    Reson8Transcript,
    Reson8Word,
)
from pipecat_reson8.errors import Reson8Error
from pipecat_reson8.models import MODELS, Reson8ConfigError, Reson8Model, models_for
from pipecat_reson8.stt import (
    Reson8PrerecordedSTTService,
    Reson8PrerecordedSTTSettings,
    Reson8RealtimeSTTService,
    Reson8RealtimeSTTSettings,
    Reson8STTSettings,
    Reson8TurnsSTTService,
    Reson8TurnsSTTSettings,
)
from pipecat_reson8.version import __version__

# The turns endpoint is the default for voice agents.
Reson8STTService = Reson8TurnsSTTService

__all__ = [
    "MODELS",
    "Reson8AccessToken",
    "Reson8Auth",
    "Reson8Client",
    "Reson8ConfigError",
    "Reson8CustomModel",
    "Reson8Error",
    "Reson8Model",
    "Reson8PrerecordedSTTService",
    "Reson8PrerecordedSTTSettings",
    "Reson8RealtimeSTTService",
    "Reson8RealtimeSTTSettings",
    "Reson8STTService",
    "Reson8STTSettings",
    "Reson8Segment",
    "Reson8Transcript",
    "Reson8TurnsSTTService",
    "Reson8TurnsSTTSettings",
    "Reson8Word",
    "__version__",
    "models_for",
]
