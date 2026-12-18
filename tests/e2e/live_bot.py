"""A Pipecat voice bot, and a caller that talks to it over a local websocket."""

import asyncio
import base64
import contextlib
import itertools
import json
import socket
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import websockets
from pipecat.audio.g711 import pcm_to_ulaw
from pipecat.audio.utils import create_file_resampler
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.services.stt_service import STTService
from pipecat.transports.websocket.server import (
    SingleClientWebsocketServerParams,
    SingleClientWebsocketServerTransport,
)
from pipecat.workers.runner import WorkerRunner

FIXTURE = Path(__file__).parent / "fixtures" / "turn-taking.wav"
FRAME_SECONDS = 0.02
CALL_SECONDS = 45.0
STREAM_SID = "MZe2e"
_WEB_SERIALIZER = ProtobufFrameSerializer()

Caller = Literal["web", "phone"]


@dataclass(frozen=True)
class Credentials:
    api_key: str
    base_url: str | None


@dataclass(frozen=True)
class Entry:
    seconds: float
    kind: str
    text: str


class Timeline:
    """What happened during a call, timed from the caller's first audio frame.

    ``finished`` is set on an error, or on the reply to the second utterance.
    """

    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.finished = asyncio.Event()
        self._start: float | None = None

    def start(self) -> None:
        self._start = time.monotonic()

    def record(self, kind: str, text: str = "") -> None:
        seconds = time.monotonic() - self._start if self._start is not None else 0.0
        self.entries.append(Entry(seconds, kind, text))
        if kind == "error" or (kind == "reply" and "life" in text.lower()):
            self.finished.set()

    def texts(self, kind: str) -> list[str]:
        return [e.text for e in self.entries if e.kind == kind]

    def kinds_before_each(self, kind: str) -> list[set[str]]:
        """For each entry of ``kind``, the kinds recorded since the previous one."""
        result: list[set[str]] = []
        since: set[str] = set()
        for entry in self.entries:
            if entry.kind == kind:
                result.append(since)
                since = set()
            else:
                since.add(entry.kind)
        return result

    def render(self, title: str) -> str:
        lines = [f"{e.seconds:7.2f}s  {e.kind:<11} {e.text}" for e in self.entries]
        return "\n".join([title, *lines])


class TimelineObserver(BaseObserver):
    """Records the STT service's transcripts and errors from anywhere in the pipeline."""

    def __init__(self, stt: STTService, timeline: Timeline) -> None:
        super().__init__()
        self._stt = stt
        self._timeline = timeline
        self._seen: set[int] = set()
        self._last_interim = ""

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if frame.id in self._seen:
            return
        if isinstance(frame, ErrorFrame):
            self._seen.add(frame.id)
            self._timeline.record("error", frame.error)
        elif data.source is self._stt:
            if isinstance(frame, InterimTranscriptionFrame):
                if frame.text != self._last_interim:
                    self._last_interim = frame.text
                    self._timeline.record("interim", frame.text)
            elif isinstance(frame, EagerTranscriptionFrame):
                self._timeline.record("eager", frame.text)
            elif isinstance(frame, TranscriptionFrame):
                self._timeline.record("final", frame.text)
            self._seen.add(frame.id)


def _last_user_text(context: LLMContext) -> str:
    for message in reversed(context.get_messages()):
        if isinstance(message, dict) and message.get("role") == "user":
            content: Any = message.get("content")
            if isinstance(content, str):
                return content
            return " ".join(part.get("text", "") for part in content or [])
    return ""


class EchoLLM(LLMService):
    """Answers each user turn with "You said: <the user's words>"."""

    def __init__(self) -> None:
        super().__init__(
            settings=LLMSettings(
                model=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            )
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self.push_frame(LLMFullResponseStartFrame())
            await self._push_llm_text(f"You said: {_last_user_text(frame.context)}")
            await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _sample_rate(caller: Caller) -> int:
    return 8000 if caller == "phone" else 16000


def _serializer(caller: Caller) -> FrameSerializer:
    if caller == "phone":
        return TwilioFrameSerializer(
            stream_sid=STREAM_SID,
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
        )
    return ProtobufFrameSerializer()


def _read_fixture() -> tuple[bytes, int]:
    with wave.open(str(FIXTURE)) as wav:
        return wav.readframes(wav.getnframes()), wav.getframerate()


async def read_speech(sample_rate: int) -> bytes:
    """The fixture as 16-bit mono PCM at ``sample_rate``."""
    pcm, source_rate = await asyncio.to_thread(_read_fixture)
    if source_rate == sample_rate:
        return pcm
    return await create_file_resampler().resample(pcm, source_rate, sample_rate)


async def _encode(caller: Caller, pcm: bytes, sample_rate: int) -> str | bytes:
    if caller == "phone":
        payload = base64.b64encode(pcm_to_ulaw(pcm)).decode()
        return json.dumps(
            {"event": "media", "streamSid": STREAM_SID, "media": {"payload": payload}}
        )
    frame = OutputAudioRawFrame(audio=pcm, sample_rate=sample_rate, num_channels=1)
    [data] = await _WEB_SERIALIZER.serialize(frame)
    return data


async def call(url: str, caller: Caller, hang_up: asyncio.Event, timeline: Timeline) -> None:
    """Streams the fixture in real time, then silence like an open microphone."""
    sample_rate = _sample_rate(caller)
    speech = await read_speech(sample_rate)
    frame_bytes = int(sample_rate * FRAME_SECONDS) * 2
    loop = asyncio.get_running_loop()
    async with websockets.connect(url) as ws:
        timeline.start()
        next_frame = loop.time()
        for offset in itertools.count(0, frame_bytes):
            if hang_up.is_set():
                break
            pcm = speech[offset : offset + frame_bytes].ljust(frame_bytes, b"\x00")
            await ws.send(await _encode(caller, pcm, sample_rate))
            next_frame += FRAME_SECONDS
            await asyncio.sleep(max(0.0, next_frame - loop.time()))


async def run_call(stt: STTService, *, caller: Caller, local_vad: bool) -> Timeline:
    """Runs a voice bot around ``stt`` and calls it with the fixture."""
    timeline = Timeline()
    sample_rate = _sample_rate(caller)
    port = _free_port()
    transport = SingleClientWebsocketServerTransport(
        params=SingleClientWebsocketServerParams(
            audio_in_enabled=True, serializer=_serializer(caller), allowed_origins=[]
        ),
        host="127.0.0.1",
        port=port,
    )
    aggregators = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
        if local_vad
        else None,
    )
    user, assistant = aggregators.user(), aggregators.assistant()
    pipeline = Pipeline([transport.input(), stt, user, EchoLLM(), transport.output(), assistant])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=sample_rate),
        observers=[TimelineObserver(stt, timeline)],
    )

    @user.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator: object, strategy: object) -> None:
        timeline.record("turn start")

    @user.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(
        aggregator: object, strategy: object, message: UserTurnStoppedMessage
    ) -> None:
        timeline.record("user", message.content or "")

    @assistant.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(
        aggregator: object, message: AssistantTurnStoppedMessage
    ) -> None:
        timeline.record("interrupted" if message.interrupted else "reply", message.content)

    ready = asyncio.Event()

    @transport.event_handler("on_websocket_ready")
    async def on_websocket_ready(transport: object) -> None:
        ready.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    hang_up = asyncio.Event()
    try:
        await asyncio.wait_for(ready.wait(), timeout=10)
        calling = asyncio.create_task(call(f"ws://127.0.0.1:{port}", caller, hang_up, timeline))
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(timeline.finished.wait(), timeout=CALL_SECONDS)
        hang_up.set()
        await calling
    finally:
        hang_up.set()
        await worker.cancel()
        await running
    return timeline
