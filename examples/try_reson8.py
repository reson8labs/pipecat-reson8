#!/usr/bin/env python
#
# Copyright (c) 2026, Resonate Labs B.V.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Try Reson8 locally with nothing but your API key.

Talk into your microphone and watch Reson8 transcribe you live, detect when
you start and stop talking, and report how fast each turn came back. No LLM,
no TTS, no other accounts.

Commands:

    python examples/try_reson8.py                  # live from your microphone (turns)
    python examples/try_reson8.py mic --realtime --diarize   # realtime, speaker labels
    python examples/try_reson8.py stream call.wav  # play a WAV through the live pipeline
    python examples/try_reson8.py file call.wav    # transcribe a recording in one request
    python examples/try_reson8.py file call.wav --compare    # rumble-2 vs rumble-2-flash
    python examples/try_reson8.py check            # just check the API key
    python examples/try_reson8.py devices          # list microphones

Useful options: --language en (repeat or comma-separate for several),
--phrases "Reson8,Pipecat", --model resonant-1, --final 0.4 (end turns sooner).

The API key is read from --api-key, then RESON8_API_KEY (or a .env file), and
asked for if neither is set.
"""

import argparse
import asyncio
import contextlib
import getpass
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

from loguru import logger

if "--debug" not in sys.argv:
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    MetricsFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.metrics.metrics import STTUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.workers.runner import WorkerRunner

from pipecat_reson8 import (
    MODELS,
    Reson8Client,
    Reson8ConfigError,
    Reson8Error,
    Reson8RealtimeSTTService,
    Reson8TurnsSTTService,
)

# --- Terminal output -----------------------------------------------------------

TTY = sys.stdout.isatty()


def color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if TTY else text


def dim(t: str) -> str:
    return color(t, "2")


def green(t: str) -> str:
    return color(t, "32")


def red(t: str) -> str:
    return color(t, "31")


def bold(t: str) -> str:
    return color(t, "1")


def cyan(t: str) -> str:
    return color(t, "36")


def live_line(text: str) -> None:
    """Overwrite the current line (interim text)."""
    if TTY:
        width = os.get_terminal_size().columns - 1 if sys.stdout.isatty() else 120
        sys.stdout.write("\r\033[K" + text[:width])
        sys.stdout.flush()


def final_line(text: str) -> None:
    if TTY:
        sys.stdout.write("\r\033[K")
    print(text, flush=True)


# --- API key -------------------------------------------------------------------


def load_dotenv_files() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for path in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        if path.exists():
            load_dotenv(path, override=False)


def get_api_key(arg_key: str | None) -> str:
    load_dotenv_files()
    key = arg_key or os.getenv("RESON8_API_KEY")
    if key:
        return key.strip()
    print(bold("Reson8 API key needed.") + " Create one at https://console.reson8.dev")
    key = getpass.getpass("Paste your API key (hidden): ").strip()
    if not key:
        sys.exit(red("No API key given."))
    if input("Save it to .env in this folder for next time? [y/N] ").strip().lower() == "y":
        env = Path.cwd() / ".env"
        with env.open("a") as f:
            f.write(f"\nRESON8_API_KEY={key}\n")
        print(dim(f"Saved to {env}. Keep this file out of git."))
    return key


async def check_key(api_key: str, base_url: str | None) -> bool:
    """Validate the key with a token request, which transcribes nothing."""
    try:
        async with Reson8Client(api_key=api_key, base_url=base_url) as client:
            await client.create_access_token()
        print(green("✓ API key works"))
        return True
    except Reson8Error as e:
        if e.status_code == 401:
            print(red("✗ Reson8 rejected the API key (401). Check it in the console."))
        else:
            print(red(f"✗ {e}"))
    except Exception as e:
        print(red(f"✗ Couldn't reach Reson8: {e}"))
    return False


# --- Live transcription ----------------------------------------------------------


class Printer(FrameProcessor):
    """Prints interim and final transcripts, and keeps session stats."""

    def __init__(self, show_speakers: bool) -> None:
        super().__init__()
        self._show_speakers = show_speakers
        self.turns = 0
        self.audio_seconds = 0.0
        self.commit_delays_ms: list[float] = []
        self._candidate_at: dict[str, float] = {}

    def candidate(self, text: str) -> None:
        # When did Reson8 first propose this exact text as the end of the turn?
        self._candidate_at.setdefault(text, time.monotonic())

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            live_line(cyan("● speaking..."))
        elif isinstance(frame, InterimTranscriptionFrame):
            live_line(dim("… " + frame.text))
        elif isinstance(frame, TranscriptionFrame):
            self.turns += 1
            details = []
            if frame.language:
                details.append(str(frame.language.value))
            first = self._candidate_at.get(frame.text)
            if first is not None:
                delay = (time.monotonic() - first) * 1000
                self.commit_delays_ms.append(delay)
                details.append(f"early guess {delay:.0f} ms before commit")
            self._candidate_at.clear()
            who = ""
            if self._show_speakers and frame.speaker:
                who = bold(f"Speaker {frame.speaker.number}: ")
            suffix = dim(f"  [{', '.join(details)}]") if details else ""
            final_line(f"{green('▶')} {who}{frame.text}{suffix}")
        elif isinstance(frame, MetricsFrame):
            for data in frame.data:
                if isinstance(data, STTUsageMetricsData):
                    self.audio_seconds += data.value.audio_seconds
        await self.push_frame(frame, direction)

    def summary(self) -> None:
        print()
        line = f"{self.turns} transcript(s), {self.audio_seconds:.1f} s of audio sent"
        if self.commit_delays_ms:
            avg = sum(self.commit_delays_ms) / len(self.commit_delays_ms)
            line += (
                f". On average the final text was known {avg:.0f} ms before Reson8 "
                "committed the turn: the head start an agent gets with eager end of turn"
            )
        print(dim(line + "."))


def build_stt(
    args: argparse.Namespace, api_key: str
) -> Reson8RealtimeSTTService | Reson8TurnsSTTService:
    languages = [code for item in args.language for code in item.split(",") if code]
    phrases = [p for p in (args.phrases or "").split(",") if p.strip()]
    common: dict[str, Any] = {
        "model": args.model,
        "languages": languages or None,
        "phrases": phrases or None,
        "filler_mode": args.fillers,
    }
    if args.realtime:
        return Reson8RealtimeSTTService(
            api_key=api_key,
            base_url=args.base_url,
            flush_on_vad_stop=False,
            settings=Reson8RealtimeSTTService.Settings(
                **common, diarize=args.diarize, interim_results=True
            ),
        )
    if args.diarize:
        sys.exit(red("Speaker labels need --realtime (the turns endpoint has no diarization)."))
    return Reson8TurnsSTTService(
        api_key=api_key,
        base_url=args.base_url,
        settings=Reson8TurnsSTTService.Settings(
            **common,
            eager_turn_probability=args.eager,
            final_turn_probability=args.final,
        ),
    )


def describe_session(args: argparse.Namespace) -> None:
    mode = "realtime" if args.realtime else "turns (Reson8 detects when you stop talking)"
    langs = ",".join(args.language) or "auto-detect"
    print(dim(f"Model {args.model} · {mode} · language {langs}"))


async def run_live(args: argparse.Namespace, api_key: str, source_path: Path | None) -> None:
    try:
        stt = build_stt(args, api_key)
    except Reson8ConfigError as e:
        sys.exit(red(str(e)))
    printer = Printer(show_speakers=args.diarize)

    if isinstance(stt, Reson8TurnsSTTService):

        @stt.event_handler("on_turn_end_candidate")
        async def on_candidate(service: Reson8TurnsSTTService, text: str) -> None:
            printer.candidate(text)

    @stt.event_handler("on_connection_error")
    async def on_connection_error(service: object, error: str) -> None:
        final_line(red(f"✗ {error}"))

    if source_path is None:
        transport = make_mic_transport(args.device)
        processors = [transport.input(), stt, printer]
        sample_rate = args.rate
    else:
        processors = [stt, printer]
        with wave.open(str(source_path)) as w:
            sample_rate = w.getframerate()

    task = PipelineWorker(
        Pipeline(processors),
        params=PipelineParams(
            audio_in_sample_rate=sample_rate, enable_metrics=True, enable_usage_metrics=True
        ),
        idle_timeout_secs=None,
    )

    describe_session(args)
    if source_path is None:
        print(bold("Listening. Talk, pause, talk again. Ctrl+C to stop.\n"))
        feeder = None
    else:
        print(bold(f"Streaming {source_path.name} in real time. Ctrl+C to stop.\n"))
        feeder = asyncio.create_task(feed_wav(task, source_path))

    try:
        runner = WorkerRunner(handle_sigint=True)
        await runner.add_workers(task)
        await runner.run()
    finally:
        if feeder:
            feeder.cancel()
        printer.summary()


def make_mic_transport(device: int | None) -> BaseTransport:
    try:
        from pipecat.transports.local.audio import (
            LocalAudioTransport,
            LocalAudioTransportParams,
        )
    except (ImportError, ModuleNotFoundError):
        sys.exit(
            red("Microphone support needs PyAudio.\n")
            + "  macOS:   brew install portaudio && pip install 'pipecat-ai[local]'\n"
            + "  Ubuntu:  sudo apt install portaudio19-dev && pip install 'pipecat-ai[local]'\n"
            + "  Windows: pip install 'pipecat-ai[local]'\n"
            + "Or try without a mic:  python examples/try_reson8.py stream your.wav"
        )
    return LocalAudioTransport(
        LocalAudioTransportParams(audio_in_enabled=True, input_device_index=device)
    )


def read_wav_mono16(path: Path) -> tuple[bytes, int]:
    import numpy as np

    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            sys.exit(
                red(
                    "stream needs a 16-bit PCM WAV. "
                    "Convert with: ffmpeg -i in.x -ac 1 -ar 16000 out.wav"
                )
            )
        rate, channels = w.getframerate(), w.getnchannels()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples.tobytes(), rate


async def feed_wav(task: PipelineWorker, path: Path) -> None:
    """Queue a WAV as 20 ms microphone frames, in real time, then 2 s of silence."""
    audio, rate = read_wav_mono16(path)
    chunk = rate * 2 // 50  # 20 ms
    audio += b"\x00" * (rate * 2 * 2)
    start = time.monotonic()
    for i, offset in enumerate(range(0, len(audio), chunk)):
        frame = InputAudioRawFrame(
            audio=audio[offset : offset + chunk], sample_rate=rate, num_channels=1
        )
        await task.queue_frame(frame)
        # Pace to real time, so turn detection behaves as with a live speaker.
        await asyncio.sleep(max(0.0, start + (i + 1) * 0.02 - time.monotonic()))
    await task.queue_frame(EndFrame())


# --- Prerecorded --------------------------------------------------------------------


async def run_file(args: argparse.Namespace, api_key: str, path: Path) -> None:
    models = ["rumble-2", "rumble-2-flash"] if args.compare else [args.model]
    languages = [code for item in args.language for code in item.split(",") if code]
    async with Reson8Client(api_key=api_key, base_url=args.base_url) as client:
        for model in models:
            rich = model != "rumble-2-flash"
            options: dict[str, Any] = {
                "model": model,
                "languages": languages or None,
                "diarize": args.diarize and rich,
                "include_language": rich,
                "include_timestamps": rich,
            }
            if rich and args.fillers:
                options["filler_mode"] = args.fillers
            print(bold(f"\n{model}") + dim(f" · {path.name}"))
            started = time.monotonic()
            try:
                t = await client.transcribe(path, **options)
            except (Reson8Error, Reson8ConfigError) as e:
                print(red(f"✗ {e}"))
                continue
            took = time.monotonic() - started
            if t.segments:
                for s in t.segments:
                    at = f"{(s.start_ms or 0) / 1000:6.1f}s " if s.start_ms is not None else ""
                    print(f"{dim(at)}{bold(f'Speaker {s.speaker_id + 1}:')} {s.text}")
            else:
                print(t.text or dim("(no speech found)"))
            info = [f"{took:.2f} s round trip"]
            if t.duration_ms:
                info.append(f"{t.duration_ms / 1000:.1f} s of speech")
            if t.language:
                info.append(f"language {t.language}")
            print(dim(" · ".join(info)))


# --- CLI ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Try Reson8 speech-to-text locally with only an API key.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Commands:")[1],
    )
    parser.add_argument(
        "command", nargs="?", default="mic", choices=["mic", "stream", "file", "check", "devices"]
    )
    parser.add_argument(
        "path", nargs="?", help="Audio file for 'stream' (WAV) or 'file' (WAV, MP4, M4A...)"
    )
    parser.add_argument("--api-key", help="Reson8 API key (default: RESON8_API_KEY or .env)")
    parser.add_argument(
        "--model", default="rumble-2", choices=sorted(MODELS), help="Default: rumble-2"
    )
    parser.add_argument(
        "--language", action="append", default=[], help="e.g. en, or nl,en for several"
    )
    parser.add_argument(
        "--phrases", help="Comma-separated terms to bias toward, e.g. 'Reson8,Pipecat'"
    )
    parser.add_argument(
        "--fillers", choices=["clean", "natural", "verbatim"], help="Filler words (um, uh)"
    )
    parser.add_argument(
        "--realtime", action="store_true", help="Realtime endpoint instead of turns"
    )
    parser.add_argument("--diarize", action="store_true", help="Speaker labels (realtime or file)")
    parser.add_argument("--eager", type=float, help="Early end-of-turn threshold (turns)")
    parser.add_argument(
        "--final", type=float, help="Turn commit threshold; lower ends turns sooner"
    )
    parser.add_argument(
        "--compare", action="store_true", help="file: run rumble-2 and rumble-2-flash"
    )
    parser.add_argument("--device", type=int, help="Microphone index (see 'devices')")
    parser.add_argument("--rate", type=int, default=16000, help="Mic sample rate (default 16000)")
    parser.add_argument("--base-url", help="Regional or self-hosted endpoint")
    parser.add_argument("--debug", action="store_true", help="Show Pipecat's logs")
    args = parser.parse_args()
    if args.diarize and not args.realtime and args.command in ("mic", "stream"):
        sys.exit(red("Speaker labels need --realtime (the turns endpoint has no diarization)."))
    if args.command in ("stream", "file") and not (args.path and Path(args.path).exists()):
        sys.exit(
            red(f"'{args.command}' needs an audio file that exists, e.g. {args.command} call.wav")
        )
    return args


def list_devices() -> None:
    try:
        import pyaudio  # ty: ignore[import-not-found]
    except ImportError:
        sys.exit(
            red(
                "Needs PyAudio: pip install 'pipecat-ai[local]' "
                "(macOS: brew install portaudio first)"
            )
        )
    pa = pyaudio.PyAudio()
    default = pa.get_default_input_device_info().get("index") if pa.get_device_count() else None
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0:
            mark = green(" (default)") if i == default else ""
            print(f"{i:3d}  {info['name']}{mark}")
    pa.terminate()


async def main() -> None:
    args = parse_args()
    if args.debug:
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")

    if args.command == "devices":
        list_devices()
        return

    api_key = get_api_key(args.api_key)
    if not await check_key(api_key, args.base_url):
        sys.exit(1)
    if args.command == "check":
        return
    if args.command == "file":
        await run_file(args, api_key, Path(args.path))
    elif args.command == "stream":
        await run_live(args, api_key, Path(args.path))
    else:
        await run_live(args, api_key, None)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
