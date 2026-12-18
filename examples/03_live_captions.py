"""Live captions with speaker labels, no bot replies.

Uses the realtime endpoint with diarization: interim text for the live line,
final text with a speaker label for the record. Suits meetings, webinars and
call monitoring.

    export RESON8_API_KEY=...
    python examples/03_live_captions.py    # open http://localhost:7860/client
"""

from collections.abc import Callable

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_reson8 import Reson8RealtimeSTTService

load_dotenv(override=True)

transport_params: dict[str, Callable[[], TransportParams]] = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True),
    "daily": lambda: TransportParams(audio_in_enabled=True),
}


class CaptionPrinter(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            logger.info(f"   ... {frame.text}")
        elif isinstance(frame, TranscriptionFrame):
            who = f"Speaker {frame.speaker.number}" if frame.speaker else "Speaker"
            logger.info(f"{who}: {frame.text}")
        await self.push_frame(frame, direction)


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(runner_args, transport_params)
    stt = Reson8RealtimeSTTService(
        # No VAD in this pipeline, so there's nothing to flush for.
        flush_on_vad_stop=False,
        settings=Reson8RealtimeSTTService.Settings(
            language=Language.EN,
            diarize=True,
            max_speakers=4,
            filler_mode="clean",
        ),
    )
    worker = PipelineWorker(Pipeline([transport.input(), stt, CaptionPrinter()]))

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: BaseTransport, client: object) -> None:
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
