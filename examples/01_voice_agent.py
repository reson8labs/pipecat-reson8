"""Voice agent with Reson8's turn detection. The default setup for most bots.

Reson8 decides when the user starts and stops talking, so there's no local VAD
or turn analyzer. Eager end of turn starts the LLM on Reson8's early
end-of-turn candidate to cut response latency.

    export RESON8_API_KEY=... OPENAI_API_KEY=... CARTESIA_API_KEY=...
    python examples/01_voice_agent.py      # open http://localhost:7860/client
"""

from collections.abc import Callable

from _common import run_agent
from dotenv import load_dotenv
from loguru import logger
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams

from pipecat_reson8 import Reson8STTService

load_dotenv(override=True)

transport_params: dict[str, Callable[[], TransportParams]] = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "daily": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(runner_args, transport_params)
    stt = Reson8STTService(
        enable_eager_end_of_turn=True,
        settings=Reson8STTService.Settings(
            # Pin one language for best quality; use `languages=[...]` for
            # multilingual callers.
            language=Language.EN,
            phrases=["Reson8", "Pipecat"],
            # Lower ends turns sooner; rumble-2 defaults to 0.5.
            final_turn_probability=0.5,
        ),
    )

    @stt.event_handler("on_turn_end")
    async def on_turn_end(service: Reson8STTService, transcript: str) -> None:
        logger.info(f"User: {transcript}")

    await run_agent(transport, stt)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
