"""Voice agent where the pipeline decides turns: Silero VAD plus Smart Turn.

Use this when you already tune turn-taking in Pipecat, or want the same turn
logic across STT providers. Reson8 still transcribes over the turns endpoint;
each VAD stop asks it to close the turn at once.

For the prerecorded flavor (one request per utterance, no billing on silence,
and Reson8's fastest model), swap in:

    stt = Reson8PrerecordedSTTService(
        settings=Reson8PrerecordedSTTService.Settings(model="rumble-2-flash")
    )

    export RESON8_API_KEY=... OPENAI_API_KEY=... CARTESIA_API_KEY=...
    python examples/07_vad_driven_turns.py
"""

from collections.abc import Callable

from _common import run_agent
from dotenv import load_dotenv
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams

from pipecat_reson8 import Reson8TurnsSTTService

load_dotenv(override=True)

transport_params: dict[str, Callable[[], TransportParams]] = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "daily": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(runner_args, transport_params)
    stt = Reson8TurnsSTTService(vad_force_turn_endpoint=True)
    await run_agent(
        transport, stt, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
