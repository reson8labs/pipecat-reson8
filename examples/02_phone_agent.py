"""Phone agent over Twilio (or Telnyx, Plivo, Exotel) with Reson8 at 8 kHz.

Telephony audio is 8 kHz. Reson8 receives it at that rate as raw PCM, so no
upsampling happens on the way. A custom model holds the business's vocabulary,
and a multilingual caller base is handled with a language list.

    export RESON8_API_KEY=... OPENAI_API_KEY=... CARTESIA_API_KEY=...
    export RESON8_CUSTOM_MODEL_ID=...     # optional, see 04_custom_vocabulary.py
    python examples/02_phone_agent.py -t twilio -x your-ngrok-host.ngrok.io
"""

import os
from collections.abc import Callable

from _common import run_agent
from dotenv import load_dotenv
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

from pipecat_reson8 import Reson8STTService

load_dotenv(override=True)

transport_params: dict[str, Callable[[], TransportParams]] = {
    name: lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True)
    for name in ("twilio", "telnyx", "plivo", "exotel")
}


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(runner_args, transport_params)
    stt = Reson8STTService(
        sample_rate=8000,
        enable_eager_end_of_turn=True,
        settings=Reson8STTService.Settings(
            languages=[Language.NL, Language.EN, Language.DE],
            custom_model_id=os.getenv("RESON8_CUSTOM_MODEL_ID"),
            # Callers spell out account numbers and dates; keep digits.
            number_format="digits",
            filler_mode="clean",
        ),
    )
    await run_agent(transport, stt, audio_in_sample_rate=8000, audio_out_sample_rate=8000)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
