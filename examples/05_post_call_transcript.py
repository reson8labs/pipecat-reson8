"""Transcribe a recorded call after it ends, with speakers and word timings.

Pipecat's AudioBufferProcessor can save the call as WAV; this sends the file
to Reson8's prerecorded endpoint, which is more accurate than the live
transcript and labels speakers. Use model="rumble-2-flash" when you only need
fast plain text.

    export RESON8_API_KEY=...
    python examples/05_post_call_transcript.py call.wav
"""

import asyncio
import sys

from dotenv import load_dotenv

from pipecat_reson8 import Reson8Client

load_dotenv(override=True)


async def main(path: str) -> None:
    async with Reson8Client() as reson8:
        transcript = await reson8.transcribe(
            path,
            model="rumble-2",
            diarize=True,
            max_speakers=2,
            include_timestamps=True,
            filler_mode="clean",
        )
    for segment in transcript.segments:
        start = (segment.start_ms or 0) / 1000
        print(f"[{start:7.1f}s] Speaker {segment.speaker_id + 1}: {segment.text}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
