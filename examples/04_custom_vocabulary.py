"""Keep a Reson8 custom model in step with your vocabulary, then use it.

Inline `phrases` cap at 250 per request. A custom model holds up to 50,000 and
applies to every service by `custom_model_id`. Run this whenever the catalog
changes (a cron job, a CMS webhook).

    export RESON8_API_KEY=...
    python examples/04_custom_vocabulary.py
"""

import asyncio

from dotenv import load_dotenv

from pipecat_reson8 import Reson8Client, Reson8STTService

load_dotenv(override=True)

MENU = ["pad thai", "tom kha gai", "massaman curry", "som tam", "khao soi", "larb moo"]


async def main() -> None:
    async with Reson8Client() as reson8:
        model = await reson8.sync_custom_model("Restaurant menu", MENU, description="Menu items")
        print(f"Custom model {model.id}: {model.phrase_count} phrases")

    # Use it in a pipeline:
    stt = Reson8STTService(settings=Reson8STTService.Settings(custom_model_id=model.id))
    print(f"STT ready with {stt._settings.custom_model_id}")


if __name__ == "__main__":
    asyncio.run(main())
