"""Hand browsers and mobile apps a short-lived Reson8 token, never the API key.

Tokens last 10 minutes. On the server side of a Pipecat bot that only holds
tokens, pass a `token_provider` so each reconnect gets a fresh one.

    export RESON8_API_KEY=...
    uvicorn examples.06_browser_token_server:app   # GET /reson8-token
"""

from dotenv import load_dotenv
from fastapi import FastAPI

from pipecat_reson8 import Reson8Client, Reson8STTService

load_dotenv(override=True)

app = FastAPI()
reson8 = Reson8Client()


@app.get("/reson8-token")
async def reson8_token() -> dict[str, str | int]:
    token = await reson8.create_access_token()
    return {"access_token": token.access_token, "expires_in": token.expires_in}


async def fresh_token() -> str:
    return (await reson8.create_access_token()).access_token


def make_stt() -> Reson8STTService:
    """An STT service that never sees the API key."""
    return Reson8STTService(token_provider=fresh_token)
