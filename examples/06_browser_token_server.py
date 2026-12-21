"""Issue short-lived tokens to an authenticated local demo client.

    export RESON8_API_KEY=...
    export RESON8_DEMO_TOKEN="$(openssl rand -hex 32)"
    uv run --extra examples uvicorn examples.06_browser_token_server:app

In another terminal with the same demo token, POST /reson8-token using
Authorization: Bearer <RESON8_DEMO_TOKEN>. Keep both secrets out of browser
bundles. Before deploying, replace the demo token with your application's
session authentication and enforce per-user limits across workers.
"""

import os
import secrets
import time
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from pipecat_reson8 import Reson8Client, Reson8STTService

load_dotenv()

app = FastAPI()
bearer = HTTPBearer()
_next_issue = 0.0


async def fresh_token() -> str:
    """Get a fresh token for a server-side Pipecat connection."""
    async with Reson8Client() as client:
        return (await client.create_access_token()).access_token


@app.post("/reson8-token")
async def reson8_token(
    response: Response,
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer)],
) -> dict[str, str | int]:
    """Allow one exchange per five seconds for the single local demo user."""
    global _next_issue
    api_key = os.getenv("RESON8_API_KEY")
    if not api_key:
        raise HTTPException(503, "Configure RESON8_API_KEY")
    expected = os.getenv("RESON8_DEMO_TOKEN")
    if not expected or expected == api_key:
        raise HTTPException(503, "Configure a separate RESON8_DEMO_TOKEN")
    if not secrets.compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"})

    now = time.monotonic()
    if now < _next_issue:
        raise HTTPException(429, "Try again later", headers={"Retry-After": "5"})
    _next_issue = now + 5
    response.headers["Cache-Control"] = "no-store"
    async with Reson8Client() as client:
        token = await client.create_access_token()
    return {"access_token": token.access_token, "expires_in": token.expires_in}


def make_stt() -> Reson8STTService:
    """An STT service that never sees the API key."""
    return Reson8STTService(token_provider=fresh_token)
