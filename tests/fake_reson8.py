"""Fake Reson8 servers that speak the documented websocket and REST protocols."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from aiohttp import web
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response


@dataclass
class Recorded:
    paths: list[str] = field(default_factory=list)
    headers: list[dict] = field(default_factory=list)
    audio_messages: int = 0
    audio_bytes: int = 0
    min_message: int = 10**9
    max_message: int = 0
    control: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)


@asynccontextmanager
async def fake_ws(script, reject_status: int | None = None):
    """Run a fake websocket server.

    ``script(ws, event, rec)`` is awaited for each event: ``("audio", n)`` with
    the number of audio messages so far, or ``("control", message_dict)``.
    """
    rec = Recorded()

    def process_request(connection, request):
        rec.paths.append(request.path)
        rec.headers.append(dict(request.headers.raw_items()))
        if reject_status:
            return Response(
                reject_status,
                "Refused",
                Headers({"X-Error-Message": "invalid api key", "Content-Length": "0"}),
                b"",
            )
        return None

    async def handler(ws):
        async for message in ws:
            if isinstance(message, bytes):
                rec.audio_messages += 1
                rec.audio_bytes += len(message)
                rec.min_message = min(rec.min_message, len(message))
                rec.max_message = max(rec.max_message, len(message))
                await script(ws, ("audio", rec.audio_messages), rec)
            else:
                data = json.loads(message)
                rec.control.append(data)
                await script(ws, ("control", data), rec)

    async with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
        port = server.sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}", rec


async def send(ws, **message):
    await ws.send(json.dumps(message))
    await asyncio.sleep(0)


@asynccontextmanager
async def fake_rest(prerecorded=None, status: int | None = None, problem: dict | None = None):
    """Run a fake REST server with Reson8's prerecorded, token and custom model APIs.

    ``prerecorded(query, body)`` returns the JSON to answer a transcription with.
    ``status``/``problem`` make every transcription fail with that error.
    """
    rec = Recorded()
    models: dict[str, dict] = {}

    def record(request, body=None):
        rec.requests.append(
            {
                "method": request.method,
                "path": request.path,
                "query": dict(request.query),
                "headers": dict(request.headers),
                "body": body,
            }
        )

    async def transcribe(request):
        body = await request.read()
        record(request, body)
        if status:
            return web.json_response(
                problem or {}, status=status, content_type="application/problem+json"
            )
        answer = prerecorded(dict(request.query), body) if prerecorded else {}
        return web.json_response(answer)

    async def token(request):
        record(request)
        if request.headers.get("Authorization") != "ApiKey good":
            return web.Response(status=401)
        return web.json_response(
            {"access_token": "tok-1", "token_type": "Bearer", "expires_in": 600}
        )

    def summary(m):
        return {
            "id": m["id"],
            "name": m["name"],
            "description": m["description"],
            "phraseCount": len(m["phrases"]),
        }

    async def create(request):
        data = await request.json()
        record(request, data)
        model_id = f"cm-{len(models) + 1}"
        models[model_id] = {"id": model_id, **data, "phrases": list(dict.fromkeys(data["phrases"]))}
        return web.json_response(summary(models[model_id]), status=201)

    async def list_models(request):
        record(request)
        return web.json_response([summary(m) for m in models.values()])

    async def get_model(request):
        record(request)
        m = models.get(request.match_info["id"])
        return web.json_response(summary(m)) if m else web.Response(status=404)

    async def delete_model(request):
        record(request)
        models.pop(request.match_info["id"], None)
        return web.Response(status=204)

    async def list_phrases(request):
        record(request)
        m = models[request.match_info["id"]]
        page, size = int(request.query.get("page", 0)), int(request.query.get("size", 100))
        chunk = m["phrases"][page * size : (page + 1) * size]
        return web.json_response(
            {
                "phrases": [{"value": p} for p in chunk],
                "page": page,
                "size": size,
                "total": len(m["phrases"]),
            }
        )

    async def add_phrases(request):
        data = await request.json()
        record(request, data)
        m = models[request.match_info["id"]]
        added = [p for p in dict.fromkeys(data["phrases"]) if p not in m["phrases"]]
        m["phrases"].extend(added)
        return web.json_response(
            {"added": len(added), "skipped": len(data["phrases"]) - len(added)}
        )

    async def delete_phrases(request):
        data = await request.json()
        record(request, data)
        m = models[request.match_info["id"]]
        gone = [p for p in data["phrases"] if p in m["phrases"]]
        m["phrases"] = [p for p in m["phrases"] if p not in gone]
        return web.json_response(
            {"deleted": len(gone), "skipped": len(data["phrases"]) - len(gone)}
        )

    app = web.Application(client_max_size=1024**3)
    app.router.add_post("/v1/speech-to-text/prerecorded", transcribe)
    app.router.add_post("/v1/auth/token", token)
    app.router.add_post("/v1/custom-model", create)
    app.router.add_get("/v1/custom-model", list_models)
    app.router.add_get("/v1/custom-model/{id}", get_model)
    app.router.add_delete("/v1/custom-model/{id}", delete_model)
    app.router.add_get("/v1/custom-model/{id}/phrases", list_phrases)
    app.router.add_post("/v1/custom-model/{id}/phrases", add_phrases)
    app.router.add_post("/v1/custom-model/{id}/phrases/delete", delete_phrases)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    try:
        yield f"http://127.0.0.1:{port}", rec, models
    finally:
        await runner.cleanup()
