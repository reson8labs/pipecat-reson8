"""Exercise the local token example through FastAPI without contacting Reson8."""

import runpy
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from pipecat_reson8 import Reson8AccessToken, Reson8Client

EXAMPLE = Path(__file__).parents[1] / "examples" / "06_browser_token_server.py"


def test_token_server_authenticates_limits_and_disables_caching(monkeypatch):
    monkeypatch.setenv("RESON8_API_KEY", "local-test-key")
    monkeypatch.setenv("RESON8_DEMO_TOKEN", "")
    issue = AsyncMock(return_value=Reson8AccessToken("short-lived", "Bearer", 600))
    monkeypatch.setattr(Reson8Client, "create_access_token", issue)
    headers = {"Authorization": "Bearer demo-client"}
    with TestClient(runpy.run_path(str(EXAMPLE))["app"]) as client:
        assert client.get("/reson8-token").status_code == 405
        assert client.post("/reson8-token", headers=headers).status_code == 503
        monkeypatch.setenv("RESON8_DEMO_TOKEN", "local-test-key")
        assert client.post("/reson8-token", headers=headers).status_code == 503
        monkeypatch.setenv("RESON8_DEMO_TOKEN", "demo-client")
        assert client.post("/reson8-token").status_code == 401
        wrong = {"Authorization": "Bearer other-client"}
        assert client.post("/reson8-token", headers=wrong).status_code == 401
        issue.assert_not_awaited()

        response = client.post("/reson8-token", headers=headers)
        assert response.status_code == 200
        assert response.json() == {"access_token": "short-lived", "expires_in": 600}
        assert response.headers["Cache-Control"] == "no-store"
        assert client.post("/reson8-token", headers=headers).status_code == 429
        issue.assert_awaited_once()
