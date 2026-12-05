import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from kineedge import app as appmod
from kineedge.vlm import VLMWorker


class NoPerson:
    def infer(self, frame, t):
        return None

    def close(self):
        pass


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "backend_factory", NoPerson)
    monkeypatch.setattr(appmod, "vlm", VLMWorker(enabled=False))
    appmod.sessions.clear()
    return TestClient(appmod.app)


JPG = cv2.imencode(".jpg", np.full((64, 64, 3), 100, np.uint8))[1].tobytes()


def test_session_flow_and_guards(client):
    assert client.post("/api/session", json={"mode": "teach", "side": "left"}).status_code == 400
    assert client.post("/api/session", json={"mode": "practice", "side": "left", "consent": True}).status_code == 400
    assert client.post("/api/session", json={"mode": "practice", "side": "left", "consent": True,
                                             "reference_id": "ref_000000000000"}).status_code == 404
    sid = client.post("/api/session", json={"mode": "teach", "side": "left", "consent": True}).json()["session_id"]
    r = client.post(f"/api/session/{sid}/frame?t_ms=10", content=JPG).json()
    assert r["tracking"] == "unassessable" and r["vlm"]["status"] == "disabled"
    assert client.post(f"/api/session/{sid}/frame?t_ms=10", content=JPG).status_code == 409
    assert client.post(f"/api/session/{sid}/frame?t_ms=20", content=b"x").status_code == 400
    assert client.post(f"/api/session/{sid}/frame?t_ms=30", content=b"0" * 1_000_001).status_code == 413
    done = client.post(f"/api/session/{sid}/finish").json()
    assert done["saved"] is False and done["reason"]
    assert client.post(f"/api/session/{sid}/stop").status_code == 404


def test_origin_and_delete_guard(client):
    assert client.post("/api/session", json={}, headers={"origin": "https://evil.example"}).status_code == 403
    assert client.delete("/api/references/notanid").status_code == 400
    assert client.get("/api/results").status_code == 200
