"""test_api.py - the web API: /api/health, /api/samples, /api/run (with FastAPI's test client, no server needed)."""
from fastapi.testclient import TestClient

from api.index import app

client = TestClient(app)


def test_health():
    j = client.get("/api/health").json()
    assert j["status"] == "ok" and j["read_only"] is True and j["tasks"] == ["claim", "track", "stock", "scheme"]
    assert j["ok"] is True and isinstance(j["model_key_set"], bool)       # the two fields the deploy guide checks


def test_samples_come_from_the_check_set():
    j = client.get("/api/samples").json()["samples"]
    assert len(j) >= 30 and {"id", "task", "input", "expected"} <= set(j[0])


def test_run_a_claim():
    j = client.post("/api/run", json={"task": "claim", "input": "CLM-2607-02627"}).json()
    assert j["headline"] == "approve" and j["results"][0]["evidence"]


def test_unknown_task_is_a_400_with_a_plain_message():
    r = client.post("/api/run", json={"task": "bogus", "input": "x"})
    assert r.status_code == 400 and "Unknown task" in r.json()["error"]


def test_home_page_is_served_locally():
    assert client.get("/").status_code == 200
