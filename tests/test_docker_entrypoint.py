"""Startup indexing runs once, and /health does not enter the app."""

import asyncio
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from docker_entrypoint import _Health, application, index_if_empty
from retrieve import EmptyIndex


class _Inner:
    def __init__(self):
        self.calls = 0

    async def __call__(self, scope, receive, send):
        self.calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})


def test_compose_disables_chroma_telemetry():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'ANONYMIZED_TELEMETRY: "False"' in text


def test_health_does_not_reach_the_app():
    inner = _Inner()
    app = _Health(inner)

    async def _get(path):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    health = asyncio.run(_get("/health"))
    other = asyncio.run(_get("/ask"))
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert other.status_code == 204
    assert inner.calls == 1


def test_unknown_service_is_rejected():
    try:
        application("worker")
    except SystemExit as exc:
        assert "api or mcp" in str(exc)
    else:
        raise AssertionError("expected SystemExit")


def test_empty_index_is_built_and_a_ready_index_is_left_alone(tmp_path, monkeypatch):
    built = {"count": 0}

    def fake_get(path=None):
        if built["count"] == 0:
            raise EmptyIndex("empty")

    def fake_ingest(docs_dir=None, chroma_path=None):
        built["count"] += 1
        return 11

    monkeypatch.setattr("retrieve.get_collection", fake_get)
    monkeypatch.setattr("ingest.ingest", fake_ingest)

    assert index_if_empty(tmp_path) is True
    assert index_if_empty(tmp_path) is False
    assert built["count"] == 1


def test_two_processes_do_not_index_together(tmp_path):
    ctx = get_context("fork")
    indexed = ctx.Value("i", 0)
    in_flight = ctx.Value("i", 0)
    overlapped = ctx.Value("i", 0)

    def fake_get(path=None):
        if indexed.value == 0:
            raise EmptyIndex("empty")

    def fake_ingest(docs_dir=None, chroma_path=None):
        with in_flight.get_lock():
            in_flight.value += 1
            if in_flight.value > 1:
                overlapped.value += 1
        time.sleep(0.4)
        with in_flight.get_lock():
            in_flight.value -= 1
        with indexed.get_lock():
            indexed.value += 1
        return 4

    import ingest
    import retrieve

    original_get = retrieve.get_collection
    original_ingest = ingest.ingest
    retrieve.get_collection = fake_get
    ingest.ingest = fake_ingest

    def run():
        index_if_empty(tmp_path)

    try:
        procs = [ctx.Process(target=run) for _ in range(2)]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(10)
            assert proc.exitcode == 0
        assert indexed.value == 1
        assert overlapped.value == 0
    finally:
        retrieve.get_collection = original_get
        ingest.ingest = original_ingest
