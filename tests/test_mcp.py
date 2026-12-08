"""Bearer auth and team-scoped MCP tools over streamable HTTP."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import audit
from ingest import ingest
from mcp_server import HOST, MCP_PATH, NOT_FOUND, PORT, create_app

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
BASE_URL = f"http://{HOST}:{PORT}"
MCP_URL = f"{BASE_URL}{MCP_PATH}"
RAW_KEYS = ("hr_key", "finance_key", "general_key", "revoked_key")
RESTRICTED = "Salary bands are strictly confidential and must not be shared outside the HR team."


@pytest.fixture(scope="session")
def chroma_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma-mcp")
    ingest(DOCS, path)
    return path


def _text(result) -> str:
    assert result.isError is False
    return result.content[0].text


@asynccontextmanager
async def _running(app):
    """Drive the ASGI lifespan so the streamable HTTP session manager is running."""
    started = anyio.Event()
    stop = anyio.Event()
    failed: list[str] = []

    async def receive():
        if not started.is_set():
            return {"type": "lifespan.startup"}
        await stop.wait()
        return {"type": "lifespan.shutdown"}

    async def send(message):
        if message["type"] == "lifespan.startup.complete":
            started.set()
        elif message["type"] == "lifespan.startup.failed":
            failed.append(str(message.get("message", "lifespan failed")))
            started.set()

    async with anyio.create_task_group() as tasks:
        tasks.start_soon(app, {"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)
        await started.wait()
        if failed:
            raise RuntimeError(failed[0])
        try:
            yield
        finally:
            stop.set()
            tasks.cancel_scope.cancel()


async def _call(app, api_key: str, name: str, arguments: dict | None = None):
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {api_key}"}
    async with _running(app):
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http:
            async with streamable_http_client(MCP_URL, http_client=http, terminate_on_close=False) as (
                read,
                write,
                _,
            ):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await session.call_tool(name, arguments or {})


def test_missing_key_returns_401(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")

    async def _request():
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
            return await client.post(
                MCP_PATH,
                headers={"content-type": "application/json"},
                content=b"{}",
            )

    response = asyncio.run(_request())
    assert response.status_code == 401
    assert response.json() == {"detail": "Unauthorized"}
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    for raw_key in RAW_KEYS:
        assert raw_key not in log_text
        assert raw_key not in response.text


def test_list_sources_counts_by_team(chroma_path, monkeypatch, tmp_path):
    monkeypatch.setattr("retrieve.CHROMA_DIR", chroma_path)
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")

    async def _counts():
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": "Bearer general_key"}
        async with _running(app):
            async with httpx.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http:
                async with streamable_http_client(MCP_URL, http_client=http, terminate_on_close=False) as (
                    read,
                    write,
                    _,
                ):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        general = await session.call_tool("list_sources", {})
        finance = await _call(create_app(), "finance_key", "list_sources")
        hr = await _call(create_app(), "hr_key", "list_sources")
        return listed, general, finance, hr

    listed, general, finance, hr = asyncio.run(_counts())
    schemas = {tool.name: tool.inputSchema for tool in listed.tools}
    assert set(schemas) == {"search_knowledge", "get_document_section", "list_sources"}
    for schema in schemas.values():
        assert "team" not in schema.get("properties", {})
    assert set(schemas["search_knowledge"]["properties"]) == {"query"}
    assert set(schemas["get_document_section"]["properties"]) == {"doc_id", "section"}
    assert schemas["list_sources"].get("properties", {}) == {}

    assert len(json.loads(_text(general))) == 5
    assert len(json.loads(_text(finance))) == 8
    assert len(json.loads(_text(hr))) == 8
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    for raw_key in RAW_KEYS:
        assert raw_key not in log_text


def test_restricted_and_missing_sections_are_identical(chroma_path, monkeypatch, tmp_path):
    monkeypatch.setattr("retrieve.CHROMA_DIR", chroma_path)
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")

    async def _sections():
        visible = await _call(
            create_app(),
            "hr_key",
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section": "Band Structure"},
        )
        restricted = await _call(
            create_app(),
            "finance_key",
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section": "Band Structure"},
        )
        missing = await _call(
            create_app(),
            "finance_key",
            "get_document_section",
            {"doc_id": "no-such-document", "section": "No Such Section"},
        )
        return visible, restricted, missing

    visible, restricted, missing = asyncio.run(_sections())
    visible_text = _text(visible)
    restricted_text = _text(restricted)
    missing_text = _text(missing)
    assert "Band Structure" in visible_text
    assert restricted_text == missing_text == NOT_FOUND
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert RESTRICTED not in log_text
    assert "90,000 to 130,000" not in log_text
    for raw_key in ("hr_key", "finance_key"):
        assert raw_key not in log_text
