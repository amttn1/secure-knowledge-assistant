"""MCP server. The team comes from the bearer token, never from a tool argument."""

import json

from mcp.server.fastmcp import FastMCP
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from audit import log_call
from auth import DENIED, Principal, authenticate
from config import load_env

load_env()

HOST = "127.0.0.1"
PORT = 8001
MCP_PATH = "/mcp"
NOT_FOUND = "Not found"


def token_from_header(header: str | None) -> str | None:
    """Return the bearer token, or None when the header is missing or not a bearer token."""
    if header is None:
        return None
    scheme, _, rest = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = rest.strip()
    return token or None


class ApiKeyMiddleware:
    """Reject a missing, invalid, or revoked key with the same 401 as the API."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        header = Headers(scope=scope).get("authorization")
        principal = authenticate(token_from_header(header))
        if not isinstance(principal, Principal):
            log_call(
                team="",
                tool="mcp",
                query="",
                outcome="error",
                cited_doc_ids=[],
                key_id="",
            )
            response = JSONResponse(status_code=DENIED.status_code, content={"detail": DENIED.detail})
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _section(row: dict) -> str:
    subsection = str(row.get("subsection") or "").strip()
    if subsection:
        return subsection
    return str(row.get("chapter") or "").strip()


def _principal(server: FastMCP) -> Principal:
    request = server.get_context().request_context.request
    header = request.headers.get("authorization") if request is not None else None
    principal = authenticate(token_from_header(header))
    if not isinstance(principal, Principal):
        raise PermissionError(DENIED.detail)
    return principal


def _log(principal: Principal, tool: str, query: str, outcome: str, cited_doc_ids: list[str]) -> None:
    log_call(
        team=principal.team,
        tool=tool,
        query=query,
        outcome=outcome,
        cited_doc_ids=cited_doc_ids,
        key_id=principal.key_id,
    )


def _retrieval():
    from retrieve import EmptyIndex
    from retrieve import get_section as read_section
    from retrieve import list_sources as visible_sources
    from retrieve import search as search_chunks

    return EmptyIndex, search_chunks, read_section, visible_sources


def build_server() -> FastMCP:
    """FastMCP app. Tools do not accept a team argument."""
    server = FastMCP(
        "Secure Knowledge",
        host=HOST,
        port=PORT,
        streamable_http_path=MCP_PATH,
        log_level="ERROR",
    )

    @server.tool(structured_output=False)
    def search_knowledge(query: str) -> str:
        """Search the documents this caller's API key is allowed to read."""
        empty_index, search_chunks, _read_section, _visible_sources = _retrieval()
        principal = _principal(server)
        try:
            hits = search_chunks(query, principal.team)
        except empty_index:
            _log(principal, "search_knowledge", query, "error", [])
            raise
        if not hits:
            _log(principal, "search_knowledge", query, "not_found", [])
            return "[]"
        cited: list[str] = []
        payload = []
        for hit in hits:
            doc_id = str(hit["doc_id"])
            if doc_id not in cited:
                cited.append(doc_id)
            payload.append(
                {
                    "doc_id": doc_id,
                    "title": hit["title"],
                    "section": _section(hit),
                    "version": hit["version"],
                    "score": hit.get("score"),
                    "text": hit["text"],
                }
            )
        _log(principal, "search_knowledge", query, "answered", cited)
        return json.dumps(payload, ensure_ascii=False)

    @server.tool(structured_output=False)
    def get_document_section(doc_id: str, section: str) -> str:
        """Return one visible section. A hidden section and a missing one both say Not found."""
        empty_index, _search_chunks, read_section, _visible_sources = _retrieval()
        principal = _principal(server)
        query = f"{doc_id} {section}"
        try:
            found = read_section(doc_id, section, principal.team)
        except empty_index:
            _log(principal, "get_document_section", query, "error", [])
            raise
        if found is None:
            _log(principal, "get_document_section", query, "not_found", [])
            return NOT_FOUND
        _log(principal, "get_document_section", query, "answered", [str(found["doc_id"])])
        return json.dumps(
            {
                "doc_id": found["doc_id"],
                "title": found["title"],
                "section": _section(found),
                "version": found["version"],
                "text": found["text"],
            },
            ensure_ascii=False,
        )

    @server.tool(structured_output=False)
    def list_sources() -> str:
        """List the documents this caller's API key is allowed to read."""
        empty_index, _search_chunks, _read_section, visible_sources = _retrieval()
        principal = _principal(server)
        try:
            sources = visible_sources(principal.team)
        except empty_index:
            _log(principal, "list_sources", "", "error", [])
            raise
        _log(principal, "list_sources", "", "answered", [source["doc_id"] for source in sources])
        return json.dumps(sources, ensure_ascii=False)

    return server


def create_app():
    """Streamable HTTP app. Callers must send Authorization: Bearer <api key>."""
    server = build_server()
    return ApiKeyMiddleware(server.streamable_http_app())


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
