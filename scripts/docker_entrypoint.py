"""Start the API or the MCP server inside the image.

Indexing runs only when the shared vector DB has no chunks. A lock on that
volume keeps the two services from indexing at the same time.
"""

import fcntl
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

API_PORT = 8000
MCP_PORT = 8001


class _Health:
    """GET /health answers before auth, so probes are not audit-log entries."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("method") == "GET" and scope.get("path") == "/health":
            body = b'{"status":"ok"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def require_runtime_env() -> None:
    """GOOGLE_API_KEY and GEMINI_MODEL must already be in the environment."""
    from config import load_env

    load_env()
    missing = [name for name in ("GOOGLE_API_KEY", "GEMINI_MODEL") if not os.environ.get(name, "").strip()]
    if missing:
        names = " and ".join(missing)
        raise SystemExit(
            f"Set {names} in the project .env file. "
            "Compose injects that file; the image does not contain it."
        )


def index_if_empty(chroma_path: Path | None = None) -> bool:
    """Index documents when the collection is missing or empty. Return True if this process indexed."""
    from config import CHROMA_DIR
    from retrieve import EmptyIndex, get_collection

    path = Path(chroma_path) if chroma_path is not None else CHROMA_DIR
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    lock_path = path / ".ingest.lock"
    with lock_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            try:
                get_collection(path)
            except EmptyIndex:
                from ingest import ingest

                print("Vector index is empty; indexing documents.", flush=True)
                count = ingest(chroma_path=path)
                print(f"Indexed {count} chunks.", flush=True)
                return True
            print("Vector index already present.", flush=True)
            return False
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def application(role: str):
    """ASGI app and port for api or mcp."""
    if role == "api":
        from api import app as asgi

        return _Health(asgi), API_PORT
    if role == "mcp":
        from mcp_server import app as asgi

        return _Health(asgi), MCP_PORT
    raise SystemExit(f"Unknown service {role!r}. Use api or mcp.")


def main() -> None:
    role = sys.argv[1] if len(sys.argv) > 1 else ""
    require_runtime_env()
    index_if_empty()
    app, port = application(role)
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
