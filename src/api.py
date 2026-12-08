"""POST /ask. The team comes from the API key, and every call is logged."""

import os
import re

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from agent import REFUSAL, run_agent
from audit import log_call
from auth import DENIED, Principal, authenticate
from config import DOCS_DIR, ROOT, load_env

_MESSAGE_LIMIT = 300
_CONTEXT_BLOCK = re.compile(r"<context>.*?</context>", re.DOTALL)
_document_lines: list[str] | None = None

load_env()

app = FastAPI()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    question: str


class Citation(BaseModel):
    doc: str
    section: str
    version: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


def _unauthorized() -> JSONResponse:
    return JSONResponse(status_code=DENIED.status_code, content={"detail": DENIED.detail})


def _failure(exc: Exception) -> tuple[int, str]:
    """Map known outages to a clear 503. Every other failure stays a generic 500."""
    from llm import LLMTimeout, LLMUnavailable
    from retrieve import EmptyIndex

    if isinstance(exc, EmptyIndex):
        return 503, "Vector index is empty"
    if isinstance(exc, LLMTimeout):
        return 503, "Unavailable"
    if isinstance(exc, LLMUnavailable):
        return 503, "Service temporarily unavailable"
    return 500, "Error"


def _graph_node(exc: BaseException) -> str:
    """Node stamped by the graph, or '-' when the failure happened before a node ran."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        node = getattr(current, "graph_node", "")
        if isinstance(node, str) and node:
            return node
        current = current.__cause__
    return "-"


def _secret_values(api_key: str | None) -> list[str]:
    """Values that must never appear in stdout: .env, the Gemini key, and this request's key."""
    found: list[str] = []
    from dotenv import dotenv_values

    for value in dotenv_values(ROOT / ".env").values():
        if isinstance(value, str) and len(value) >= 8:
            found.append(value)
    for name in ("GOOGLE_API_KEY", "GEMINI_MODEL"):
        value = os.environ.get(name, "")
        if len(value) >= 8:
            found.append(value)
    if api_key and len(api_key) >= 4:
        found.append(api_key)
    return sorted(set(found), key=len, reverse=True)


def _indexed_document_lines() -> list[str]:
    """Long lines from data/docs, used only to strip document text out of failure logs."""
    global _document_lines
    if _document_lines is not None:
        return _document_lines
    lines: list[str] = []
    if DOCS_DIR.is_dir():
        for path in sorted(DOCS_DIR.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            for raw in text.splitlines():
                line = " ".join(raw.split())
                if len(line) >= 24:
                    lines.append(line)
    _document_lines = lines
    return lines


def _redact_document_text(message: str) -> str:
    message = _CONTEXT_BLOCK.sub("[redacted]", message)
    if len(message) < 24:
        return message
    for line in _indexed_document_lines():
        if line in message:
            message = message.replace(line, "[redacted]")
        if len(line) < 48 or len(message) < 48:
            continue
        start = 0
        while start + 48 <= len(line):
            fragment = line[start : start + 48]
            if fragment in message:
                left = start
                right = start + 48
                while left > 0 and line[left - 1 : right] in message:
                    left -= 1
                while right < len(line) and line[left : right + 1] in message:
                    right += 1
                message = message.replace(line[left:right], "[redacted]")
            start += 24
    return message


def _safe_failure_message(exc: Exception, api_key: str | None) -> str:
    message = " ".join(str(exc).split())
    for secret in _secret_values(api_key):
        message = message.replace(secret, "[redacted]")
    message = _redact_document_text(message)
    if len(message) > _MESSAGE_LIMIT:
        message = message[:_MESSAGE_LIMIT]
    return message


def _log_ask_failure(exc: Exception, api_key: str | None) -> None:
    """Stdout line for docker compose logs. The HTTP body stays the generic detail."""
    message = _safe_failure_message(exc, api_key)
    print(
        f"ask failure node={_graph_node(exc)} exception={type(exc).__name__} message={message}",
        flush=True,
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    principal = authenticate(x_api_key)
    if not isinstance(principal, Principal):
        log_call(
            team="",
            tool="ask",
            query=body.question,
            outcome="error",
            cited_doc_ids=[],
            key_id="",
        )
        return _unauthorized()

    try:
        result = run_agent(body.question, principal.team)
    except Exception as exc:
        from llm import LLMUnavailable

        _log_ask_failure(exc, x_api_key)
        status_code, detail = _failure(exc)
        log_call(
            team=principal.team,
            tool="ask",
            query=body.question,
            outcome="error",
            cited_doc_ids=[],
            key_id=principal.key_id,
            error=str(exc) if isinstance(exc, LLMUnavailable) else "",
        )
        return JSONResponse(status_code=status_code, content={"detail": detail})

    refused = result["answer"].strip() == REFUSAL
    citations = [] if refused else result["citations"]
    log_call(
        team=principal.team,
        tool="ask",
        query=body.question,
        outcome="not_found" if refused else "answered",
        cited_doc_ids=[] if refused else [item["doc_id"] for item in citations if item.get("doc_id")],
        key_id=principal.key_id,
    )
    return {
        "answer": REFUSAL if refused else result["answer"],
        "citations": [
            {"doc": item["doc"], "section": item["section"], "version": item["version"]}
            for item in citations
        ],
    }
