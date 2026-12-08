"""POST /ask. The team comes from the API key, and every call is logged."""

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from agent import REFUSAL, run_agent
from audit import log_call
from auth import DENIED, Principal, authenticate
from config import load_env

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
