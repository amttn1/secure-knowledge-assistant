"""Append one JSON line per tool call. Raw keys and chunk text are not fields."""

import json
from datetime import datetime, timezone
from pathlib import Path

from config import LOG_PATH

OUTCOMES = ("answered", "not_found", "error")


def log_call(
    *,
    team: str,
    tool: str,
    query: str,
    outcome: str,
    cited_doc_ids: list[str],
    key_id: str,
    log_path: Path | None = None,
    error: str = "",
    **_ignored: object,
) -> None:
    """Write timestamp, team, tool, query, outcome, cited doc_ids, and a short key id."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
    if any(not isinstance(doc_id, str) for doc_id in cited_doc_ids):
        raise TypeError("cited_doc_ids must be a list of strings")
    record = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "team": team,
        "tool": tool,
        "query": query,
        "outcome": outcome,
        "cited_doc_ids": list(cited_doc_ids),
        "key_id": key_id,
    }
    if error:
        record["error"] = error
    path = log_path or LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
