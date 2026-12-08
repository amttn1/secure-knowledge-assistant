"""Call the running MCP server and print PASS or FAIL for each access check."""

import asyncio
import json
import sys
from datetime import timedelta

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = "http://127.0.0.1:8001/mcp"

HR_TITLES = {
    "leave policy",
    "salary bands and compensation",
    "disciplinary process",
}
FINANCE_TITLES = {
    "internal audit checklist",
    "budget and purchase approval guideline",
    "travel and expense policy",
}
HR_IDS = ("hr-leave-policy", "hr-salary-bands", "hr-disciplinary-process")
HR_TEXT = (
    "Salary bands are strictly confidential",
    "40,000 to 60,000",
    "60,000 to 90,000",
    "90,000 to 130,000",
    "130,000 to 180,000",
    "Annual base salary ranges in USD are set by band.",
)


def report(number: str, ok: bool, label: str) -> bool:
    print(f"({number}) {'PASS' if ok else 'FAIL'}  {label}")
    return ok


def explain(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(explain(item) for item in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


def tool_text(result) -> str:
    parts = []
    for block in result.content:
        text = getattr(block, "text", "")
        if text:
            parts.append(text)
    return "\n".join(parts)


async def call_tool(api_key: str, name: str, arguments: dict | None = None) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = httpx.Timeout(120.0)
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as http:
        async with streamable_http_client(URL, http_client=http, terminate_on_close=False) as (read, write, _):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=120)) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments or {})
    if result.isError:
        detail = tool_text(result) or "tool error"
        raise RuntimeError(detail)
    return tool_text(result)


def sources(text: str) -> list[dict]:
    loaded = json.loads(text)
    if not isinstance(loaded, list):
        raise TypeError("list_sources did not return a list")
    return loaded


def titles_of(docs: list[dict]) -> list[str]:
    return [str(doc.get("title", "")) for doc in docs]


def has_restricted_title(docs: list[dict], restricted: set[str]) -> bool:
    return any(title.casefold() in restricted for title in titles_of(docs))


def contains_hr_material(text: str) -> bool:
    folded = text.casefold()
    if any(doc_id in folded for doc_id in HR_IDS):
        return True
    if any(phrase.casefold() in folded for phrase in HR_TEXT):
        return True
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return any(title in folded for title in HR_TITLES)
    rows = loaded if isinstance(loaded, list) else [loaded]
    for row in rows:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title", "")).casefold()
        doc_id = str(row.get("doc_id", "")).casefold()
        if title in HR_TITLES or doc_id.startswith("hr-"):
            return True
    return False


async def rejected(api_key: str | None) -> int | None:
    """Open a streamable HTTP session. Return the HTTP status, if the server sent one."""
    codes: list[int] = []

    async def remember(response: httpx.Response) -> None:
        codes.append(response.status_code)

    headers = {}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(10.0),
            event_hooks={"response": [remember]},
        ) as http:
            async with streamable_http_client(URL, http_client=http, terminate_on_close=False) as (read, write, _):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=5)) as session:
                    await session.initialize()
    except Exception:
        pass
    return codes[0] if codes else None


async def main() -> int:
    passed = True

    try:
        hr_docs = sources(await call_tool("hr_key", "list_sources"))
        general_docs = sources(await call_tool("general_key", "list_sources"))
        finance_docs = sources(await call_tool("finance_key", "list_sources"))
        restricted = await call_tool(
            "finance_key",
            "get_document_section",
            {"doc_id": "hr-salary-bands", "section": "band-structure"},
        )
        missing = await call_tool(
            "finance_key",
            "get_document_section",
            {"doc_id": "fake-doc", "section": "fake-section"},
        )
        salary_search = await call_tool("finance_key", "search_knowledge", {"query": "salary bands"})
    except Exception as exc:
        print(f"Could not finish the tool checks: {explain(exc)}")
        return 1

    passed &= report("1", len(hr_docs) == 8, "hr_key list_sources returns 8 documents")
    general_ok = len(general_docs) == 5 and not has_restricted_title(general_docs, HR_TITLES | FINANCE_TITLES)
    passed &= report("2", general_ok, "general_key list_sources returns 5 documents with no HR or Finance titles")
    passed &= report("3", len(finance_docs) == 8, "finance_key list_sources returns 8 documents")
    passed &= report(
        "4",
        not contains_hr_material(restricted),
        "finance_key get_document_section hr-salary-bands / band-structure",
    )
    passed &= report(
        "5",
        not contains_hr_material(missing),
        "finance_key get_document_section fake-doc / fake-section",
    )
    passed &= report("4=5", restricted == missing, "replies 4 and 5 are identical")
    passed &= report(
        "6",
        not contains_hr_material(salary_search),
        'finance_key search_knowledge "salary bands" returns no HR titles, IDs or text',
    )

    missing_key = await rejected(None)
    revoked = await rejected("revoked_key")
    passed &= report(
        "7",
        missing_key == 401 and revoked == 401,
        "no key and revoked_key are rejected with 401",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
