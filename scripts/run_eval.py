"""Score the 35 answerable questions in eval/golden.json.

Hit@5 calls search() directly. Answer accuracy calls POST /ask.
An HTTP or network error after one 503 retry is a failed call, not a refusal.

    .venv/bin/python scripts/run_eval.py
"""

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import section_of
from retrieve import search

GOLDEN_PATH = ROOT / "eval" / "golden.json"
RESULTS_PATH = ROOT / "eval" / "results.json"
ASK_URL = "http://127.0.0.1:8000/ask"
PAUSE_SECONDS = 8
TEAMS = {"hr_key": "hr", "finance_key": "finance", "general_key": "general"}


def folded(value: object) -> str:
    return " ".join(str(value or "").split()).casefold()


def section_matches(actual: str, wanted: str) -> bool:
    """Equal headings match. A numbered prefix matches the full subsection heading."""
    left = folded(actual)
    right = folded(wanted)
    if left == right:
        return True
    if left.startswith(right) and (len(left) == len(right) or left[len(right)] in " .:"):
        return True
    if right.startswith(left) and (len(right) == len(left) or right[len(left)] in " .:"):
        return True
    return False


def citation_acceptable(doc: str, section: str, acceptable: list[dict]) -> bool:
    for item in acceptable:
        same_doc = folded(doc) == folded(item["doc"])
        if same_doc and section_matches(section, item["section"]):
            return True
    return False


def facts_present(answer: str, expected) -> bool:
    text = folded(answer)
    required = expected if isinstance(expected, list) else [expected]
    return all(folded(item) in text for item in required)


def hit_at_5(question: str, team: str, acceptable: list[dict]) -> tuple[bool, list[dict]]:
    rows = search(question, team, k=5)
    retrieved = [{"doc": row["title"], "section": section_of(row)} for row in rows]
    hit = any(citation_acceptable(item["doc"], item["section"], acceptable) for item in retrieved)
    return hit, retrieved


def ask_once(question: str, key: str) -> dict:
    try:
        response = httpx.post(
            ASK_URL,
            json={"question": question},
            headers={"X-API-Key": key},
            timeout=120,
        )
    except httpx.HTTPError as exc:
        return {"status": 0, "error": f"{type(exc).__name__}: {exc}", "answer": "", "citations": []}
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code != 200:
        detail = body.get("detail") if isinstance(body, dict) else None
        return {
            "status": response.status_code,
            "error": str(detail or response.text[:200]),
            "answer": "",
            "citations": [],
        }
    return {
        "status": 200,
        "error": None,
        "answer": str(body.get("answer", "")),
        "citations": list(body.get("citations") or []),
    }


def ask(question: str, key: str) -> dict:
    """Call /ask. A 503 is retried once. Any error after that stays an error."""
    result = ask_once(question, key)
    result["attempts"] = 1
    if result["status"] != 503:
        return result
    time.sleep(PAUSE_SECONDS)
    result = ask_once(question, key)
    result["attempts"] = 2
    return result


def returned_citation_ok(citations: list[dict], acceptable: list[dict]) -> bool:
    for item in citations:
        if citation_acceptable(str(item.get("doc", "")), str(item.get("section", "")), acceptable):
            return True
    return False


def evaluate(item: dict) -> dict:
    team = TEAMS[item["key"]]
    hit, retrieved = hit_at_5(item["question"], team, item["acceptable_citations"])
    reply = ask(item["question"], item["key"])
    error = reply["error"]
    facts_ok = False
    citation_ok = False
    if error is None:
        facts_ok = facts_present(reply["answer"], item["expected_fact"])
        citation_ok = returned_citation_ok(reply["citations"], item["acceptable_citations"])
    return {
        "id": item["id"],
        "key": item["key"],
        "question": item["question"],
        "hit5": hit,
        "retrieved": retrieved,
        "status": reply["status"],
        "attempts": reply["attempts"],
        "error": error,
        "answer": reply["answer"],
        "citations": reply["citations"],
        "facts_ok": facts_ok,
        "citation_ok": citation_ok,
        "answer_correct": error is None and facts_ok and citation_ok,
    }


def failure_line(row: dict) -> str:
    reasons = []
    if row["error"]:
        reasons.append(f"failed call ({row['error']})")
    else:
        if not row["hit5"]:
            reasons.append("Hit@5 miss")
        if not row["facts_ok"]:
            reasons.append("expected fact missing")
        if not row["citation_ok"]:
            reasons.append("citation not acceptable")
    return f"Q{row['id']}: {'; '.join(reasons)}"


def main() -> int:
    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if len(questions) != 35:
        raise SystemExit(f"Expected 35 questions, found {len(questions)}")
    rows = []
    for index, item in enumerate(questions):
        print(f"Q{item['id']} {item['key']}", flush=True)
        rows.append(evaluate(item))
        if index != len(questions) - 1:
            time.sleep(PAUSE_SECONDS)

    hits = sum(1 for row in rows if row["hit5"])
    correct = sum(1 for row in rows if row["answer_correct"])
    failures = [row for row in rows if not row["hit5"] or not row["answer_correct"]]
    RESULTS_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total = len(rows)
    print(f"Hit@5: {hits}/{total} ({100 * hits / total:.1f}%)")
    print(f"Answer accuracy: {correct}/{total} ({100 * correct / total:.1f}%)")
    print("Failures:")
    if not failures:
        print("(none)")
    for row in failures:
        print(failure_line(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
