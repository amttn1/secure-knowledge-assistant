"""Score the 35 answerable questions in eval/golden.json.

Hit@5 calls search() directly. Answer accuracy calls POST /ask.
An HTTP or network error after one 503 retry is a failed call, not a refusal.

    .venv/bin/python scripts/run_eval.py
    .venv/bin/python scripts/run_eval.py --only Q2,Q5 --pause 1
"""

import argparse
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
DEFAULT_PAUSE_SECONDS = 8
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


def ask(question: str, key: str, pause: float) -> dict:
    """Call /ask. A 503 is retried once. Any error after that stays an error."""
    result = ask_once(question, key)
    result["attempts"] = 1
    if result["status"] != 503:
        return result
    time.sleep(pause)
    result = ask_once(question, key)
    result["attempts"] = 2
    return result


def returned_citation_ok(citations: list[dict], acceptable: list[dict]) -> bool:
    for item in citations:
        if citation_acceptable(str(item.get("doc", "")), str(item.get("section", "")), acceptable):
            return True
    return False


def evaluate(item: dict, pause: float) -> dict:
    team = TEAMS[item["key"]]
    hit, retrieved = hit_at_5(item["question"], team, item["acceptable_citations"])
    reply = ask(item["question"], item["key"], pause)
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


def question_ids(only: str) -> list[int] | None:
    """Parse 'Q2,Q5' into ids. An empty value means every question."""
    text = only.strip()
    if not text:
        return None
    ids: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        number = token[1:] if token[:1] in "Qq" else token
        if not token or not number.isdigit():
            raise SystemExit(f"Unknown question id: {token or part!r}")
        qid = int(number)
        if qid not in seen:
            seen.add(qid)
            ids.append(qid)
    return ids


def merge_results(existing: list[dict], fresh: list[dict]) -> list[dict]:
    """Replace rows with the same id. Keep every other saved row, in its original order."""
    fresh_by_id = {row["id"]: row for row in fresh}
    merged: list[dict] = []
    seen: set[int] = set()
    for row in existing:
        qid = row["id"]
        merged.append(fresh_by_id.get(qid, row))
        seen.add(qid)
    for row in fresh:
        if row["id"] not in seen:
            merged.append(row)
            seen.add(row["id"])
    return merged


def load_results() -> list[dict]:
    if not RESULTS_PATH.exists():
        return []
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("eval/results.json must be a list")
    return data


def summarize(rows: list[dict]) -> None:
    hits = sum(1 for row in rows if row["hit5"])
    correct = sum(1 for row in rows if row["answer_correct"])
    failures = [row for row in rows if not row["hit5"] or not row["answer_correct"]]
    total = len(rows)
    print(f"Hit@5: {hits}/{total} ({100 * hits / total:.1f}%)")
    print(f"Answer accuracy: {correct}/{total} ({100 * correct / total:.1f}%)")
    print("Failures:")
    if not failures:
        print("(none)")
    for row in failures:
        print(failure_line(row))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the 35 answerable questions in eval/golden.json.")
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated question IDs to run, such as Q2,Q5. Other saved results are kept.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=DEFAULT_PAUSE_SECONDS,
        help=f"Seconds between questions (default {DEFAULT_PAUSE_SECONDS}).",
    )
    return parser.parse_args(argv)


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if len(questions) != 35:
        raise SystemExit(f"Expected 35 questions, found {len(questions)}")
    chosen = question_ids(args.only)
    if chosen is not None:
        known = {item["id"] for item in questions}
        missing = [qid for qid in chosen if qid not in known]
        if missing:
            labels = ", ".join(f"Q{qid}" for qid in missing)
            raise SystemExit(f"Unknown question id: {labels}")
        by_id = {item["id"]: item for item in questions}
        questions = [by_id[qid] for qid in chosen]
        print("Running " + ", ".join(f"Q{item['id']}" for item in questions), flush=True)

    rows = []
    for index, item in enumerate(questions):
        print(f"Q{item['id']} {item['key']}", flush=True)
        rows.append(evaluate(item, args.pause))
        if index != len(questions) - 1:
            time.sleep(args.pause)

    if chosen is None:
        saved = rows
    else:
        saved = merge_results(load_results(), rows)
    RESULTS_PATH.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summarize(saved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
