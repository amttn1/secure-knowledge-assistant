"""Partial eval runs replace only the requested ids in results.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_eval


def test_question_ids_accept_q_prefix_and_blank_means_all():
    assert run_eval.question_ids("") is None
    assert run_eval.question_ids("  ") is None
    assert run_eval.question_ids("Q2,Q5") == [2, 5]
    assert run_eval.question_ids("q2, 5") == [2, 5]


def test_merge_replaces_same_id_and_keeps_the_rest():
    existing = [{"id": 1, "answer": "old"}, {"id": 2, "answer": "old"}, {"id": 3, "answer": "old"}]
    fresh = [{"id": 2, "answer": "new"}]
    assert run_eval.merge_results(existing, fresh) == [
        {"id": 1, "answer": "old"},
        {"id": 2, "answer": "new"},
        {"id": 3, "answer": "old"},
    ]


def test_only_runs_those_questions_and_summarizes_the_merged_file(monkeypatch, tmp_path, capsys):
    questions = [
        {
            "id": qid,
            "key": "hr_key",
            "question": f"q{qid}",
            "expected_fact": "fact",
            "acceptable_citations": [],
        }
        for qid in range(1, 36)
    ]
    golden = tmp_path / "golden.json"
    results = tmp_path / "results.json"
    golden.write_text(json.dumps(questions), encoding="utf-8")
    saved = []
    for qid in range(1, 36):
        saved.append(
            {
                "id": qid,
                "hit5": True,
                "answer_correct": qid != 1,
                "error": None,
                "facts_ok": True,
                "citation_ok": True,
            }
        )
    results.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(run_eval, "GOLDEN_PATH", golden)
    monkeypatch.setattr(run_eval, "RESULTS_PATH", results)
    monkeypatch.setattr(run_eval.time, "sleep", lambda _seconds: None)
    seen = []

    def fake_evaluate(item, pause):
        seen.append((item["id"], pause))
        return {
            "id": item["id"],
            "hit5": False,
            "answer_correct": False,
            "error": None,
            "facts_ok": False,
            "citation_ok": False,
        }

    monkeypatch.setattr(run_eval, "evaluate", fake_evaluate)
    assert run_eval.main(["--only", "Q5,Q2", "--pause", "1"]) == 0
    assert seen == [(5, 1.0), (2, 1.0)]
    merged = json.loads(results.read_text(encoding="utf-8"))
    assert len(merged) == 35
    assert merged[0]["hit5"] is True
    assert merged[1]["hit5"] is False
    assert merged[4]["hit5"] is False
    output = capsys.readouterr().out
    assert "Running Q5, Q2" in output
    assert "Hit@5: 33/35" in output
    assert "Q1:" in output
    assert "Q2:" in output
    assert "Q5:" in output
