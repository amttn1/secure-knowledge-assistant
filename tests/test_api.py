"""POST /ask authentication, team source, and call log."""

import subprocess
import time

from fastapi.testclient import TestClient

import audit
import llm as llm_mod
from api import app

client = TestClient(app)
RAW_KEYS = ("hr_key", "finance_key", "general_key", "revoked_key")
RESTRICTED = "Salary bands are strictly confidential and must not be shared outside the HR team."
QUESTION = "How many days of annual leave do employees receive?"


def test_missing_invalid_and_revoked_keys_return_the_same_401(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    missing = client.post("/ask", json={"question": QUESTION})
    invalid = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "not-a-real-key"})
    revoked = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "revoked_key"})
    assert missing.status_code == invalid.status_code == revoked.status_code == 401
    assert missing.json() == invalid.json() == revoked.json() == {"detail": "Unauthorized"}
    for raw_key in RAW_KEYS:
        found = subprocess.run(
            ["grep", "-F", "-e", raw_key, str(tmp_path / "calls.jsonl")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert found.returncode == 1
        assert found.stdout == ""


def test_ask_uses_team_from_the_key_and_logs_without_secrets(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    seen = {}

    def fake_run(question, team):
        seen["question"] = question
        seen["team"] = team
        return {
            "answer": RESTRICTED,
            "citations": [
                {
                    "doc": "Salary Bands and Compensation",
                    "section": "Band Structure",
                    "version": "3.1",
                    "doc_id": "hr-salary-bands",
                }
            ],
            "team": team,
            "rewrite_count": 0,
        }

    monkeypatch.setattr("api.run_agent", fake_run)
    response = client.post(
        "/ask",
        json={"question": QUESTION, "team": "finance"},
        headers={"X-API-Key": "hr_key"},
    )
    assert response.status_code == 200
    body = response.json()
    assert seen == {"question": QUESTION, "team": "hr"}
    assert body["answer"] == RESTRICTED
    assert body["citations"] == [
        {"doc": "Salary Bands and Compensation", "section": "Band Structure", "version": "3.1"}
    ]
    assert "doc_id" not in response.text

    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"team": "hr"' in log_text
    assert '"outcome": "answered"' in log_text
    assert "hr-salary-bands" in log_text
    for needle in (*RAW_KEYS, RESTRICTED):
        found = subprocess.run(
            ["grep", "-F", "-e", needle, str(tmp_path / "calls.jsonl")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert found.returncode == 1
        assert found.stdout == ""


def test_gemini_timeout_returns_503_without_hanging(monkeypatch, tmp_path, capsys):
    assert llm_mod.LLM_TIMEOUT_SECONDS == 30
    monkeypatch.setattr(llm_mod, "LLM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr("retrieve.ensure_index", lambda chroma_path=None: None)

    class Slow:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            time.sleep(2)
            return "ON_TOPIC"

    model = Slow()
    monkeypatch.setattr("agent._llm", lambda llm=None: model)
    started = time.perf_counter()
    response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "hr_key"})
    elapsed = time.perf_counter() - started
    assert elapsed < 1
    assert model.calls == 1
    assert response.status_code == 503
    assert response.json() == {"detail": "Unavailable"}
    failure = capsys.readouterr().out
    assert "ask failure node=route exception=LLMTimeout message=" in failure
    assert "hr_key" not in failure
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    assert "hr_key" not in log_text


def test_empty_vector_index_returns_a_clear_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr("retrieve.CHROMA_DIR", tmp_path / "chroma")

    def forbid_llm(llm=None):
        raise AssertionError("model should not be called")

    def forbid_embed(query):
        raise AssertionError("embedder should not run")

    monkeypatch.setattr("agent._llm", forbid_llm)
    monkeypatch.setattr("retrieve.embed_query", forbid_embed)
    started = time.perf_counter()
    response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "general_key"})
    elapsed = time.perf_counter() - started
    assert elapsed < 5
    assert response.status_code == 503
    assert response.json() == {"detail": "Vector index is empty"}
    failure = capsys.readouterr().out
    assert "ask failure node=- exception=EmptyIndex message=Vector index is empty" in failure
    assert "general_key" not in failure
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    assert "general_key" not in log_text


def test_gemini_failure_after_retries_returns_503(monkeypatch, tmp_path, caplog, capsys):
    import logging

    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr("retrieve.ensure_index", lambda chroma_path=None: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-key")

    class AlwaysLimited:
        def invoke(self, messages):
            raise RuntimeError("429 too many requests for key super-secret-key")

    monkeypatch.setattr("agent._llm", lambda llm=None: AlwaysLimited())
    with caplog.at_level(logging.ERROR, logger="llm"):
        response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "hr_key"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Service temporarily unavailable"}
    assert "super-secret-key" not in response.text
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    assert "Gemini failed after 3 attempts" in log_text
    assert "429 too many requests" in log_text
    assert "[redacted]" in log_text
    assert "super-secret-key" not in log_text
    assert "hr_key" not in log_text
    assert "super-secret-key" not in caplog.text
    assert "Gemini failed after 3 attempts" in caplog.text
    failure = capsys.readouterr().out
    assert "ask failure node=route exception=LLMUnavailable message=" in failure
    assert "super-secret-key" not in failure
    assert "hr_key" not in failure


def test_generic_llm_exception_returns_503(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr("retrieve.ensure_index", lambda chroma_path=None: None)

    class Broken:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            raise RuntimeError("connection reset by peer")

    model = Broken()
    monkeypatch.setattr("agent._llm", lambda llm=None: model)
    response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "hr_key"})
    assert model.calls == 3
    assert response.status_code == 503
    assert response.json() == {"detail": "Service temporarily unavailable"}
    assert "connection reset by peer" not in response.text
    failure = capsys.readouterr().out
    assert "ask failure node=route exception=LLMUnavailable message=" in failure
    assert "hr_key" not in failure
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    assert "hr_key" not in log_text


def test_agent_errors_are_logged_without_returning_chunk_text(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")

    def explode(question, team):
        raise RuntimeError(RESTRICTED)

    monkeypatch.setattr("api.run_agent", explode)
    response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "finance_key"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Error"}
    assert RESTRICTED not in response.text
    log_text = (tmp_path / "calls.jsonl").read_text(encoding="utf-8")
    assert '"outcome": "error"' in log_text
    assert '"team": "finance"' in log_text
    assert RESTRICTED not in log_text
    assert "finance_key" not in log_text
    failure = capsys.readouterr().out
    assert "ask failure node=- exception=RuntimeError message=" in failure
    assert RESTRICTED not in failure
    assert "finance_key" not in failure
    assert "[redacted]" in failure


def test_retrieve_failure_logs_the_node_and_truncates_the_message(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr("retrieve.ensure_index", lambda chroma_path=None: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-key")

    class OnTopic:
        def invoke(self, messages):
            return "ON_TOPIC"

    def boom(query, team, k=5):
        raise RuntimeError("super-secret-key " + ("Z" * 400))

    monkeypatch.setattr("agent._llm", lambda llm=None: OnTopic())
    monkeypatch.setattr("agent._search", lambda: boom)
    response = client.post("/ask", json={"question": QUESTION}, headers={"X-API-Key": "hr_key"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Error"}
    assert "super-secret-key" not in response.text
    failure = capsys.readouterr().out
    assert "ask failure node=retrieve exception=RuntimeError message=" in failure
    message = failure.split("message=", 1)[1].strip()
    assert message.startswith("[redacted]")
    assert len(message) == 300
    assert "super-secret-key" not in failure
    assert "hr_key" not in failure
    assert "Z" * 400 not in failure
