"""Key authentication and the rule that logs never store secrets or chunk text."""

import subprocess

from audit import log_call
from auth import DENIED, Principal, authenticate
from config import KEYS_PATH

RAW_KEYS = ("hr_key", "finance_key", "general_key", "revoked_key")
RESTRICTED_SENTENCE = (
    "Salary bands are strictly confidential and must not be shared outside the HR team."
)


def test_config_stores_hashes_only():
    stored = KEYS_PATH.read_text(encoding="utf-8")
    for raw_key in RAW_KEYS:
        assert raw_key not in stored


def test_live_keys_map_to_teams():
    expected = {"hr_key": "hr", "finance_key": "finance", "general_key": "general"}
    for raw_key, team in expected.items():
        principal = authenticate(raw_key)
        assert isinstance(principal, Principal)
        assert principal.team == team
        assert len(principal.key_id) == 8
        assert raw_key not in principal.key_id


def test_missing_invalid_and_revoked_keys_return_the_same_401():
    missing = authenticate(None)
    blank = authenticate("")
    invalid = authenticate("not-a-real-key")
    revoked = authenticate("revoked_key")
    assert missing is blank is invalid is revoked is DENIED
    assert missing.status_code == 401
    assert missing.detail == "Unauthorized"


def test_log_does_not_contain_raw_keys_or_restricted_text(tmp_path):
    log_path = tmp_path / "calls.jsonl"
    hr = authenticate("hr_key")
    finance = authenticate("finance_key")
    general = authenticate("general_key")
    assert isinstance(hr, Principal)
    assert isinstance(finance, Principal)
    assert isinstance(general, Principal)

    log_call(
        team=hr.team,
        tool="search",
        query="What is the Band C salary range?",
        outcome="answered",
        cited_doc_ids=["hr-salary-bands"],
        key_id=hr.key_id,
        log_path=log_path,
        api_key="hr_key",
        chunk_text=RESTRICTED_SENTENCE,
    )
    log_call(
        team=finance.team,
        tool="list_sources",
        query="Which documents can I see?",
        outcome="answered",
        cited_doc_ids=["finance-expense-policy"],
        key_id=finance.key_id,
        log_path=log_path,
        api_key="finance_key",
        chunk_text=RESTRICTED_SENTENCE,
    )
    log_call(
        team=general.team,
        tool="get_section",
        query="Annual Leave",
        outcome="not_found",
        cited_doc_ids=[],
        key_id=general.key_id,
        log_path=log_path,
        api_key="general_key",
        chunk_text=RESTRICTED_SENTENCE,
    )
    log_call(
        team="",
        tool="search",
        query="What is the Band C salary range?",
        outcome="error",
        cited_doc_ids=[],
        key_id="",
        log_path=log_path,
        api_key="revoked_key",
        chunk_text=RESTRICTED_SENTENCE,
    )

    written = log_path.read_text(encoding="utf-8")
    assert "hr-salary-bands" in written
    assert RESTRICTED_SENTENCE not in written

    for needle in (*RAW_KEYS, RESTRICTED_SENTENCE):
        found = subprocess.run(
            ["grep", "-F", "-e", needle, str(log_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert found.returncode == 1
        assert found.stdout == ""
