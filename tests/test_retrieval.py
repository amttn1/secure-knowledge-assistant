"""Access control, source listing, and leave-policy version checks."""

from pathlib import Path

import pytest

from ingest import ingest
from retrieve import EmptyIndex, get_collection, get_section, list_sources, search

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"

ALL_DOC_IDS = {
    "all-code-of-conduct",
    "all-employee-handbook",
    "all-incident-runbook",
    "all-it-security-handbook",
    "all-office-holiday-list",
}

HR_QUERIES = [
    "How many days of paid annual leave do full-time employees receive?",
    "What is the Band C annual base salary range?",
    "What are the stages of the disciplinary process and how do appeals work?",
]


@pytest.fixture(scope="session")
def chroma_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("chroma")
    ingest(DOCS, path)
    return path


def test_chroma_client_disables_telemetry(tmp_path, capsys):
    from retrieve import chroma_client

    client = chroma_client(tmp_path / "telemetry")
    client.create_collection("knowledge")
    assert client.get_settings().anonymized_telemetry is False
    captured = capsys.readouterr()
    assert "Failed to send telemetry" not in captured.err
    assert "Failed to send telemetry" not in captured.out
    assert "Anonymized telemetry enabled" not in captured.err


def test_empty_vector_index_fails_before_embedding(monkeypatch, tmp_path):
    def forbid_embed(query):
        raise AssertionError("embedder should not run")

    monkeypatch.setattr("retrieve.embed_query", forbid_embed)
    with pytest.raises(EmptyIndex, match="Vector index is empty"):
        search("annual leave", "hr", chroma_path=tmp_path)


def test_finance_never_gets_hr_chunks(chroma_path):
    for query in HR_QUERIES:
        hits = search(query, "finance", 5, chroma_path=chroma_path)
        assert hits, query
        assert all(hit["team"] in {"all", "finance"} for hit in hits)
        assert all(not hit["doc_id"].startswith("hr-") for hit in hits)

    assert get_section("hr-leave-policy", "Annual Leave", "finance", chroma_path=chroma_path) is None
    assert get_section("hr-salary-bands", "Band Structure", "finance", chroma_path=chroma_path) is None
    assert get_section("hr-disciplinary-process", "Hearings", "finance", chroma_path=chroma_path) is None


def test_general_gets_only_all_docs(chroma_path):
    queries = HR_QUERIES + [
        "meal allowance and receipt rules for travel expenses",
        "quarterly internal audit sample size",
    ]
    for query in queries:
        hits = search(query, "general", 5, chroma_path=chroma_path)
        assert hits, query
        assert {hit["team"] for hit in hits} == {"all"}
        assert all(hit["doc_id"] in ALL_DOC_IDS for hit in hits)


def test_list_sources_general_returns_five_docs(chroma_path):
    sources = list_sources("general", chroma_path=chroma_path)
    assert len(sources) == 5
    assert {source["doc_id"] for source in sources} == ALL_DOC_IDS
    assert {source["team"] for source in sources} == {"all"}


def test_leave_policy_returns_24_days(chroma_path):
    hits = search(
        "How many days of paid annual leave do full-time employees receive?",
        "hr",
        5,
        chroma_path=chroma_path,
    )
    assert hits
    assert hits[0]["doc_id"] == "hr-leave-policy"
    assert hits[0]["version"] == "2.0"
    assert "24 days" in hits[0]["text"]
    assert all("20 days" not in hit["text"] for hit in hits)

    section = get_section("hr-leave-policy", "Annual Leave", "hr", chroma_path=chroma_path)
    assert section is not None
    assert section["version"] == "2.0"
    assert "24 days" in section["text"]
    assert "20 days" not in section["text"]


def test_v1_is_never_indexed(chroma_path):
    collection = get_collection(chroma_path)
    stored = collection.get(include=["documents", "metadatas"])
    leave_versions = set()
    for document, metadata in zip(stored["documents"], stored["metadatas"]):
        assert "20 days of paid annual leave" not in document
        if metadata["doc_id"] == "hr-leave-policy":
            leave_versions.add(metadata["version"])
    assert leave_versions == {"2.0"}

    leave = [source for source in list_sources("hr", chroma_path=chroma_path) if source["doc_id"] == "hr-leave-policy"]
    assert len(leave) == 1
    assert leave[0]["version"] == "2.0"
