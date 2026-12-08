"""Team-scoped search, section lookup, and source listing."""

from pathlib import Path

import chromadb
from chromadb.errors import InvalidCollectionException, NotFoundError

from config import CHROMA_DIR, COLLECTION_NAME, DEFAULT_K, RETRIEVE_K
from models import embed_query, reranker


class EmptyIndex(RuntimeError):
    """The vector collection is missing or has no chunks."""


def team_filter(team: str) -> dict:
    """Documents tagged for everyone, plus documents tagged for this team."""
    return {"team": {"$in": ["all", team]}}


def chroma_client(path: Path) -> chromadb.PersistentClient:
    """Open a persistent Chroma client with product telemetry off."""
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path),
        settings=chromadb.Settings(
            anonymized_telemetry=False,
            chroma_product_telemetry_impl="no_telemetry.NoTelemetry",
        ),
    )


def get_collection(chroma_path: Path | None = None):
    """Open the knowledge collection. Missing or empty is a hard error, not zero hits."""
    path = chroma_path or CHROMA_DIR
    client = chroma_client(path)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except (InvalidCollectionException, NotFoundError) as exc:
        raise EmptyIndex("Vector index is empty") from exc
    if collection.count() == 0:
        raise EmptyIndex("Vector index is empty")
    return collection


def ensure_index(chroma_path: Path | None = None) -> None:
    """Fail before any embedding or model call when the index has not been built."""
    get_collection(chroma_path)


def _row(document: str, metadata: dict, score: float | None = None) -> dict:
    row = {
        "doc_id": metadata["doc_id"],
        "title": metadata["title"],
        "chapter": metadata["chapter"],
        "subsection": metadata["subsection"],
        "team": metadata["team"],
        "date": metadata["date"],
        "version": metadata["version"],
        "text": document,
    }
    if score is not None:
        row["score"] = score
    return row


def _passage(metadata: dict, document: str) -> str:
    title = metadata.get("title", "")
    chapter = metadata.get("chapter", "")
    subsection = metadata.get("subsection", "")
    return f"{title} > {chapter} > {subsection}\n{document}"


def search(query: str, team: str, k: int = DEFAULT_K, chroma_path: Path | None = None) -> list[dict]:
    """Retrieve 20 team-visible chunks, rerank, and return the top k with scores."""
    collection = get_collection(chroma_path)
    where = team_filter(team)
    allowed = collection.get(where=where, include=["metadatas"])
    allowed_ids = allowed.get("ids") or []
    if not allowed_ids:
        return []

    found = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=min(RETRIEVE_K, len(allowed_ids)),
        where=where,
        include=["documents", "metadatas"],
    )
    documents = (found.get("documents") or [[]])[0]
    metadatas = (found.get("metadatas") or [[]])[0]
    if not documents:
        return []

    pairs = [(query, _passage(meta, doc)) for doc, meta in zip(documents, metadatas)]
    scores = reranker().predict(pairs, show_progress_bar=False)
    ranked = sorted(
        (
            _row(doc, meta, float(score))
            for doc, meta, score in zip(documents, metadatas, scores)
        ),
        key=lambda row: row["score"],
        reverse=True,
    )
    return ranked[:k]


def get_section(doc_id: str, section: str, team: str, chroma_path: Path | None = None) -> dict | None:
    """Return one visible section. A hidden or missing section is indistinguishable."""
    collection = get_collection(chroma_path)
    found = collection.get(
        where={"$and": [{"doc_id": doc_id}, team_filter(team)]},
        include=["documents", "metadatas"],
    )
    documents = found.get("documents") or []
    metadatas = found.get("metadatas") or []
    if not documents:
        return None

    paired = sorted(zip(documents, metadatas), key=lambda item: int(item[1].get("ordinal", 0)))
    needle = section.strip().casefold()
    subsection_hits = [item for item in paired if str(item[1].get("subsection", "")).casefold() == needle]
    if subsection_hits:
        matches = subsection_hits
    else:
        matches = [item for item in paired if str(item[1].get("chapter", "")).casefold() == needle]
    if not matches:
        return None

    if len(matches) == 1:
        return _row(matches[0][0], matches[0][1])

    parts = []
    for document, metadata in matches:
        heading = metadata.get("subsection") or metadata.get("chapter") or ""
        parts.append(f"{heading}\n{document}".strip())
    first = matches[0][1]
    combined = _row("\n\n".join(parts), first)
    combined["subsection"] = ""
    return combined


def list_sources(team: str, chroma_path: Path | None = None) -> list[dict]:
    """Unique documents whose team tag is 'all' or this team."""
    collection = get_collection(chroma_path)
    found = collection.get(where=team_filter(team), include=["metadatas"])
    sources: dict[str, dict] = {}
    for metadata in found.get("metadatas") or []:
        doc_id = metadata["doc_id"]
        if doc_id in sources:
            continue
        sources[doc_id] = {
            "doc_id": doc_id,
            "title": metadata["title"],
            "team": metadata["team"],
            "date": metadata["date"],
            "version": metadata["version"],
        }
    return sorted(sources.values(), key=lambda source: source["title"].casefold())
