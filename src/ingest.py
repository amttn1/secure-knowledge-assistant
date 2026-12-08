"""Index data/docs/*.md into ChromaDB, keeping the newest version of each document."""

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import chromadb
import yaml

from config import CHROMA_DIR, COLLECTION_NAME, DOCS_DIR, load_env
from models import embed_passages

_H1 = re.compile(r"^#(?!#)\s+(.+?)\s*$")
_H2 = re.compile(r"^##(?!#)\s+(.+?)\s*$")
_H3 = re.compile(r"^###(?!#)\s+(.+?)\s*$")


@dataclass
class Chunk:
    doc_id: str
    title: str
    chapter: str
    subsection: str
    team: str
    date: str
    version: str
    text: str

    def metadata(self, ordinal: int) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "chapter": self.chapter,
            "subsection": self.subsection,
            "team": self.team,
            "date": self.date,
            "version": self.version,
            "ordinal": ordinal,
        }

    def embed_text(self) -> str:
        return f"{self.title} > {self.chapter} > {self.subsection}\n{self.text}"


def version_key(value: str) -> tuple[int, ...]:
    parts = str(value).strip().split(".")
    return tuple(int(part) for part in parts)


def canonical_version(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"Unsupported version value: {value!r}")
    if isinstance(value, str):
        return value.strip()
    text = format(float(value), "f").rstrip("0").rstrip(".")
    if "." not in text:
        text = text + ".0"
    return text


def canonical_date(value: object) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value).strip()


def parse_markdown(path: Path) -> tuple[dict, str]:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path} is missing YAML front matter")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"{path} has unclosed YAML front matter")
    loaded = yaml.safe_load(parts[1])
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} front matter is not a mapping")
    missing = [key for key in ("title", "doc_id", "team", "date", "version") if key not in loaded]
    if missing:
        raise ValueError(f"{path} front matter missing {', '.join(missing)}")
    meta = {
        "title": str(loaded["title"]).strip(),
        "doc_id": str(loaded["doc_id"]).strip(),
        "team": str(loaded["team"]).strip(),
        "date": canonical_date(loaded["date"]),
        "version": canonical_version(loaded["version"]),
    }
    return meta, parts[2].lstrip("\n")


def select_latest(paths: list[Path]) -> list[tuple[dict, str]]:
    """Keep only the highest version of each doc_id."""
    chosen: dict[str, tuple[tuple[int, ...], dict, str]] = {}
    for path in paths:
        meta, body = parse_markdown(path)
        key = version_key(meta["version"])
        current = chosen.get(meta["doc_id"])
        if current is None or key > current[0]:
            chosen[meta["doc_id"]] = (key, meta, body)
    return [(meta, body) for _, meta, body in chosen.values()]


def chunk_document(meta: dict, body: str) -> list[Chunk]:
    """Split on ### when the document has any, otherwise on ##."""
    lines = body.splitlines()
    has_h3 = any(_H3.match(line) for line in lines)
    chapter = ""
    subsection = ""
    buffer: list[str] = []
    chunks: list[Chunk] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        buffer.clear()
        if not text:
            return
        chunks.append(
            Chunk(
                doc_id=meta["doc_id"],
                title=meta["title"],
                chapter=chapter,
                subsection=subsection,
                team=meta["team"],
                date=meta["date"],
                version=meta["version"],
                text=text,
            )
        )

    for line in lines:
        h3 = _H3.match(line)
        h2 = _H2.match(line)
        if has_h3 and h3:
            flush()
            subsection = h3.group(1).strip()
            continue
        if h2:
            flush()
            chapter = h2.group(1).strip()
            subsection = ""
            continue
        if _H1.match(line):
            continue
        buffer.append(line)
    flush()
    return chunks


def build_chunks(docs_dir: Path) -> list[Chunk]:
    paths = sorted(docs_dir.glob("*.md"))
    if not paths:
        raise ValueError(f"No markdown files in {docs_dir}")
    chunks: list[Chunk] = []
    for meta, body in select_latest(paths):
        chunks.extend(chunk_document(meta, body))
    return chunks


def open_client(chroma_path: Path) -> chromadb.PersistentClient:
    chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_path))


def ingest(docs_dir: Path | None = None, chroma_path: Path | None = None) -> int:
    """Replace the collection with chunks from docs_dir. Returns the chunk count."""
    docs_dir = docs_dir or DOCS_DIR
    chroma_path = chroma_path or CHROMA_DIR
    chunks = build_chunks(docs_dir)
    client = open_client(chroma_path)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if not chunks:
        return 0

    embeddings = embed_passages([chunk.embed_text() for chunk in chunks])
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[f"{chunk.doc_id}:{start + offset}" for offset, chunk in enumerate(batch)],
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk.metadata(start + offset) for offset, chunk in enumerate(batch)],
            embeddings=embeddings[start : start + batch_size],
        )
    return len(chunks)


def main() -> None:
    load_env()
    count = ingest()
    print(f"Indexed {count} chunks into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
