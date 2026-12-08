"""Paths and model settings for ingestion and retrieval."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"
CHROMA_DIR = ROOT / "chroma_db"
KEYS_PATH = ROOT / "config" / "keys.yaml"
LOG_PATH = ROOT / "logs" / "calls.jsonl"
COLLECTION_NAME = "knowledge"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Official bge-small-en-v1.5 query instruction. Passages are not prefixed with it.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVE_K = 20
DEFAULT_K = 5
# Cross-encoder relevance logit. Grade keeps a chunk only when its score is at least this value.
RERANK_SCORE_THRESHOLD = 0.0
