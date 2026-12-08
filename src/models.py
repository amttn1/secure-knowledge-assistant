"""Lazy loaders for the bi-encoder and cross-encoder."""

from functools import lru_cache

from sentence_transformers import CrossEncoder, SentenceTransformer

from config import EMBED_MODEL, QUERY_PREFIX, RERANK_MODEL


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> list[list[float]]:
    vectors = embedder().encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    vector = embedder().encode(
        QUERY_PREFIX + query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()
