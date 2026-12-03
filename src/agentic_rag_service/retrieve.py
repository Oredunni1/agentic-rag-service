"""Retrieves chunks from the persistent ChromaDB collection.

1. Three chunks of ~1,000 characters equal roughly 3,000 characters (~450–600 words, or ~600–800 tokens). 
That stays compact enough to avoid context bloat, latency spikes, and "lost in the middle" noise when passed to an LLM, 
while still capturing cross-paragraph details or an adjacent chunk across a 150-character overlap 
if a single chunk only partially answers the question.

2. In ChromaDB with hnsw:space="cosine", smaller distances mean higher similarity (0.0 is identical; higher values mean weaker semantic match). 
Filtering out chunks where score > distance_threshold (e.g., 0.75, tuned empirically on your corpus) 
prevents off-topic chunks from being returned as false matches—allowing /search to return an empty list [] or 
trigger a "not found in documents" fallback rather than hallucinating from unrelated text.

3. get_retriever() takes zero arguments and is decorated with @lru_cache(maxsize=1), 
storing the initialized SentenceTransformer and ChromaDB collection in process memory on first call. 
Calling get_retriever() inside FastAPI's startup hook (warm_retriever_cache()) pre-loads the model when uvicorn starts, 
and every subsequent /search request reuses the cached instance instead of reloading weights from disk.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHROMA_DB = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "enterprise_docs"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class RetrieverResources:
    embed_model: SentenceTransformer
    collection: Collection


@lru_cache(maxsize=1)
def get_retriever() -> RetrieverResources:
    """Initialize and cache the local embedding model and ChromaDB collection once."""
    client = chromadb.PersistentClient(path=str(CHROMA_DB))
    collection = client.get_collection(name=COLLECTION_NAME)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return RetrieverResources(embed_model=embed_model, collection=collection)


def retrieve_context(
    query: str,
    top_k: int = 3,
    distance_threshold: float | None = 0.75,
) -> list[dict[str, Any]]:
    """Query ChromaDB for a single query string and return matched items."""
    resources = get_retriever()
    query_embedding = resources.embed_model.encode(
        query, normalize_embeddings=True
    ).tolist()

    result = resources.collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]

    matches: list[dict[str, Any]] = []
    for doc, metadata, score in zip(docs, metas, dists):
        if distance_threshold is not None and score > distance_threshold:
            continue
        meta = metadata or {}
        matches.append({
            "text": doc or "",
            "source": str(meta.get("source", "unknown")),
            "page": int(meta.get("page", 0)),
            "distance": float(score),
        })

    return matches

if __name__ == "__main__":
    sample_results = retrieve_context("How does Apple Business keep my business information?")
    for item in sample_results:
        print(
            f"Distance: {item['distance']:.4f} | "
            f"Source: {item['source']} (p. {item['page']}) | "
            f"Text: {item['text']}"
        )

