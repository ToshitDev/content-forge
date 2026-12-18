"""Shared plumbing for the RAG layer: the persistent vector store.

Embedding is left to ChromaDB. A collection created without an
embedding_function uses Chroma's default, all-MiniLM-L6-v2 run through
onnxruntime on CPU: no API key, and no PyTorch. The first embedding
downloads the ~80MB model once. Because every collection is created and
opened here without overriding it, ingest and retrieve always embed with
the same model.
"""

from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

# Where ChromaDB persists collections. A module constant (read at call
# time, not import time) so tests can point it at a temp directory.
RAG_STORE_DIR = Path(__file__).resolve().parent.parent.parent / "rag_store"


def get_client() -> ClientAPI:
    """Open (creating if needed) the persistent ChromaDB store."""
    return chromadb.PersistentClient(path=str(RAG_STORE_DIR))


def get_or_create_collection(name: str) -> Collection:
    """Return the named collection, creating it on first use.

    Cosine distance is what MiniLM's vectors are meant for.
    """
    return get_client().get_or_create_collection(
        name, configuration={"hnsw": {"space": "cosine"}}
    )
