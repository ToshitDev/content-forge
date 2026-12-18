"""Retrieval-augmented generation: ground the Research agent in uploaded documents."""

from src.rag.ingest import ingest_file, ingest_text
from src.rag.retrieve import RetrievedChunk, retrieve

__all__ = ["RetrievedChunk", "ingest_file", "ingest_text", "retrieve"]
