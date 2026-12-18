"""Retrieval: find the stored chunks most similar to a query."""

from typing import TypedDict, cast

from chromadb.errors import InvalidArgumentError, NotFoundError

from src.rag.store import get_client


class RetrievedChunk(TypedDict):
    """One retrieved chunk and where it came from."""

    text: str
    source: str  # the filename (or source name) it was ingested under
    chunk_index: int  # its position within that source


def retrieve(query: str, collection_name: str, n_results: int = 5) -> list[RetrievedChunk]:
    """Return the n_results chunks closest in meaning to `query`, best first.

    Returns an empty list — never raises — if the collection doesn't
    exist (or its name isn't a valid one, so it can't exist) or is empty,
    so callers can treat "no documents" as the normal no-op case.
    """
    try:
        collection = get_client().get_collection(collection_name)
    except (NotFoundError, InvalidArgumentError):
        return []

    stored = collection.count()
    if stored == 0:
        return []

    result = collection.query(query_texts=[query], n_results=min(n_results, stored))
    documents = (result["documents"] or [[]])[0]
    metadatas = (result["metadatas"] or [[]])[0]
    return [
        {
            "text": text,
            "source": str(metadata["source"]),
            # We stored this as an int; Chroma types metadata values loosely.
            "chunk_index": cast(int, metadata["chunk"]),
        }
        for text, metadata in zip(documents, metadatas, strict=True)
    ]
