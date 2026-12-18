"""Document ingestion: read a file, chunk it, and store the chunks."""

from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.store import get_or_create_collection

CHUNK_SIZE = 1000  # characters; 500 cut too many sentences in half
CHUNK_OVERLAP = 200  # characters shared between neighbouring chunks

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def chunk_text(text: str) -> list[str]:
    """Split text into ~1000-character chunks that overlap by up to 200.

    The splitter tries paragraph breaks first, then lines, then words, so
    chunks end at natural boundaries where it can. The overlap keeps a
    sentence that straddles a boundary retrievable from either side.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(text)


def read_file(path: Path) -> str:
    """Return the plain text of a .txt, .md or .pdf file.

    Raises:
        ValueError: If the file type isn't supported.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{suffix}' ({path.name}). "
            f"Use one of: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    if suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            return "\n".join(page.get_text() for page in pdf)
    return path.read_text(encoding="utf-8")


def ingest_text(text: str, source_name: str, collection_name: str) -> int:
    """Chunk and store raw text; return how many chunks were stored.

    ChromaDB embeds the chunks itself as they're added.

    Re-ingesting the same source_name replaces its earlier chunks rather
    than duplicating them, so re-uploading an edited file is safe.
    """
    chunks = chunk_text(text)
    if not chunks:
        return 0

    collection = get_or_create_collection(collection_name)
    collection.delete(where={"source": source_name})
    collection.add(
        ids=[f"{source_name}::{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": source_name, "chunk": i} for i in range(len(chunks))],
    )
    return len(chunks)


def ingest_file(file_path: str, collection_name: str) -> int:
    """Read a .txt/.md/.pdf file and store its chunks; return the chunk count."""
    path = Path(file_path)
    return ingest_text(read_file(path), path.name, collection_name)
