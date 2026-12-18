"""Tests for src/rag/: chunking, ingest + retrieve, empty stores, PDFs.

ChromaDB embeds the text itself, using its default model (MiniLM via
onnxruntime). Most tests swap that for a tiny deterministic bag-of-words
embedder, so they're fast and need no ~80MB model download. One test at
the bottom uses the real model to check retrieval by meaning. Every test
gets its own throwaway ChromaDB directory, never the real rag_store/.
"""

import zlib
from itertools import pairwise

import numpy as np
import pymupdf
import pytest
from chromadb.api.types import DefaultEmbeddingFunction

from src.rag import ingest, ingest_file, ingest_text, retrieve, store


def fake_embed(self, input):
    """Hash each word into one of 64 buckets: texts sharing words are close."""
    vectors = np.zeros((len(input), 64), dtype=np.float32)
    for row, text in enumerate(input):
        for word in text.lower().split():
            vectors[row, zlib.crc32(word.encode()) % 64] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return list(vectors / np.where(norms == 0, 1, norms))


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch, tmp_path):
    """Point ChromaDB at a temp dir, so the real rag_store/ is never touched."""
    monkeypatch.setattr(store, "RAG_STORE_DIR", tmp_path / "rag_store")


@pytest.fixture(autouse=True)
def fake_embeddings(request, monkeypatch):
    """Use the fake embedder, unless the test asks for the real model."""
    if "real_model" not in request.fixturenames:
        monkeypatch.setattr(DefaultEmbeddingFunction, "__call__", fake_embed)


@pytest.fixture
def real_model():
    """Download (first time only) and warm up Chroma's real default model."""
    try:
        DefaultEmbeddingFunction()(["warm up"])
    except OSError as error:  # offline, or the model host is down
        pytest.skip(f"embedding model unavailable: {error}")


# --- chunking -------------------------------------------------------------


def test_chunking_splits_long_text_with_overlap():
    words = [f"w{i:03d}" for i in range(600)]  # 600 words, 2999 characters
    chunks = ingest.chunk_text(" ".join(words))

    assert len(chunks) == 4
    assert all(len(chunk) <= 1000 for chunk in chunks)
    # Nothing is lost: every word lands in at least one chunk.
    assert set(" ".join(chunks).split()) == set(words)
    for before, after in pairwise(chunks):
        shared = [word for word in after.split() if word in before.split()]
        assert shared, "neighbouring chunks should overlap"
        assert len(" ".join(shared)) <= 200


def test_chunking_short_and_empty_text():
    assert ingest.chunk_text("just one short sentence") == ["just one short sentence"]
    assert ingest.chunk_text("") == []
    assert ingest.chunk_text("  \n\n  ") == []


# --- ingest + retrieve ----------------------------------------------------


def test_ingest_then_retrieve_returns_the_relevant_chunk_with_its_source():
    text = (
        "Sourdough starters need feeding flour and water every day.\n\n"
        + "Filler about taxes and invoices. " * 40
        + "\n\nMarathon training plans build weekly mileage slowly."
    )

    stored = ingest_text(text, "notes.txt", "docs")
    results = retrieve("how often to feed a sourdough starter", "docs", n_results=1)

    assert stored >= 2
    assert len(results) == 1
    assert results[0]["source"] == "notes.txt"
    assert results[0]["chunk_index"] == 0
    assert "Sourdough starters" in results[0]["text"]


def test_results_say_which_file_each_chunk_came_from():
    ingest_text("brand voice is warm and direct", "brand_guide.pdf", "docs")
    ingest_text("competitors post daily reels", "competitor_analysis.md", "docs")

    results = retrieve("competitors reels", "docs", n_results=2)

    assert [r["source"] for r in results] == ["competitor_analysis.md", "brand_guide.pdf"]


def test_retrieve_returns_at_most_the_number_of_stored_chunks():
    ingest_text("one short note", "a.txt", "docs")

    results = retrieve("note", "docs", n_results=5)

    assert [r["text"] for r in results] == ["one short note"]


def test_reingesting_a_source_replaces_its_chunks():
    ingest_text("old text about apples", "a.txt", "docs")
    ingest_text("new text about oranges", "a.txt", "docs")

    results = retrieve("apples oranges", "docs")

    assert [r["text"] for r in results] == ["new text about oranges"]


def test_ingest_file_reads_txt_and_md(tmp_path):
    (tmp_path / "a.txt").write_text("plain text about gardening")
    (tmp_path / "b.md").write_text("# Heading\n\nmarkdown about astronomy")

    assert ingest_file(str(tmp_path / "a.txt"), "docs") == 1
    assert ingest_file(str(tmp_path / "b.md"), "docs") == 1
    top = retrieve("astronomy", "docs", n_results=1)[0]
    assert top["source"] == "b.md"
    assert "astronomy" in top["text"]


def test_ingest_file_rejects_unsupported_types(tmp_path):
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"x")

    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest_file(str(path), "docs")


# --- empty / missing collections --------------------------------------------


def test_retrieve_from_missing_collection_returns_empty_list():
    assert retrieve("anything", "never-created") == []


def test_retrieve_from_empty_collection_returns_empty_list():
    ingest_text("   ", "blank.txt", "docs")  # nothing to store, so nothing is created
    store.get_or_create_collection("empty-one")

    assert retrieve("anything", "empty-one") == []
    assert retrieve("anything", "docs") == []


def test_retrieve_with_invalid_collection_name_returns_empty_list():
    assert retrieve("anything", "x") == []


# --- PDF ----------------------------------------------------------------


def test_ingest_pdf(tmp_path):
    path = tmp_path / "guide.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Cold plunges improve alertness in the morning.")
    pdf.save(path)
    pdf.close()

    stored = ingest_file(str(path), "docs")
    results = retrieve("cold plunges alertness", "docs")

    assert stored == 1
    assert results[0]["source"] == "guide.pdf"
    assert "Cold plunges improve alertness" in results[0]["text"]


def test_ingest_pdf_without_text_stores_nothing(tmp_path):
    path = tmp_path / "scan.pdf"
    pdf = pymupdf.open()
    pdf.new_page()  # a blank page, like a scan with no text layer
    pdf.save(path)
    pdf.close()

    assert ingest_file(str(path), "docs") == 0


# --- real model ---------------------------------------------------------


def test_real_model_retrieves_by_meaning(real_model):
    """No words are shared between query and answer, so only real embeddings can match."""
    ingest_text("Puppies must be taught to walk calmly on a leash.", "dogs.txt", "meaning")
    ingest_text("Quarterly revenue grew because of subscription renewals.", "biz.txt", "meaning")

    results = retrieve("training a young dog to stroll politely", "meaning", n_results=1)

    assert results[0]["source"] == "dogs.txt"
