from src.ingestion.chunker import chunk_documents


def test_chunk_documents():
    docs = [{"text": "A. " * 1000, "metadata": {"source": "test"}}]
    chunks = chunk_documents(docs)
    assert len(chunks) > 1
    assert all("text" in c for c in chunks)


def test_chunk_empty():
    assert chunk_documents([]) == []
