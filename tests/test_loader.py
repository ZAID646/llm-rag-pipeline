from src.ingestion.loader import load_text


def test_load_text(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("Hello world")
    docs = load_text(str(f))
    assert len(docs) == 1
    assert "Hello" in docs[0]["text"]
