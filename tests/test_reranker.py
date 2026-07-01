from src.retrieval.reranker import Reranker


def test_reranker():
    reranker = Reranker()
    docs = [
        {"text": "Python is a programming language", "score": 0.0},
        {"text": "Java is also a language", "score": 0.0},
        {"text": "The sky is blue", "score": 0.0},
    ]
    results = reranker.rerank("Tell me about Python", docs, top_k=2)
    assert len(results) == 2
    assert results[0]["score"] >= results[1]["score"]
