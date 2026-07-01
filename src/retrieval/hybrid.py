from rank_bm25 import BM25Okapi
from src.retrieval.vector_store import VectorStore
from src.core.config import settings


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.bm25_index = None
        self.bm25_docs = []

    def build_bm25_index(self, chunks: list[dict]):
        self.bm25_docs = [c["text"] for c in chunks]
        tokenized = [d.split() for d in self.bm25_docs]
        self.bm25_index = BM25Okapi(tokenized)

    def search(self, query: str, k: int = settings.top_k) -> list[dict]:
        dense_results = self.vector_store.similarity_search(query, k=k)
        if self.bm25_index and self.bm25_docs:
            tokenized_query = query.split()
            bm25_scores = self.bm25_index.get_scores(tokenized_query)
            sparse_results = []
            for i, score in enumerate(bm25_scores):
                if score > 0:
                    sparse_results.append({
                        "text": self.bm25_docs[i],
                        "score": score,
                    })
            seen_texts = {r["text"] for r in dense_results}
            for r in sparse_results:
                if r["text"] not in seen_texts:
                    dense_results.append({
                        "text": r["text"],
                        "metadata": {},
                        "score": float(r["score"]) * 0.3,
                    })
        return dense_results[:k]
