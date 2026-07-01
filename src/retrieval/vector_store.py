import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from src.core.config import settings


class VectorStore:
    def __init__(self):
        self.client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=ChromaSettings(allow_reset=True),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.encoder = SentenceTransformer(settings.embedding_model)

    def add_documents(self, chunks: list[dict]):
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [c["metadata"] for c in chunks]
        embeddings = self.encoder.encode(texts).tolist()
        self.collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    def similarity_search(self, query: str, k: int = settings.top_k) -> list[dict]:
        query_emb = self.encoder.encode([query]).tolist()[0]
        results = self.collection.query(query_embeddings=[query_emb], n_results=k)
        docs = []
        for i in range(len(results["documents"][0])):
            docs.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": results["distances"][0][i],
            })
        return docs

    def count(self) -> int:
        return self.collection.count()
