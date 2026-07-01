from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.core.models import QueryRequest, QueryResponse, IngestRequest, IngestResponse
from src.core.config import settings
from src.retrieval.vector_store import VectorStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import Reranker
from src.generation.chain import GenerationChain
from src.ingestion.loader import load_pdf, load_text, load_url
from src.ingestion.chunker import chunk_documents

router = APIRouter()
vector_store = VectorStore()
hybrid_retriever = HybridRetriever(vector_store)
reranker = Reranker()
generation = GenerationChain()


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    documents = hybrid_retriever.search(request.question, k=request.top_k)
    if not documents:
        raise HTTPException(status_code=404, detail="No relevant documents found")

    reranked = reranker.rerank(request.question, documents)

    if request.stream:
        return StreamingResponse(
            generation.generate_stream(request.question, reranked),
            media_type="text/event-stream",
        )

    answer = generation.generate(request.question, reranked)
    return QueryResponse(
        answer=answer,
        sources=[{"text": d["text"][:200], "score": d.get("score", 0)} for d in reranked],
        confidence=reranked[0].get("score", 0) if reranked else 0,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest):
    docs = []
    if request.file_path:
        if request.file_path.endswith(".pdf"):
            docs = load_pdf(request.file_path)
        else:
            docs = load_text(request.file_path)
    elif request.url:
        docs = load_url(request.url)
    elif request.text:
        docs = [{"text": request.text, "metadata": {"source": "direct_input"}}]
    else:
        raise HTTPException(status_code=400, detail="Provide file_path, url, or text")

    chunks = chunk_documents(docs)
    vector_store.add_documents(chunks)
    hybrid_retriever.build_bm25_index(chunks)

    return IngestResponse(chunks=len(chunks), collection=settings.collection_name)


@router.get("/stats")
async def stats():
    return {"total_chunks": vector_store.count(), "collection": settings.collection_name}
