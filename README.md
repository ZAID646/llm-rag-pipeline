# LLM RAG Pipeline

End-to-end Retrieval-Augmented Generation pipeline with hybrid search, cross-encoder reranking, streaming responses, and evaluation.

## Features

- **Hybrid Search** — Combines dense embeddings (SentenceTransformers) with BM25 sparse retrieval
- **Cross-Encoder Reranking** — Reranks retrieved documents with a dedicated cross-encoder model
- **Streaming Responses** — Token-by-token streaming via Server-Sent Events
- **RAG Evaluation** — Built-in Ragas metrics (faithfulness, answer relevancy, context precision)
- **Dockerized** — One command to spin up the API + ChromaDB

## Quick Start

```bash
cp .env.example .env
# Edit .env with your OpenAI API key

docker compose up -d
```

Or run locally:

```bash
pip install -e .
uvicorn src.app.main:app --reload --host 0.0.0.0 --port 8000
```

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/ingest` | Ingest text, file, or URL |
| POST | `/api/v1/query` | Ask a question (supports streaming) |
| GET | `/api/v1/stats` | Collection statistics |
| GET | `/health` | Health check |

## Example

```python
import httpx

# Ingest
httpx.post("http://localhost:8000/api/v1/ingest", json={"text": "Paris is the capital of France."})

# Query
response = httpx.post("http://localhost:8000/api/v1/query", json={"question": "What is the capital of France?"})
print(response.json()["answer"])
```

## Evaluation

```bash
python -c "
from src.eval.metrics import RAGEvaluator
evaluator = RAGEvaluator()
results = evaluator.evaluate(
    questions=['What is Paris?'],
    answers=['Paris is the capital of France.'],
    contexts=[['Paris is the capital of France.']],
    ground_truth=['Paris is the capital of France.']
)
print(results)
"
```
