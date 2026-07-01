from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., description="User question")
    top_k: int = Field(default=5, ge=1, le=20)
    stream: bool = Field(default=False)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: float


class IngestRequest(BaseModel):
    file_path: str | None = None
    url: str | None = None
    text: str | None = None


class IngestResponse(BaseModel):
    chunks: int
    collection: str
