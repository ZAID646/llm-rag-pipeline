from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    model_name: str = "gpt-4o-mini"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    rerank_top_k: int = 3
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    collection_name: str = "documents"

    class Config:
        env_file = ".env"


settings = Settings()
