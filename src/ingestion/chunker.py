from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.core.config import settings


def chunk_documents(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts = [d["text"] for d in docs]
    metadatas = [d["metadata"] for d in docs]
    chunks = splitter.create_documents(texts, metadatas=metadatas)
    return [{"text": c.page_content, "metadata": c.metadata} for c in chunks]
