from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader


def load_pdf(path: str | Path) -> list[dict]:
    loader = PyPDFLoader(str(path))
    return [{"text": d.page_content, "metadata": d.metadata} for d in loader.load()]


def load_text(path: str | Path) -> list[dict]:
    loader = TextLoader(str(path))
    return [{"text": d.page_content, "metadata": d.metadata} for d in loader.load()]


def load_url(url: str) -> list[dict]:
    loader = WebBaseLoader(url)
    return [{"text": d.page_content, "metadata": {"source": url}} for d in loader.load()]
