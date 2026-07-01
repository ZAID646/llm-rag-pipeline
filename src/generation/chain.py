from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from src.core.config import settings

PROMPT_TEMPLATE = """You are a helpful AI assistant. Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer concisely and cite sources when possible. If the context doesn't contain the answer, say so."""


class GenerationChain:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            api_key=settings.openai_api_key,
        )
        self.prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )

    def generate(self, question: str, documents: list[dict]) -> str:
        context = "\n\n".join(
            f"[Source {i+1}] {d['text']}"
            for i, d in enumerate(documents)
        )
        messages = self.prompt.format(context=context, question=question)
        response = self.llm.invoke(messages)
        return response.content

    async def generate_stream(self, question: str, documents: list[dict]):
        context = "\n\n".join(
            f"[Source {i+1}] {d['text']}"
            for i, d in enumerate(documents)
        )
        messages = self.prompt.format(context=context, question=question)
        async for chunk in self.llm.astream(messages):
            yield chunk.content
