"""
query.py

Core retrieval + generation logic. Import `answer_question()` from here in
both eval.py and app.py so there's a single source of truth for the pipeline
— you never want your eval script testing different logic than your app.

Run directly for a quick interactive CLI:
    python query.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PERSIST_DIR = BASE_DIR / "chroma_db"
TOP_K = 4  # how many chunks to retrieve per question

SYSTEM_PROMPT = """You are a Catan rules assistant. Answer the user's \
question using ONLY the provided rulebook excerpts below. \

Rules:
- If the excerpts don't contain enough information to answer confidently, \
say so explicitly rather than guessing.
- Always cite which excerpt(s) you used, e.g. "(Source: rulebook, page 7)".
- Be precise and concise. Rules disputes are often won or lost on exact \
wording, so don't paraphrase loosely.
"""


def load_vector_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(persist_directory=str(PERSIST_DIR), embedding_function=embeddings)


def format_context(docs):
    """Turn retrieved chunks into a labeled block the model can cite from,
    and return the same info as structured metadata for the UI/eval layer."""
    blocks = []
    sources = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[Excerpt {i} - {source}, page {page}]\n{doc.page_content}")
        sources.append({"source": source, "page": page})
    return "\n\n".join(blocks), sources


def answer_question(question: str, vector_store=None, k: int = TOP_K):
    """Returns {"answer": str, "sources": [...], "retrieved_chunks": [...]}"""
    if vector_store is None:
        vector_store = load_vector_store()

    retrieved_docs = vector_store.similarity_search(question, k=k)
    context, sources = format_context(retrieved_docs)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Rulebook excerpts:\n\n{context}\n\nQuestion: {question}"},
    ]
    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": sources,
        "retrieved_chunks": [d.page_content for d in retrieved_docs],
    }


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("Set OPENAI_API_KEY first.")
    vector_store = load_vector_store()
    print("Catan Rules Assistant (type 'quit' to exit)\n")
    while True:
        question = input("Q: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        result = answer_question(question, vector_store)
        print(f"\nA: {result['answer']}\n")


if __name__ == "__main__":
    main()
