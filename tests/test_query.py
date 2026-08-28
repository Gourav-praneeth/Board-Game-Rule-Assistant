from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.documents import Document

import app
import query


def test_format_context_preserves_content_and_metadata():
    docs = [
        Document(
            page_content="Build roads on paths.",
            metadata={"source": "rules.pdf", "page": 4},
        ),
        Document(page_content="Roll both dice.", metadata={}),
    ]

    context, sources = query.format_context(docs)

    assert "[Excerpt 1 - rules.pdf, page 4]" in context
    assert "Build roads on paths." in context
    assert "[Excerpt 2 - unknown, page ?]" in context
    assert sources == [
        {"source": "rules.pdf", "page": 4},
        {"source": "unknown", "page": "?"},
    ]


def test_answer_question_retrieves_context_and_invokes_llm(monkeypatch):
    docs = [
        Document(
            page_content="A seven activates the robber.",
            metadata={"source": "rules.pdf", "page": 5},
        )
    ]
    vector_store = Mock()
    vector_store.similarity_search.return_value = docs
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content="Move the robber (page 5).")
    chat_openai = Mock(return_value=llm)
    monkeypatch.setattr(query, "ChatOpenAI", chat_openai)

    result = query.answer_question("What happens on a seven?", vector_store, k=2)

    vector_store.similarity_search.assert_called_once_with(
        "What happens on a seven?", k=2
    )
    chat_openai.assert_called_once_with(model="gpt-4o-mini", temperature=0)
    assert "A seven activates the robber." in llm.invoke.call_args.args[0][1]["content"]
    assert result == {
        "answer": "Move the robber (page 5).",
        "sources": [{"source": "rules.pdf", "page": 5}],
        "retrieved_chunks": ["A seven activates the robber."],
    }


def test_answer_question_loads_default_vector_store(monkeypatch):
    vector_store = Mock()
    vector_store.similarity_search.return_value = []
    monkeypatch.setattr(query, "load_vector_store", Mock(return_value=vector_store))
    llm = Mock()
    llm.invoke.return_value = SimpleNamespace(content="Not enough information.")
    monkeypatch.setattr(query, "ChatOpenAI", Mock(return_value=llm))

    query.answer_question("Unknown rule")

    query.load_vector_store.assert_called_once_with()


def test_streamlit_question_uses_injected_vector_store(monkeypatch):
    vector_store = Mock()
    monkeypatch.setattr(
        app,
        "answer_question",
        Mock(
            return_value={
                "answer": "You must move the robber.",
                "sources": [{"source": "rules.pdf", "page": 5}],
            }
        ),
    )

    result = app.ask_question("What happens on a seven?", vector_store)

    assert result["answer"] == "You must move the robber."
    assert result["sources"] == [{"source": "rules.pdf", "page": 5}]
    app.answer_question.assert_called_once_with(
        "What happens on a seven?", vector_store
    )
