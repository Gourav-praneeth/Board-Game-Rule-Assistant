from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

import ingest


def test_load_pdfs_requires_at_least_one_pdf(tmp_path):
    with pytest.raises(FileNotFoundError, match="No PDFs found"):
        ingest.load_pdfs(tmp_path)


def test_chunk_documents_retains_source_metadata():
    docs = [
        Document(
            page_content="Settlement rules. " * 20,
            metadata={"source": "rules.pdf", "page": 3},
        )
    ]

    chunks = ingest.chunk_documents(docs, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata == {"source": "rules.pdf", "page": 3} for chunk in chunks)
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)


def test_prepare_vector_store_reuses_existing_index(tmp_path, monkeypatch):
    persist_dir = tmp_path / "chroma_db"
    persist_dir.mkdir()
    (persist_dir / "chroma.sqlite3").touch()
    build_vector_store = Mock()
    monkeypatch.setattr(ingest, "PERSIST_DIR", persist_dir)
    monkeypatch.setattr(ingest, "build_vector_store", build_vector_store)

    result = ingest.prepare_vector_store()

    assert result == persist_dir
    build_vector_store.assert_not_called()


def test_prepare_vector_store_builds_missing_index(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    persist_dir = tmp_path / "chroma_db"
    rulebook_path = data_dir / "rules.pdf"
    docs = [Document(page_content="Rules", metadata={"page": 1})]
    chunks = [Document(page_content="Rules", metadata={"page": 1})]
    download_rulebook = Mock(side_effect=lambda: rulebook_path.touch())
    load_pdfs = Mock(return_value=docs)
    chunk_documents = Mock(return_value=chunks)
    build_vector_store = Mock()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(ingest, "DATA_DIR", data_dir)
    monkeypatch.setattr(ingest, "PERSIST_DIR", persist_dir)
    monkeypatch.setattr(ingest, "RULEBOOK_PATH", rulebook_path)
    monkeypatch.setattr(ingest, "download_rulebook", download_rulebook)
    monkeypatch.setattr(ingest, "load_pdfs", load_pdfs)
    monkeypatch.setattr(ingest, "chunk_documents", chunk_documents)
    monkeypatch.setattr(ingest, "build_vector_store", build_vector_store)

    result = ingest.prepare_vector_store()

    assert result == persist_dir
    download_rulebook.assert_called_once_with()
    load_pdfs.assert_called_once_with(data_dir)
    chunk_documents.assert_called_once_with(docs)
    build_vector_store.assert_called_once_with(chunks, persist_dir)
