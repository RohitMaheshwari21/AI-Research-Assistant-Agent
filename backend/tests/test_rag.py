from app import rag
from app.rag import clean_page_texts, split_text


class FakeCollection:
    def __init__(self):
        self.records = {}

    def delete(self, where):
        paper_id = where["paper_id"]
        self.records = {key: value for key, value in self.records.items()
                        if value["metadata"]["paper_id"] != paper_id}

    def add(self, ids, documents, metadatas, embeddings):
        for item_id, text, metadata, _embedding in zip(ids, documents, metadatas, embeddings):
            self.records[item_id] = {"text": text, "metadata": metadata}


def test_split_text_caps_chunks_and_keeps_content():
    text = " ".join(f"term{i}" for i in range(180))
    chunks = split_text(text, size=120, overlap=20)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 120 for chunk in chunks)
    assert "term0" in chunks[0]
    assert "term179" in chunks[-1]


def test_clean_page_texts_removes_repeated_headers_and_page_numbers():
    pages = [
        ["Paper title", "Page 1", "First page has evidence."],
        ["Paper title", "Page 2", "Second page has evidence."],
        ["Paper title", "Page 3", "Third page has evidence."],
    ]

    cleaned = clean_page_texts(pages)

    assert cleaned == [
        "First page has evidence.",
        "Second page has evidence.",
        "Third page has evidence.",
    ]


def test_split_text_empty_input():
    assert split_text("  \n \t") == []


def test_arxiv_versions_are_listed_as_one_paper(monkeypatch):
    rows = [
        {"paper_id": "arxiv:2409.13740", "title": "Language agents", "authors": "A",
         "year": 2024, "arxiv_id": "2409.13740", "page": 1},
        {"paper_id": "arxiv:2409.13740v2", "title": "Language agents", "authors": "A",
         "year": 2024, "arxiv_id": "2409.13740v2", "page": 1},
    ]

    class Collection:
        def get(self, include=None):
            return {"metadatas": rows}

    monkeypatch.setattr(rag, "_collection_handle", lambda: Collection())

    papers = rag.list_indexed_papers()

    assert len(papers) == 1
    assert papers[0]["paper_id"] == "arxiv:2409.13740"
    assert papers[0]["chunks"] == 2


def test_index_pdf_keeps_page_citations_and_replaces_duplicate(tmp_path, monkeypatch):
    import pymupdf
    import numpy as np

    fake_collection = FakeCollection()

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return np.asarray([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(rag, "_collection_handle", lambda: fake_collection)
    monkeypatch.setattr(rag, "_embedder", lambda: FakeEmbedder())
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for number in (1, 2):
        page = doc.new_page()
        page.insert_text((72, 72), f"Evidence unique to research page {number}.")
    doc.save(pdf_path)
    doc.close()

    result = rag.index_pdf(pdf_path, title="Sample Paper", paper_id="paper:test")

    assert result["pages"] == 2
    assert result["chunks_added"] == 2
    assert {record["metadata"]["page"] for record in fake_collection.records.values()} == {1, 2}
    assert all(record["metadata"]["title"] == "Sample Paper"
               for record in fake_collection.records.values())

    page = pymupdf.open()
    page.new_page().insert_text((72, 72), "Updated paper contents.")
    page.save(pdf_path.with_name("updated.pdf"))
    page.close()
    rag.index_pdf(pdf_path.with_name("updated.pdf"), title="Sample Paper", paper_id="paper:test")
    assert len(fake_collection.records) == 1


def test_index_pdf_extracts_upload_metadata_and_uses_stable_identity(tmp_path, monkeypatch):
    import pymupdf
    import numpy as np

    fake_collection = FakeCollection()

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return np.asarray([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(rag, "_collection_handle", lambda: fake_collection)
    monkeypatch.setattr(rag, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(rag, "_arxiv_metadata", lambda _arxiv_id: None)

    first_path = tmp_path / "uploaded-paper.pdf"
    doc = pymupdf.open()
    doc.set_metadata({
        "title": "Research Paper from Metadata",
        "author": "A. Author; B. Author",
        "creationDate": "D:20240215",
    })
    doc.new_page().insert_text((72, 72), "arXiv:2409.13740\nEvidence on paper evaluation.")
    doc.save(first_path)
    doc.close()

    first = rag.index_pdf(first_path)
    stored = list(fake_collection.records.values())[0]
    assert first["paper_id"] == "arxiv:2409.13740"
    assert stored["metadata"]["title"] == "Research Paper from Metadata"
    assert stored["metadata"]["authors"] == "A. Author; B. Author"
    assert stored["metadata"]["year"] == 2024
    assert stored["metadata"]["arxiv_id"] == "2409.13740"

    updated_path = tmp_path / "renamed-upload.pdf"
    updated = pymupdf.open()
    updated.set_metadata({
        "title": "Research Paper from Metadata",
        "author": "A. Author; B. Author",
        "creationDate": "D:20240215",
    })
    updated.new_page().insert_text((72, 72), "arXiv:2409.13740\nUpdated evidence.")
    updated.save(updated_path)
    updated.close()
    second = rag.index_pdf(updated_path)

    assert second["paper_id"] == first["paper_id"]
    assert len(fake_collection.records) == 1


def test_front_matter_title_is_used_when_pdf_metadata_has_no_title():
    title = rag._front_matter_title([[
        "BERT: Pre-training of Deep Bidirectional Transformers for",
        "Language Understanding",
        "Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova",
        "Google AI Language",
        "Abstract",
    ]])

    assert title == "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"


def test_retrieve_many_batches_queries_and_returns_per_query_results(monkeypatch):
    seen = {}

    class Collection:
        def count(self):
            return 2

        def query(self, **kwargs):
            seen["query_embeddings"] = kwargs["query_embeddings"]
            return {
                "documents": [["passage one"], ["passage two"]],
                "metadatas": [[{"title": "Paper one", "page": 1}],
                              [{"title": "Paper two", "page": 2}]],
                "distances": [[0.1], [0.2]],
            }

    class Embedder:
        def encode(self, texts, normalize_embeddings=True):
            seen["texts"] = list(texts)
            return [[float(index), 1.0] for index, _ in enumerate(texts, start=1)]

    monkeypatch.setattr(rag, "_collection_handle", lambda: Collection())
    monkeypatch.setattr(rag, "_embedder", lambda: Embedder())

    groups = rag.retrieve_many(["first question", "second question"], limit=1)

    assert seen["texts"] == ["first question", "second question"]
    assert len(seen["query_embeddings"]) == 2
    assert groups[0][0]["metadata"]["title"] == "Paper one"
    assert groups[1][0]["metadata"]["page"] == 2
