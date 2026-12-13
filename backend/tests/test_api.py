import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from app import main, rag


class FakeCollection:
    def __init__(self):
        self.records = {}

    def delete(self, where):
        paper_id = where["paper_id"]
        self.records = {key: value for key, value in self.records.items()
                        if value["paper_id"] != paper_id}

    def add(self, ids, documents, metadatas, embeddings):
        for item_id, text, metadata, _embedding in zip(ids, documents, metadatas, embeddings):
            self.records[item_id] = {"text": text, **metadata}

    def get(self, include=None):
        return {"metadatas": [
            {key: value for key, value in row.items() if key != "text"}
            for row in self.records.values()
        ]}


def test_pdf_upload_indexes_pages_and_rejects_non_pdf(tmp_path, monkeypatch):
    collection = FakeCollection()

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return np.ones((len(texts), 2), dtype=float)

    monkeypatch.setattr(rag, "_collection_handle", lambda: collection)
    monkeypatch.setattr(rag, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path / "uploads"))
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Synthetic upload verification text.")
    pdf_bytes = doc.tobytes()
    doc.close()

    client = TestClient(main.app)
    response = client.post("/api/papers/upload", files={
        "file": ("synthetic.pdf", pdf_bytes, "application/pdf")
    })

    assert response.status_code == 200
    assert response.json()["pages"] == 1
    assert response.json()["chunks_added"] == 1
    assert len(client.get("/api/papers").json()["papers"]) == 1
    assert client.post("/api/papers/upload", files={
        "file": ("not-a-pdf.pdf", b"plain text", "application/pdf")
    }).status_code == 400
    assert client.post("/api/papers/upload", files={
        "file": ("notes.txt", b"%PDF-fake", "text/plain")
    }).status_code == 400
    assert client.post("/api/papers/import", json={
        "paper_id": "source:test", "title": "Unexpected URL",
        "pdf_url": "http://127.0.0.1/private.pdf",
    }).status_code == 400


def test_open_access_import_indexes_once_and_reuses_duplicate(tmp_path, monkeypatch):
    collection = FakeCollection()

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return np.ones((len(texts), 2), dtype=float)

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "A safely imported research passage.")
    pdf_bytes = doc.tobytes()
    doc.close()

    class FakeResponse:
        is_redirect = False
        headers = {}

        def raise_for_status(self):
            return None

        async def aiter_bytes(self):
            yield pdf_bytes

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class FakeClient:
        requests = 0

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def stream(self, *_args, **_kwargs):
            self.requests += 1
            return FakeResponse()

    monkeypatch.setattr(rag, "_collection_handle", lambda: collection)
    monkeypatch.setattr(rag, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path / "uploads"))
    client = TestClient(main.app)
    payload = {
        "paper_id": "arxiv:2501.01234", "title": "Imported Study",
        "pdf_url": "https://arxiv.org/pdf/2501.01234.pdf", "authors": ["A. Researcher"],
        "year": 2025, "arxiv_id": "2501.01234",
    }

    first = client.post("/api/papers/import", json=payload)
    second = client.post("/api/papers/import", json=payload)

    assert first.status_code == 200
    assert first.json()["chunks_added"] == 1
    assert first.json()["already_indexed"] is False
    assert second.status_code == 200
    assert second.json()["already_indexed"] is True
    assert len(collection.records) == 1


def test_public_api_requires_the_workspace_access_code(monkeypatch):
    import base64

    monkeypatch.setattr(main.settings, "app_access_password", "sample-access-code")
    client = TestClient(main.app)

    assert client.get("/api/papers").status_code == 401
    encoded = base64.b64encode(b"researcher:sample-access-code").decode("ascii")
    authorized = client.get("/api/papers", headers={"Authorization": f"Basic {encoded}"})
    assert authorized.status_code == 200
    monkeypatch.setattr(main.settings, "app_access_password", "")
