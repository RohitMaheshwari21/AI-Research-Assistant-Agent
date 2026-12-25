import hashlib
import re
import math
import os
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from .config import get_settings

if get_settings().hf_hub_offline:
    os.environ["HF_HUB_OFFLINE"] = "1"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
_client = None
_collection = None
_embedding_model = None


def _collection_handle():
    global _client, _collection
    if _collection is None:
        import chromadb

        path = Path(get_settings().chroma_path)
        path.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(path))
        _collection = _client.get_or_create_collection("research_papers", metadata={"hnsw:space": "cosine"})
    return _collection


def _embedder():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        cache_path = Path(get_settings().embedding_cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        _embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                               cache_folder=str(cache_path))
    return _embedding_model


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=min(overlap, max(0, size - 1)),
            separators=["\n\n", "\n", " ", ""],
        )
        return splitter.split_text(text)
    except ImportError:  # Keeps lightweight local checks usable before optional installs.
        pass
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("; ", start, end), text.rfind(" ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def clean_page_texts(page_lines: list[list[str]]) -> list[str]:
    """Remove repeated headers/footers and page numbers while preserving page order."""
    repeated = Counter(re.sub(r"\s+", " ", line).strip().casefold()
                       for lines in page_lines for line in lines if line.strip())
    threshold = max(2, math.ceil(len(page_lines) * 0.3))
    repeated_lines = {line for line, count in repeated.items() if count >= threshold and len(line) > 3}
    result = []
    for lines in page_lines:
        cleaned = []
        for line in lines:
            normalized = re.sub(r"\s+", " ", line).strip()
            if not normalized or normalized.casefold() in repeated_lines:
                continue
            if re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?", normalized, re.I):
                continue
            cleaned.append(normalized)
        result.append(" ".join(cleaned))
    return result


def canonical_arxiv_id(value: str | None) -> str:
    return re.sub(r"v\d+$", "", (value or "").strip())


def _paper_metadata(meta: dict) -> dict:
    """Repair the legacy BERT import on read, without rewriting stored vectors."""
    if (canonical_arxiv_id(meta.get("arxiv_id")) == "1810.04805"
            and (meta.get("title") or "").endswith("Understanding Jacob Devlin")):
        return {**meta, "title": meta["title"].removesuffix(" Jacob Devlin"),
                "authors": meta.get("authors") or "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova"}
    return meta


def _front_matter_title(page_lines: list[list[str]]) -> str | None:
    """Use the first-page heading when a PDF has no useful embedded title."""
    if not page_lines:
        return None
    title_lines: list[str] = []
    for raw_line in page_lines[0]:
        line = " ".join(raw_line.split())
        if not line:
            if title_lines:
                continue
            continue
        if re.search(r"\b(?:arxiv|doi)\s*[:/]", line, re.IGNORECASE):
            continue
        if (re.search(r"\babstract\b", line, re.IGNORECASE)
                or re.match(r"^(?:\d+(?:\.\d+)*\s+)?introduction\b", line, re.IGNORECASE)
                or re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", line)
                or re.search(r"\b(university|institute|department|laboratory|google ai|research lab)\b", line, re.IGNORECASE)):
            break
        words = re.findall(r"\b[A-Z][a-z]+(?:-[A-Z][a-z]+)?\b", line)
        if len(words) >= 6:
            break
        if re.fullmatch(r"\d{1,4}", line):
            continue
        title_lines.append(line)
        if len(title_lines) >= 3:
            break
    title = " ".join(title_lines).strip(" \t-–—")
    return title if len(title) >= 8 else None


def _arxiv_metadata(arxiv_id: str) -> dict[str, Any] | None:
    """Return the canonical title/authors for an arXiv PDF when available."""
    response = httpx.get(
        "https://export.arxiv.org/api/query",
        params={"id_list": canonical_arxiv_id(arxiv_id), "max_results": 1},
        timeout=5.0,
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    entry = root.find("{http://www.w3.org/2005/Atom}entry")
    if entry is None:
        return None
    title = " ".join((entry.findtext("{http://www.w3.org/2005/Atom}title") or "").split())
    authors = [" ".join((node.findtext("{http://www.w3.org/2005/Atom}name") or "").split())
               for node in entry.findall("{http://www.w3.org/2005/Atom}author")]
    published = entry.findtext("{http://www.w3.org/2005/Atom}published") or ""
    year_match = re.match(r"(19\d{2}|20\d{2})", published)
    return {"title": title, "authors": [name for name in authors if name],
            "year": int(year_match.group(1)) if year_match else None}


def index_pdf(pdf_path: Path, title: str | None = None, paper_id: str | None = None,
              authors: list[str] | None = None, year: int | None = None, arxiv_id: str | None = None) -> dict[str, Any]:
    import pymupdf

    provided_title = title is not None
    doc = pymupdf.open(pdf_path)
    try:
        pdf_metadata = doc.metadata or {}
        page_lines = [page.get_text("text").splitlines() for page in doc]
        raw_title = (pdf_metadata.get("title") or "").strip()
        title = title or (raw_title if raw_title and raw_title.casefold() not in {"untitled", "unknown"}
                          else _front_matter_title(page_lines) or Path(pdf_path).stem)
        if not authors:
            author_text = (pdf_metadata.get("author") or "").strip()
            authors = [author_text] if author_text else []
        if not year:
            date_match = re.search(r"(?:D:)?(19\d{2}|20\d{2})", pdf_metadata.get("creationDate") or "")
            year = int(date_match.group(1)) if date_match else None
        if not arxiv_id:
            front_matter = " ".join([Path(pdf_path).name, pdf_metadata.get("subject", ""),
                                      pdf_metadata.get("keywords", ""),
                                      *[line for page in page_lines[:2] for line in page]])
            arxiv_match = re.search(
                r"(?:arxiv(?:\.org/(?:abs|pdf)/)?\s*[:/]?\s*)(\d{4}\.\d{4,5}(?:v\d+)?)",
                front_matter, re.IGNORECASE,
            )
            arxiv_id = arxiv_match.group(1) if arxiv_match else None
        if arxiv_id and not provided_title:
            try:
                canonical = _arxiv_metadata(arxiv_id)
            except (httpx.HTTPError, ET.ParseError, ValueError):
                canonical = None
            if canonical and canonical.get("title"):
                title = canonical["title"]
                authors = authors or canonical.get("authors") or []
                year = year or canonical.get("year")
        normalized_title = re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()
        if not paper_id:
            if arxiv_id:
                paper_id = "arxiv:" + canonical_arxiv_id(arxiv_id)
            else:
                paper_id = "upload:" + hashlib.sha256(normalized_title.encode("utf-8")).hexdigest()[:20]
        ids, texts, metadata = [], [], []
        for page_no, page_text in enumerate(clean_page_texts(page_lines), start=1):
            for part_no, chunk in enumerate(split_text(page_text)):
                cid = f"{paper_id}:p{page_no}:c{part_no}"
                ids.append(cid); texts.append(chunk)
                metadata.append({"paper_id": paper_id, "title": title, "authors": ", ".join(authors or []),
                                 "year": int(year or 0), "arxiv_id": arxiv_id or "", "page": page_no,
                                 "source": str(pdf_path.name)})
        if not texts:
            raise ValueError("This PDF contains no extractable text.")
        vectors = _embedder().encode(texts, normalize_embeddings=True).tolist()
        collection = _collection_handle()
        # Generate embeddings before replacing the old version, so an embedding
        # failure does not delete the previously indexed copy.
        try:
            indexed = collection.get(include=["metadatas"])
            replacement_ids = {
                str(meta.get("paper_id"))
                for meta in indexed.get("metadatas", [])
                if meta and (
                    (normalized_title and normalized_title == re.sub(
                        r"[^a-z0-9]+", " ", str(meta.get("title") or "").casefold()).strip())
                    or (arxiv_id and canonical_arxiv_id(arxiv_id) ==
                        canonical_arxiv_id(meta.get("arxiv_id")))
                )
            }
            for old_id in replacement_ids:
                if old_id:
                    collection.delete(where={"paper_id": old_id})
        except (AttributeError, KeyError, TypeError):
            pass
        collection.delete(where={"paper_id": paper_id})
        collection.add(ids=ids, documents=texts, metadatas=metadata, embeddings=vectors)
        return {"paper_id": paper_id, "title": title, "pages": len(doc), "chunks_added": len(ids)}
    finally:
        doc.close()


def retrieve(query: str, limit: int = 5, paper_ids: list[str] | None = None) -> list[dict[str, Any]]:
    return retrieve_many([query], limit=limit, paper_ids=paper_ids)[0]


def retrieve_many(queries: list[str], limit: int = 5,
                  paper_ids: list[str] | None = None) -> list[list[dict[str, Any]]]:
    """Embed and retrieve a batch of queries in one model call."""
    if not queries:
        return []
    collection = _collection_handle()
    if collection.count() == 0:
        return [[] for _ in queries]
    vectors = _embedder().encode(queries, normalize_embeddings=True)
    if hasattr(vectors, "tolist"):
        vectors = vectors.tolist()
    kwargs: dict[str, Any] = {"query_embeddings": vectors, "n_results": min(limit, collection.count()),
                              "include": ["documents", "metadatas", "distances"]}
    if paper_ids:
        kwargs["where"] = {"paper_id": {"$in": paper_ids}}
    raw = collection.query(**kwargs)
    batch_results = []
    documents = raw.get("documents") or [[] for _ in queries]
    metadatas = raw.get("metadatas") or [[] for _ in queries]
    distances = raw.get("distances") or [[] for _ in queries]
    for query_index in range(len(queries)):
        results = []
        for item_index, text in enumerate(documents[query_index] or []):
            meta = _paper_metadata((metadatas[query_index] or [])[item_index] or {})
            distance = (distances[query_index] or [])[item_index]
            results.append({"text": text, "metadata": meta, "distance": distance})
            if raw.get("ids"):
                part = re.search(r":c(\d+)$", raw["ids"][query_index][item_index])
                if part:
                    results[-1]["chunk_index"] = int(part[1])
        batch_results.append(results)
    return batch_results


def list_indexed_papers() -> list[dict[str, Any]]:
    collection = _collection_handle()
    rows = collection.get(include=["metadatas"])
    papers: dict[str, dict[str, Any]] = {}
    for meta in rows.get("metadatas") or []:
        if not meta:
            continue
        meta = _paper_metadata(meta)
        pid = meta.get("paper_id", "")
        arxiv_id = canonical_arxiv_id(meta.get("arxiv_id"))
        key = arxiv_id or pid
        row = papers.setdefault(key, {"paper_id": pid, "title": meta.get("title", ""),
                                      "authors": meta.get("authors", ""), "year": meta.get("year") or None,
                                      "arxiv_id": arxiv_id or None, "chunks": 0})
        row["chunks"] += 1
    return list(papers.values())
