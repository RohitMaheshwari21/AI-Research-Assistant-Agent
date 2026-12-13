"""Download and index the two starter papers named in Assignment 1."""
import asyncio
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag import index_pdf, list_indexed_papers

PAPERS = ("2409.13740", "1706.03762")
ARXIV_API = "https://export.arxiv.org/api/query"
MAX_PDF_BYTES = 30 * 1024 * 1024


async def seed() -> None:
    settings = get_settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    existing = {paper.get("arxiv_id") for paper in await asyncio.to_thread(list_indexed_papers)}
    async with httpx.AsyncClient(timeout=45, follow_redirects=True) as client:
        for index, arxiv_id in enumerate(PAPERS):
            if arxiv_id in existing:
                print(f"Already indexed: arXiv:{arxiv_id}")
                continue
            metadata_response = await client.get(ARXIV_API, params={"id_list": arxiv_id, "max_results": 1})
            metadata_response.raise_for_status()
            root = ET.fromstring(metadata_response.text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            entry = root.find("a:entry", ns)
            if entry is None:
                raise RuntimeError(f"arXiv returned no record for {arxiv_id}")
            title = " ".join(entry.findtext("a:title", default="", namespaces=ns).split())
            authors = [author.findtext("a:name", default="", namespaces=ns)
                       for author in entry.findall("a:author", ns)]
            published = entry.findtext("a:published", default="", namespaces=ns)
            year = int(published[:4]) if published[:4].isdigit() else None

            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            parts = []
            size = 0
            async with client.stream("GET", pdf_url) as response:
                response.raise_for_status()
                async for part in response.aiter_bytes():
                    size += len(part)
                    if size > MAX_PDF_BYTES:
                        raise ValueError(f"PDF for arXiv:{arxiv_id} exceeds 30 MB")
                    parts.append(part)
            pdf_bytes = b"".join(parts)
            if not pdf_bytes.startswith(b"%PDF"):
                raise ValueError(f"arXiv did not return a valid PDF for {arxiv_id}")
            safe_id = re.sub(r"[^0-9.]", "", arxiv_id)
            pdf_path = settings.upload_path / f"arxiv_{safe_id}.pdf"
            pdf_path.write_bytes(pdf_bytes)
            result = await asyncio.to_thread(index_pdf, pdf_path, title, f"arxiv:{arxiv_id}",
                                             authors, year, arxiv_id)
            print(f"Indexed {title} ({year}), {result['pages']} pages, {result['chunks_added']} passages")
            if index < len(PAPERS) - 1:
                await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(seed())
