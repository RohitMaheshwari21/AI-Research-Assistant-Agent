"""Download and index the proposal papers plus a curated RAG/agent starter set."""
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

PAPERS = (
    # The two papers named in Assignment 1.
    "2409.13740",  # Language agents achieve superhuman synthesis of scientific knowledge
    "1706.03762",  # Attention Is All You Need
    # Foundational RAG and agent papers for a useful first-run library.
    "2005.11401",  # Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
    "2210.03629",  # ReAct: Synergizing Reasoning and Acting in Language Models
    "2302.04761",  # Toolformer: Language Models Can Teach Themselves to Use Tools
    "2310.11511",  # Self-RAG: Learning to Retrieve, Generate, and Critique
    "2312.10997",  # Retrieval-Augmented Generation for Large Language Models: A Survey
    "2404.16130",  # From Local to Global: A Graph RAG Approach to Query-Focused Summarization
    "1903.10676",  # SciBERT: A Pretrained Language Model for Scientific Text
    "2201.11903",  # Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
)
ARXIV_API = "https://export.arxiv.org/api/query"
MAX_PDF_BYTES = 30 * 1024 * 1024
ARXIV_MAX_RETRIES = 4
ARXIV_BASE_BACKOFF_SECONDS = 5
FALLBACK_METADATA = {
    # Use the arXiv record details directly for this paper if the public metadata
    # endpoint is rate-limiting the seed job.
    "2201.11903": {
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "authors": ["Jason Wei", "Xuezhi Wang", "Dale Schuurmans", "Maarten Bosma",
                    "Brian Ichter", "Fei Xia", "Ed Chi", "Quoc Le", "Denny Zhou"],
        "year": 2022,
    },
}


async def fetch_metadata(client: httpx.AsyncClient, arxiv_id: str) -> httpx.Response:
    """Fetch one arXiv record with bounded backoff for transient rate limits."""
    for attempt in range(ARXIV_MAX_RETRIES):
        response = await client.get(ARXIV_API, params={"id_list": arxiv_id, "max_results": 1})
        if response.status_code != 429 and response.status_code < 500:
            response.raise_for_status()
            return response
        if attempt == ARXIV_MAX_RETRIES - 1:
            response.raise_for_status()
        retry_after = response.headers.get("Retry-After", "")
        try:
            server_delay = float(retry_after)
        except ValueError:
            server_delay = 0
        delay = max(server_delay, ARXIV_BASE_BACKOFF_SECONDS * (2 ** attempt))
        print(f"arXiv rate-limited; retrying arXiv:{arxiv_id} in {delay:.0f}s")
        await asyncio.sleep(delay)
    raise RuntimeError(f"Could not retrieve arXiv metadata for {arxiv_id}")


async def seed() -> None:
    settings = get_settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    existing = {paper.get("arxiv_id") for paper in await asyncio.to_thread(list_indexed_papers)}
    async with httpx.AsyncClient(timeout=45, follow_redirects=True) as client:
        for index, arxiv_id in enumerate(PAPERS):
            if arxiv_id in existing:
                print(f"Already indexed: arXiv:{arxiv_id}")
                continue
            fallback = FALLBACK_METADATA.get(arxiv_id)
            if fallback:
                title, authors, year = fallback["title"], fallback["authors"], fallback["year"]
            else:
                metadata_response = await fetch_metadata(client, arxiv_id)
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
            # Keep requests to arXiv spaced out to avoid triggering its API limits.
            await asyncio.sleep(3)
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
