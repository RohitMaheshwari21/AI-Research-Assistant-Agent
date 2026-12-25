import asyncio
import re
import xml.etree.ElementTree as ET

import httpx

from .config import get_settings
from .schemas import Paper

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


def _arxiv_id(raw: str | None) -> str | None:
    if not raw:
        return None
    match = re.search(r"(?:abs/|pdf/)?(\d{4}\.\d{4,5}(?:v\d+)?)", raw)
    return match.group(1) if match else None


async def search_arxiv(query: str, limit: int = 5) -> list[Paper]:
    arxiv_id = _arxiv_id(query)
    clean_query = query.replace('"', "").strip()
    if arxiv_id:
        queries = [("id_list", arxiv_id)]
    else:
        # Search titles first so an exact paper request is not buried under
        # broad full-text matches, then search the full record for topical tasks.
        queries = [("search_query", f'ti:"{clean_query}"'),
                   ("search_query", f"all:{clean_query}")]
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        papers = []
        seen = set()
        for index, (parameter, value) in enumerate(queries):
            if index:
                await asyncio.sleep(3)  # arXiv asks clients to space requests.
            response = await client.get(ARXIV_API, params={parameter: value, "start": 0,
                                                           "max_results": max(limit * 2, 10),
                                                           "sortBy": "relevance"})
            response.raise_for_status()
            root = ET.fromstring(response.text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("a:entry", ns):
                ident = _arxiv_id(entry.findtext("a:id", default="", namespaces=ns))
                if not ident or ident in seen:
                    continue
                seen.add(ident)
                title = " ".join((entry.findtext("a:title", default="", namespaces=ns)).split())
                authors = [a.findtext("a:name", default="", namespaces=ns) for a in entry.findall("a:author", ns)]
                published = entry.findtext("a:published", default="", namespaces=ns)
                papers.append(Paper(
                    paper_id=f"arxiv:{ident}", title=title, authors=authors,
                    year=int(published[:4]) if published[:4].isdigit() else None,
                    abstract=" ".join((entry.findtext("a:summary", default="", namespaces=ns)).split()),
                    arxiv_id=ident, url=f"https://arxiv.org/abs/{ident}", pdf_url=f"https://arxiv.org/pdf/{ident}.pdf",
                ))
    return papers


async def search_semantic_scholar(query: str, limit: int = 5) -> list[Paper]:
    settings = get_settings()
    headers = {"x-api-key": settings.semantic_scholar_api_key} if settings.semantic_scholar_api_key else {}
    params = {"query": query, "limit": limit, "fields": "title,authors,year,abstract,openAccessPdf,url,externalIds"}
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        response = await client.get(S2_API, params=params, headers=headers)
        response.raise_for_status()
    papers = []
    for item in response.json().get("data", []):
        ext = item.get("externalIds") or {}
        aid = _arxiv_id(ext.get("ArXiv"))
        pdf = (item.get("openAccessPdf") or {}).get("url")
        papers.append(Paper(
            paper_id=f"s2:{item.get('paperId')}", title=item.get("title") or "Untitled",
            authors=[a.get("name", "") for a in item.get("authors", [])], year=item.get("year"),
            abstract=item.get("abstract") or "", arxiv_id=aid, url=item.get("url"), pdf_url=pdf,
        ))
    return papers


async def search_papers(query: str, limit: int = 5) -> tuple[list[Paper], list[str]]:
    results: list[Paper] = []
    errors: list[str] = []
    # Each provider has a short bounded retry so a transient outage does not
    # discard results from the other provider or trap the agent in a loop.
    for provider, fn in (("arXiv", search_arxiv), ("Semantic Scholar", search_semantic_scholar)):
        for attempt in range(2):
            try:
                results.extend(await fn(query, limit))
                break
            except (httpx.HTTPError, ValueError, ET.ParseError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                    errors.append(f"{provider} temporarily limited requests (429). Results may be incomplete. Try again later.")
                    break
                if attempt == 1:
                    errors.append(f"{provider}: {str(exc)[:180]}")
                else:
                    await asyncio.sleep(0.5)
    unique = {}
    for paper in results:
        key = re.sub(r"v\d+$", "", paper.arxiv_id) if paper.arxiv_id else paper.title.casefold()
        unique.setdefault(key, paper)
    return list(unique.values())[:limit], errors
