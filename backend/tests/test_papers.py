import httpx
import pytest

from app import papers as paper_tools
from app.schemas import Paper


@pytest.mark.asyncio
async def test_search_retries_one_provider_and_keeps_the_other_provider_results(monkeypatch):
    calls = {"arxiv": 0}

    async def failing_arxiv(query: str, limit: int):
        calls["arxiv"] += 1
        raise httpx.ConnectError("simulated outage")

    async def working_scholar(query: str, limit: int):
        return [Paper(paper_id="s2:1", title="Example paper", year=2026)]

    monkeypatch.setattr(paper_tools, "search_arxiv", failing_arxiv)
    monkeypatch.setattr(paper_tools, "search_semantic_scholar", working_scholar)

    results, errors = await paper_tools.search_papers("example topic", limit=3)

    assert calls["arxiv"] == 2
    assert [paper.title for paper in results] == ["Example paper"]
    assert errors and errors[0].startswith("arXiv:")
