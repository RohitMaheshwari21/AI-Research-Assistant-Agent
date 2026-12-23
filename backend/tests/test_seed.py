import asyncio

import httpx
import pytest

from scripts import seed_proposal_papers as seed


def test_starter_collection_has_unique_proposal_and_related_papers():
    assert len(seed.PAPERS) == 10
    assert len(set(seed.PAPERS)) == len(seed.PAPERS)
    assert {"2409.13740", "1706.03762"}.issubset(seed.PAPERS)


@pytest.mark.asyncio
async def test_metadata_fetch_retries_arxiv_rate_limit(monkeypatch):
    request = httpx.Request("GET", seed.ARXIV_API)
    responses = [
        httpx.Response(429, headers={"Retry-After": "0"}, request=request),
        httpx.Response(200, text="<feed />", request=request),
    ]
    sleeps = []

    class Client:
        calls = 0

        async def get(self, *_args, **_kwargs):
            response = responses[self.calls]
            self.calls += 1
            return response

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    response = await seed.fetch_metadata(Client(), "1903.10676")

    assert response.status_code == 200
    assert sleeps == [seed.ARXIV_BASE_BACKOFF_SECONDS]
