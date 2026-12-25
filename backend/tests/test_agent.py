from types import SimpleNamespace

import pytest

from app import agent
from app.agent import infer_mode
from app.schemas import Paper


def test_auto_mode_routes_common_research_requests():
    assert infer_mode("Find three recent papers on RAG evaluation", "auto") == "search"
    assert infer_mode("Compare the methods in these papers", "auto") == "compare"
    assert infer_mode("Write a literature review about research agents", "auto") == "literature_review"
    assert infer_mode("Summarise this paper", "auto") == "summarize"
    assert infer_mode("What does the paper conclude?", "auto") == "answer"


def test_explicit_mode_is_preserved():
    assert infer_mode("Any request", "compare") == "compare"


def test_references_section_is_replaced_with_one_canonical_bibliography():
    evidence = [{"metadata": {"title": "BERT: A Research Paper", "authors": "J. Devlin",
                              "year": 2019, "arxiv_id": "1810.04805v2", "page": 4}}]

    answer = agent._replace_references_section(
        "Summary text.\n\n**References**\n[internal-id] internal-id, pp. 3, 4.", evidence)

    assert answer.count("References") == 1
    assert "internal-id" not in answer
    assert '“BERT: A Research Paper”' in answer


@pytest.mark.asyncio
async def test_gemini_tool_plan_searches_indexes_and_compares_three_papers(monkeypatch, tmp_path):
    papers = [Paper(
        paper_id=f"arxiv:250{i}.12345", title=f"RAG Evaluation Study {i}",
        authors=[f"Researcher {i}"], year=2025, arxiv_id=f"250{i}.12345",
        url=f"https://arxiv.org/abs/250{i}.12345",
        pdf_url=f"https://arxiv.org/pdf/250{i}.12345.pdf",
    ) for i in range(1, 4)]
    indexed = []
    seen = {}

    async def fake_search(query, limit):
        seen["query"] = query
        seen["search_limit"] = limit
        return papers, []

    async def fake_download(_url, _max_bytes):
        return b"%PDF-1.7 test"

    def fake_index(_path, title, paper_id, authors, year, arxiv_id):
        row = {"paper_id": paper_id, "title": title, "authors": ", ".join(authors),
               "year": year, "arxiv_id": arxiv_id, "chunks": 1}
        indexed.append(row)
        return {"paper_id": paper_id, "title": title, "pages": 1, "chunks_added": 1}

    def fake_retrieve(_query, limit, paper_ids=None):
        seen.setdefault("retrieval_groups", []).append(tuple(paper_ids or []))
        row = next(item for item in indexed if item["paper_id"] in (paper_ids or []))
        return [{"text": f"Evidence from {row['title']}.", "distance": 0.1,
                 "metadata": {**row, "page": 1}}]

    async def fake_generate(prompt, tools, maximum_tool_calls):
        seen["prompt"] = prompt
        seen["maximum_tool_calls"] = maximum_tool_calls
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Search papers", "Download three papers", "Compare evidence"])
        await by_name["list_paper_library"]()
        result = await by_name["search_research_papers"]("RAG evaluation", 8)
        await by_name["add_papers_to_library"]([p["paper_id"] for p in result["papers"]])
        await by_name["retrieve_paper_passages"]("Compare their methods", [p.paper_id for p in papers])
        return "".join(f"Study {i} reports evidence [RAG Evaluation Study {i}, p. 1].\n" for i in range(1, 4))

    monkeypatch.setattr(agent, "search_papers", fake_search)
    monkeypatch.setattr(agent, "_download_pdf", fake_download)
    monkeypatch.setattr(agent, "index_pdf", fake_index)
    monkeypatch.setattr(agent, "list_indexed_papers", lambda: list(indexed))
    monkeypatch.setattr(agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent, "get_settings", lambda: SimpleNamespace(
        max_upload_mb=30, upload_dir=str(tmp_path / "uploads")))
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    events = []

    async def on_step(step, message):
        events.append((step, message))

    result = await agent.run_agent(
        "Find three recent open-access papers on RAG evaluation and compare their methods.",
        "compare", on_step=on_step,
    )

    assert seen["search_limit"] >= 3
    assert len(indexed) == 3
    assert len(result["evidence"]) == 3
    assert result["status"] == "ok"
    assert result["citation_check"]["valid"] is True
    assert result["tool_calls"] == 5
    assert "Plan:" in " ".join(message for _, message in events)
    assert "### References" in result["answer"]


@pytest.mark.asyncio
async def test_search_mode_returns_search_results_without_retrieval(monkeypatch):
    paper = Paper(paper_id="arxiv:2501.12345", title="A Paper", year=2025,
                  url="https://arxiv.org/abs/2501.12345")

    async def fake_search(query, limit):
        return [paper], []

    async def fake_generate(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Search paper indexes"])
        await by_name["search_research_papers"]("example", 5)
        return "A Paper (2025) is available at https://arxiv.org/abs/2501.12345."

    def unexpected_retrieve(*_args, **_kwargs):
        raise AssertionError("Search-only mode should not retrieve passages")

    monkeypatch.setattr(agent, "search_papers", fake_search)
    monkeypatch.setattr(agent, "retrieve", unexpected_retrieve)
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    result = await agent.run_agent("Find papers about example", "search")

    assert result["mode"] == "search"
    assert result["papers"], result.get("errors")
    assert result["papers"][0]["title"] == "A Paper"
    assert result["status"] == "ok"


@pytest.mark.asyncio
async def test_summarize_mode_only_offers_indexed_source_tools(monkeypatch):
    seen = {}

    async def fake_generate(_prompt, tools, maximum_tool_calls):
        seen["tools"] = {tool.__name__ for tool in tools}
        seen["maximum_tool_calls"] = maximum_tool_calls
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Check the library", "Retrieve evidence", "Summarize"])
        await by_name["list_paper_library"]()
        await by_name["retrieve_paper_passages"]("RAG architecture and limitations")
        return "The survey describes three RAG paradigms [RAG Survey, p. 1]."

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: [{"paper_id": "paper:survey"}])
    monkeypatch.setattr(agent, "retrieve", lambda *_args, **_kwargs: [{
        "text": "The survey describes three RAG paradigms.", "distance": 0.1,
        "metadata": {"paper_id": "paper:survey", "title": "RAG Survey", "authors": "A. Author",
                     "year": 2024, "arxiv_id": "2401.12345", "page": 1},
    }])
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    result = await agent.run_agent("Summarize RAG approaches", "summarize")

    assert seen["tools"] == {"plan_research", "list_paper_library", "retrieve_paper_passages"}
    assert seen["maximum_tool_calls"] == 4
    assert result["status"] == "ok"
    assert result["tool_calls"] == 3


@pytest.mark.asyncio
async def test_tool_limit_uses_plain_grounded_synthesis_fallback(monkeypatch):
    seen = {}

    async def exhausted_tools(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Find the source", "Retrieve evidence"])
        await by_name["list_paper_library"]()
        await by_name["retrieve_paper_passages"]("survey question")
        raise RuntimeError("automatic function call limit reached")

    async def synthesize(prompt):
        seen["prompt"] = prompt
        return "The survey groups RAG into three paradigms [RAG Survey, p. 2]."

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: [{"paper_id": "paper:survey"}])
    monkeypatch.setattr(agent, "retrieve", lambda *_args, **_kwargs: [{
        "text": "The survey groups RAG into three paradigms.", "distance": 0.1,
        "metadata": {"paper_id": "paper:survey", "title": "RAG Survey", "authors": "A. Author",
                     "year": 2024, "arxiv_id": "2401.12345", "page": 2},
    }])
    monkeypatch.setattr(agent, "generate_with_tools", exhausted_tools)
    monkeypatch.setattr(agent, "generate_from_evidence", synthesize)

    result = await agent.run_agent("Summarize the RAG survey", "summarize")

    assert result["status"] == "ok"
    assert "retrieved source passages below" in seen["prompt"]
    assert "RAG Survey" in seen["prompt"]
    assert "[RAG Survey, p. 2]" in result["answer"]


@pytest.mark.asyncio
async def test_compare_refuses_to_claim_coverage_from_one_paper(monkeypatch):
    async def fake_generate(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Retrieve both papers"])
        await by_name["list_paper_library"]()
        await by_name["retrieve_paper_passages"]("compare papers", ["paper:one"])
        return "Paper One reports a method [Paper One, p. 1]."

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: [{"paper_id": "paper:one"}])
    monkeypatch.setattr(agent, "retrieve", lambda *_args, **_kwargs: [{
        "text": "A method from paper one.", "distance": 0.1,
        "metadata": {"paper_id": "paper:one", "title": "Paper One", "authors": "A. Author",
                     "year": 2024, "arxiv_id": "2401.12345", "page": 1},
    }])
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    result = await agent.run_agent("Compare Paper One and Paper Two", "compare")

    assert result["status"] == "insufficient_sources"
    assert "1 distinct paper(s)" in result["answer"]


@pytest.mark.asyncio
async def test_compare_resolves_named_starter_papers_even_if_model_omits_one_id(monkeypatch):
    papers = [
        {"paper_id": "arxiv:2005.11401", "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
         "arxiv_id": "2005.11401", "authors": "P. Lewis", "year": 2020},
        {"paper_id": "arxiv:2310.11511", "title": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
         "arxiv_id": "2310.11511", "authors": "A. Asai", "year": 2023},
    ]
    retrieved_ids = []

    async def fake_generate(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Identify both papers", "Retrieve both sources"])
        await by_name["list_paper_library"]()
        # Simulate Gemini omitting the first paper's ID.
        await by_name["retrieve_paper_passages"]("compare retrieval behavior", ["arxiv:2310.11511"])
        return ("Original RAG uses a retrieval pipeline [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, p. 1]. "
                "Self-RAG adds reflection tokens [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection, p. 1].")

    def fake_retrieve(_query, _limit, paper_ids=None):
        paper_id = paper_ids[0]
        retrieved_ids.append(paper_id)
        paper = next(row for row in papers if row["paper_id"] == paper_id)
        return [{"text": f"Evidence for {paper['title']}.", "distance": 0.1,
                 "metadata": {**paper, "page": 1}}]

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: papers)
    monkeypatch.setattr(agent, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    result = await agent.run_agent(
        "Compare the original RAG paper and Self-RAG in how they retrieve passages.", "compare")

    assert set(retrieved_ids) == {"arxiv:2005.11401", "arxiv:2310.11511"}
    assert result["status"] == "ok"
    assert len({item["metadata"]["paper_id"] for item in result["evidence"]}) == 2


@pytest.mark.asyncio
async def test_no_evidence_prevents_uncited_answer(monkeypatch):
    async def fake_generate(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Check the library"])
        await by_name["list_paper_library"]()
        await by_name["retrieve_paper_passages"]("question")
        return "The answer is definitely 42."

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: [])
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)
    monkeypatch.setattr(agent, "retrieve", lambda *_args, **_kwargs: [])

    result = await agent.run_agent("What is the answer?", "answer")

    assert result["status"] == "no_evidence"
    assert "could not find supporting passages" in result["answer"]


@pytest.mark.asyncio
async def test_answer_flags_weak_retrieval_and_formats_ieee_reference(monkeypatch):
    async def fake_generate(_prompt, tools, _maximum_tool_calls):
        by_name = {tool.__name__: tool for tool in tools}
        await by_name["plan_research"](["Retrieve evidence"])
        await by_name["retrieve_paper_passages"]("question")
        return "The study reports a result [Sample Study, p. 4]."

    monkeypatch.setattr(agent, "list_indexed_papers", lambda: [{"paper_id": "paper:one"}])
    monkeypatch.setattr(agent, "retrieve", lambda *_args, **_kwargs: [{
        "text": "A supporting research passage.", "distance": 0.86,
        "metadata": {"paper_id": "paper:one", "title": "Sample Study", "authors": "A. Researcher",
                     "year": 2025, "arxiv_id": "2501.01234", "page": 4},
    }])
    monkeypatch.setattr(agent, "generate_with_tools", fake_generate)

    result = await agent.run_agent("What did the study report?", "answer")

    assert result["status"] == "low_confidence"
    assert "Please check the evidence" in result["answer"]
    assert "arXiv:2501.01234" not in result["answer"]  # References are added only to verified answers.
