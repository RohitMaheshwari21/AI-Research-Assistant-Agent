---
title: AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review
emoji: 📚
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review

A student project for searching scientific papers, indexing PDFs, answering with page citations, comparing papers, and drafting literature reviews. The initial version uses FastAPI, React, LangGraph, ChromaDB, Sentence Transformers, PyMuPDF, Gemini, and MLflow.

## Quick start

1. Install Docker Desktop.
2. Copy `.env.example` to `.env` and add a Gemini API key. The app can start without a key, but generated answers will use the evidence-only fallback.
3. Run `docker compose up --build`.
4. Open `http://localhost:5173`. MLflow experiments are at `http://localhost:5000`.
5. In a second PowerShell window at the project root, load the starter library once:

   ```powershell
   docker compose exec api python scripts/seed_proposal_papers.py
   ```

   It indexes ten open-access papers covering the proposal examples, RAG, and research agents. The Compose volume keeps papers and Chroma chunks across restarts.

The repository-root `Dockerfile` is configured for the proposal's Docker-based Hugging Face Space deployment. See [docs/deployment.md](docs/deployment.md) for local and public deployment steps.

For a final evaluation walkthrough, use [docs/demo-guide.md](docs/demo-guide.md).

The starter-library seed command above is safe to rerun; it skips papers already indexed. The app also accepts uploaded PDFs and searches for papers on demand.

For local development, see [docs/development.md](docs/development.md). The first screen includes a three-step guide, sample requests, and a live connection indicator. Search results with open-access PDFs can be added directly to the paper library.

## First milestone

- Upload research PDFs and keep page numbers in indexed chunks.
- Search arXiv and Semantic Scholar, then add supported open-access PDFs to the library.
- Retrieve up to five relevant passages from the local Chroma library.
- Answer from retrieved evidence with paper and page citations, IEEE-style references, and a warning when retrieval confidence is low.
- Stream workflow progress to the React interface.
- Compare papers and draft literature reviews from indexed evidence.
- Keep experiments in MLflow and package the services with Docker Compose.
- Keep the project name and service title aligned with the submitted proposal: **AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review**.
- Run unit checks with `cd backend; .\.venv\Scripts\python -m pytest` after installing `requirements-dev.txt`.
- Run the 16-query retrieval golden set with `cd backend; .\.venv\Scripts\python evaluation\evaluate_retrieval.py` after indexing the starter library.

## Project layout

```text
backend/       FastAPI API, paper tools, RAG and agent workflow
frontend/      React/Vite interface
data/          Persistent Chroma data and uploaded PDFs (created at runtime)
mlflow.db     Local MLflow tracking database (created at runtime)
mlruns/       Local MLflow artifacts (created at runtime)
```

## Notes

- The proposal names two papers: arXiv:2409.13740 and arXiv:1706.03762. The starter seed adds eight related RAG, agent, and scientific NLP papers. Users can add more PDFs from the interface or search for papers on demand.
- API keys stay on the backend. Do not put them in frontend environment variables.
- Semantic Scholar works without a key with lower request limits; set `SEMANTIC_SCHOLAR_API_KEY` if available.
- The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` model. Allow outbound access for the model and paper APIs.
- Uploaded PDFs are treated as data. Their contents are never executed as instructions.
- See [docs/proposal-coverage.md](docs/proposal-coverage.md) for the requirement-by-requirement implementation check and deployment limits.
