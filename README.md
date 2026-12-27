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

A research workspace for finding scientific papers, building a persistent paper library, and producing evidence-grounded answers with page-level citations. The project combines an agent workflow with Retrieval-Augmented Generation (RAG), a React web interface, a FastAPI backend, ChromaDB, Gemini, Docker Compose, and MLflow.

> **Project status:** The local Docker Compose application, ten-paper starter seed, retrieval evaluation, and proposal coverage documentation are implemented. See [Proposal Coverage](docs/proposal-coverage.md) for requirement mapping and known deployment limits.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Run locally with Docker](#run-locally-with-docker)
- [Paper library and persistence](#paper-library-and-persistence)
- [Use the application](#use-the-application)
- [API endpoints](#api-endpoints)
- [MLflow and retrieval evaluation](#mlflow-and-retrieval-evaluation)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Development without Docker](#development-without-docker)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Security and limitations](#security-and-limitations)

## Features

- Upload and index research PDFs, preserving page numbers in retrieved passages.
- Search arXiv and Semantic Scholar for scientific papers.
- Add supported open-access PDFs from search results to the local library.
- Split cleaned page text into 1,000-character chunks with 150-character overlap.
- Embed chunks with sentence-transformers/all-MiniLM-L6-v2 and store them persistently in ChromaDB.
- Retrieve up to five relevant passages for research questions.
- Answer, summarize, search, compare, and draft literature reviews with visible workflow progress.
- Cite source papers and page numbers, show retrieved evidence, and flag weak evidence or citation mismatches.
- Track agent runs and retrieval metrics with MLflow.
- Run the frontend, API, and MLflow as separate local Docker Compose services.

## Architecture

~~~mermaid
flowchart LR
    User[Researcher] --> Browser[React frontend<br/>localhost:5173]
    Browser -->|HTTP and streamed events| API[FastAPI backend<br/>localhost:8000]
    API --> Agent[LangGraph research agent]
    Agent -->|Search and answer generation| Gemini[Gemini API]
    Agent -->|Paper search| Sources[arXiv and Semantic Scholar]
    API -->|PDFs, embeddings, chunks| Chroma[(ChromaDB<br/>app_data volume)]
    API -->|Runs and metrics| MLflow[MLflow server<br/>localhost:5000]
    MLflow --> Tracking[(mlflow_data volume)]
~~~

The browser sends a task to FastAPI. The agent chooses the relevant research tools. For evidence-based modes, the backend retrieves passages from ChromaDB and gives those passages to Gemini for synthesis. The API checks citations and streams the answer and progress back to the interface. MLflow records run parameters, status, evidence counts, tool calls, and citation checks.

For a component-by-component explanation in English/Roman Urdu, see the [Architecture Guide](docs/architecture-guide.md).

## Technology stack

| Layer | Technologies |
| --- | --- |
| User interface | React, Vite |
| API | Python 3.11+, FastAPI, Uvicorn |
| Agent workflow | LangGraph, Gemini function/tool calling |
| Paper search | arXiv API, Semantic Scholar API |
| PDF processing | PyMuPDF |
| RAG and vector storage | Sentence Transformers, ChromaDB, recursive text splitting |
| Experiment tracking | MLflow |
| Local packaging | Docker, Docker Compose |

## Run locally with Docker

### Requirements

- Docker Desktop with the Docker Engine running
- Internet access for first-time image/model downloads and paper search
- A Gemini API key for generated answers and summaries

### 1. Configure the environment

From the repository root, create the local environment file:

~~~powershell
Copy-Item .env.example .env
~~~

Edit .env and set GEMINI_API_KEY. Keep this file private; it is excluded from Git.

### 2. Build and start the services

~~~powershell
docker compose up --build -d
docker compose ps
~~~

Wait for the API and MLflow health checks to pass. Open:

| Service | Address |
| --- | --- |
| Web application | http://localhost:5173 |
| FastAPI interactive documentation | http://localhost:8000/docs |
| API health check | http://localhost:8000/health |
| MLflow dashboard | http://localhost:5000 |

The first image build can take several minutes because Docker installs Python/Node dependencies. Later starts can use:

~~~powershell
docker compose up -d
~~~

### 3. Seed the starter paper library

On a fresh installation, run this once from a second PowerShell window in the repository root:

~~~powershell
docker compose exec api python -u scripts/seed_proposal_papers.py
~~~

The script skips arXiv papers that are already indexed and can be rerun to resume a partial seed. It downloads and indexes ten open-access papers: the two papers named in the proposal plus related RAG, agent, and scientific NLP work. Seeding requires outbound access to arXiv and the embedding model repository.

Verify the indexed paper count:

~~~powershell
docker compose exec api python -c "from app.rag import list_indexed_papers; print('Papers:', len(list_indexed_papers()))"
~~~

On memory-constrained machines, MLflow can use a substantial amount of RAM. If seeding exits with code 137, temporarily stop MLflow while indexing, then start it again:

~~~powershell
docker compose stop mlflow
docker compose exec api python -u scripts/seed_proposal_papers.py
docker compose start mlflow
~~~

## Paper library and persistence

Uploaded PDFs are validated and saved under /app/data/uploads. PyMuPDF extracts page text; the backend cleans and splits it; Sentence Transformers creates embeddings; and ChromaDB stores vectors, text, and paper/page metadata in the research_papers collection.

In Docker Compose, the named app_data volume is mounted at /app/data. It keeps uploaded PDFs, ChromaDB, and the embedding cache across container stops and rebuilds. MLflow's database and artifacts are kept in the separate mlflow_data volume.

Use docker compose stop and docker compose up -d for normal stop/start. Avoid docker compose down -v unless you intend to delete the named volumes and their data.

## Use the application

### Frontend controls

| Control | What it does | How to use it |
| --- | --- | --- |
| **New research task** | Clears the current question, answer, and activity steps so the user can begin another task. The paper library remains available. | Click the button or press Ctrl+K. |
| **Research assistant** | Opens the main research workspace. | This is the primary workspace screen. |
| **Paper library** and the paper count | Scroll to the indexed-paper list and show how many papers are available. | Click the navigation item or the Papers count in the top bar. |
| **Add PDF** / **Upload paper** | Uploads a local PDF and asks the API to extract, chunk, embed, and index it. | Choose a PDF within the configured upload limit; wait for the indexed-passage confirmation. |
| **Research task field** | Takes a question or instruction for the agent. | Enter submits the task; Shift+Enter inserts a new line. |
| **Task mode selector** | Chooses the workflow the agent should run. | Select Auto, Answer from library, Search papers, Summarize papers, Compare papers, or Literature review. |
| **Sample requests** | Fills the task field with an example and selects its matching mode. | Select Compare 3 papers, Summarize, or Literature review, then edit or submit the example. |
| **Send task** | Sends the task to FastAPI and starts the agent workflow. | Available when the task field is non-empty and another task is not running. |
| **Connected / API offline** | Shows whether the browser can reach the API health endpoint. | If offline, start the Docker services and use the on-screen retry button. |
| **Activity icon and Agent Activity** | Jumps to and displays streamed research steps, progress, and warnings. | Open it while a request runs to see planning, library, search, download, and retrieval steps. |
| **Retrieved sources** | Reveals the exact passages and page numbers used for an evidence-based response. | Expand it under the response and compare passages with the answer. |
| **Papers Found / Add to library** | Shows search results and imports supported open-access PDFs into ChromaDB. | Review title/year, then click Add to library. If no PDF is available, the import action is disabled. |
| **Ask a follow-up question** | Returns focus to the task field for another request. | Click, enter a follow-up, and submit. |

### What each task mode does

| Mode | What the agent does | Source behavior |
| --- | --- | --- |
| **Auto mode** | Infers whether the request is a question, search, summary, comparison, or literature review. | Uses the matching workflow. |
| **Answer from library** | Answers a research question from retrieved indexed passages. | Uses ChromaDB; it does not search and download new papers. |
| **Search papers** | Finds paper metadata and open-access links from arXiv and Semantic Scholar. | Search results are metadata until a PDF is added to the library. |
| **Summarize papers** | Summarizes requested methods, findings, or limitations when the indexed passages support them. | Uses the current indexed library. |
| **Compare papers** | Compares evidence across sources and checks that at least two distinct papers support the response. | May search for and add relevant open-access papers if the library is insufficient. |
| **Literature review** | Produces a structured synthesis across a topic and checks for evidence from at least three papers. | May search for and add relevant open-access papers if needed. |

### Typical user workflow

1. Start the Docker services and open the workspace. Confirm the top bar says **Connected** and check that the Papers count is not zero.
2. Add sources first if the topic is not covered. Upload a PDF or use Search papers, then add a result with an available PDF to the library.
3. Enter a clear research request and choose a mode. Include the expected scope, such as methods, findings, limitations, or comparison criteria.
4. Submit the request. Read the live Agent Activity steps and any warnings while the agent works.
5. Read the response status. **Evidence grounded** means the citations passed the configured checks; **Check the evidence** means inspect the passages carefully; **More sources needed** means add relevant papers and retry.
6. Expand **Retrieved sources**, verify the cited passages and pages, and use **Ask a follow-up question** for the next task.
7. Inspect the resulting run in MLflow at http://localhost:5000 if you need to demonstrate tracking.

If a shared/public workspace access code is enabled, an access dialog appears first. Enter the code provided by the owner; the frontend keeps it in the current browser tab session.

An answer depends on what is indexed. A paper appearing in online search is not evidence for an answer until it has been added to the library and indexed. For a guided demonstration, see the [Demo Guide](docs/demo-guide.md).

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | API health response |
| GET | /api/papers | List indexed papers |
| POST | /api/papers/upload | Validate, upload, and index a PDF |
| POST | /api/papers/import | Download and index an allowed open-access PDF |
| POST | /api/tasks/stream | Run an agent task and stream progress/results as Server-Sent Events |

The interactive OpenAPI page is at http://localhost:8000/docs. If APP_ACCESS_PASSWORD is set, protected endpoints require the workspace access code.

## MLflow and retrieval evaluation

Each research task records parameters such as task mode, model, chunk settings, workflow plan, and prompt version, with metrics including evidence count, paper count, tool calls, response status, and citation checks.

The retrieval golden set contains 16 evidence queries. Run it from the repository root:

~~~powershell
docker compose exec api python evaluation/evaluate_retrieval.py
~~~

The evaluation reports and logs passage Recall@5, paper Hit@5, and Mean Reciprocal Rank (MRR). This is a small retrieval smoke evaluation; it is not a broad measure of answer accuracy across research topics.

## Configuration

Set these values in the root .env file. .env.example contains the defaults.

| Variable | Purpose | Default |
| --- | --- | --- |
| GEMINI_API_KEY | Gemini API credential; required for generated synthesis | empty |
| GEMINI_MODEL | Gemini model name | gemini-3.5-flash-lite |
| APP_ACCESS_PASSWORD | Optional local workspace access code; use a strong separate value for a public demo | empty |
| PUBLIC_DEMO | Enables public-demo startup checks | false |
| SEMANTIC_SCHOLAR_API_KEY | Optional key for Semantic Scholar request limits | empty |
| CHROMA_PATH | ChromaDB persistence directory | ./data/chroma |
| UPLOAD_DIR | Uploaded PDF directory | ./data/uploads |
| EMBEDDING_CACHE_DIR | Cached Sentence Transformers model files | ./data/huggingface |
| HF_HUB_OFFLINE | Use the model cache without network access | false |
| MLFLOW_TRACKING_URI | MLflow tracking endpoint or local store | sqlite:///./mlflow.db |
| FRONTEND_ORIGIN | Allowed browser origin for API requests | http://localhost:5173 |
| MAX_UPLOAD_MB | Maximum PDF upload size in megabytes | 30 |

Do not put API keys in frontend variables or commit .env.

## Project structure

~~~text
.
├── backend/
│   ├── app/
│   │   ├── agent.py          # Agent modes, tools, evidence checks, response workflow
│   │   ├── config.py         # Environment and application settings
│   │   ├── llm.py            # Gemini generation and retry handling
│   │   ├── main.py           # FastAPI routes, upload, streaming, MLflow logging
│   │   ├── papers.py         # arXiv and Semantic Scholar search
│   │   └── rag.py            # PDF extraction, chunking, embeddings, ChromaDB
│   ├── evaluation/           # Retrieval golden set and evaluation script
│   ├── scripts/              # Starter paper seeding script
│   ├── tests/                # Backend and API tests
│   ├── Dockerfile            # API container recipe
│   └── Dockerfile.mlflow     # MLflow container recipe
├── frontend/                 # React/Vite interface and Dockerfile
├── docs/                     # Architecture, demo, development, deployment, coverage guides
├── docker-compose.yml        # Local API, frontend, MLflow, health checks, volumes
├── Dockerfile                # Single-container Hugging Face Docker Space build
├── .env.example              # Safe environment variable template
└── README.md
~~~

## Development without Docker

### Backend

~~~powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
~~~

### Frontend

In another terminal, from the repository root:

~~~powershell
cd frontend
npm install
npm run dev
~~~

### Tests

From the backend folder:

~~~powershell
python -m pytest -q
~~~

The current backend suite has **33 passing tests**. To check a production frontend build from the frontend directory, run:

~~~powershell
npm run build
~~~

The Docker Compose file was also validated with `docker compose config -q`. These checks verify the implemented code paths and packaging configuration; they do not guarantee that every generated research answer is factually complete.

For local development settings, API details, and evaluation notes, see the [Development Guide](docs/development.md).

## Deployment

The root Dockerfile packages the built React interface and FastAPI app into one Docker container for a Hugging Face Docker Space. Hosted persistent data must be configured separately; without a persistent /data mount, local files inside the container can be lost on restart.

Hugging Face currently lists CPU Basic at $0/hour, while creating a Docker or Gradio Space requires a paid personal PRO plan or an eligible Team/Enterprise plan. Check [Hugging Face Spaces hardware and plan requirements](https://huggingface.co/docs/hub/spaces-overview#hardware-resources). Deployment setup and required secrets are documented in the [Deployment Guide](docs/deployment.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Browser page does not open | Check Docker Desktop and docker compose ps; wait for the frontend/API services to start. |
| Paper count is zero | Check that the seed or upload completed; then inspect GET /api/papers or the paper count command above. |
| Seed stops with exit code 137 | Likely memory pressure. Stop MLflow temporarily, rerun the seed, then start MLflow. |
| Answer says no evidence | Add and index a relevant PDF; answer/summarize modes use the indexed library. |
| Gemini generation fails | Check GEMINI_API_KEY, outbound internet access, and API logs with docker compose logs --tail=100 api. |
| Search result appears but is not in the library | Use **Add to library** for an available open-access PDF; metadata alone is not indexed evidence. |
| Semantic Scholar warning | It may be rate-limiting unauthenticated requests. Try again later or use arXiv/library results. |
| Data seems missing after a restart | Confirm the same Compose project/volumes are being used; do not run docker compose down -v. |

## Security and limitations

- Keep .env and API credentials private. The frontend never needs the Gemini key.
- Uploaded PDFs are parsed as data; their text is not executed as code or treated as trusted system instructions.
- Only supported arXiv and Semantic Scholar HTTPS hosts can be used for automatic PDF import.
- Retrieved answers can be incomplete or wrong. Review source passages and cited pages before relying on a claim.
- The starter library is an example corpus, not comprehensive coverage of all research fields.
- Live paper search and model generation require outbound network access. Provider rate limits and local memory can affect availability.
- Public deployment remains dependent on the project owner's hosting account, secrets, and persistent storage configuration.

## Project documentation

- [Architecture guide](docs/architecture-guide.md)
- [Final demo guide](docs/demo-guide.md)
- [Development guide](docs/development.md)
- [Deployment guide](docs/deployment.md)
- [Proposal coverage review](docs/proposal-coverage.md)

See the [live demo screenshots and integration checks](docs/demo-guide.md#live-execution-evidence).
