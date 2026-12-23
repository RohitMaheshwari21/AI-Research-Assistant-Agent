# Architecture and System Design

This document describes how the AI Research Assistant Agent works, how its services communicate, and where its data is stored.

## Project summary

The project helps researchers find scientific papers, create a persistent paper library, and produce evidence-grounded answers with page-level citations. It combines an agent workflow with Retrieval-Augmented Generation (RAG).

## Architecture

~~~mermaid
flowchart LR
    User[Researcher browser] -->|UI at port 5173| Frontend[React frontend]
    Frontend -->|HTTP and streamed events| API[FastAPI backend at port 8000]
    API --> Agent[LangGraph research agent]
    Agent -->|Answer generation| Gemini[Gemini API]
    Agent -->|Paper search| Providers[arXiv and Semantic Scholar]
    API -->|PDFs and indexed passages| Chroma[(ChromaDB in app_data volume)]
    API -->|Runs and metrics| MLflow[MLflow server at port 5000]
    MLflow --> Tracking[(mlflow_data volume)]
~~~

## Services and responsibilities

| Component | Responsibility | Local address or location |
| --- | --- | --- |
| React frontend | Provides the user interface, PDF upload, paper search, task controls, and live progress | http://localhost:5173 |
| FastAPI | Validates requests and PDFs, serves the API, runs agent tasks, streams results, and logs MLflow runs | http://localhost:8000; interactive docs at /docs |
| LangGraph agent | Selects tools and coordinates answer, summarize, search, compare, and literature-review workflows | Runs inside the API container |
| ChromaDB | Stores embedded paper passages and metadata used by RAG | API container at /app/data/chroma |
| Sentence Transformers | Converts paper passages and queries into vectors | Model: sentence-transformers/all-MiniLM-L6-v2 |
| Gemini | Synthesizes an answer from retrieved passages | External API; credentials stay on the backend |
| arXiv and Semantic Scholar | Provide paper metadata and supported open-access PDF sources | External APIs |
| MLflow | Records research runs, parameters, evidence counts, status, and citation checks | http://localhost:5000 |

ChromaDB is embedded in the API process; it is not another Compose service. The MLflow service is separate because it provides an experiment store and dashboard.

## Research request lifecycle

1. A user submits a question or task in the browser.
2. The React app sends it to FastAPI and displays streamed workflow updates.
3. The LangGraph workflow determines the requested task mode and selects available tools.
4. For evidence-based modes, the agent retrieves matching passages from the indexed ChromaDB collection.
5. FastAPI passes the user request and retrieved passages to Gemini for a grounded synthesis.
6. The backend checks paper and page citations against retrieved evidence.
7. The answer, citations, evidence, status, and any warnings are streamed to the browser.
8. The API sends run parameters and metrics to MLflow.

If the available evidence is weak or citations cannot be verified, the app displays a caution. A valid API health response does not prove that Gemini credentials work or that the paper library has content.

## Paper indexing lifecycle

~~~mermaid
flowchart TD
    Input[PDF upload or open-access import] --> Validate[Validate file and source]
    Validate --> Extract[PyMuPDF extracts page text]
    Extract --> Clean[Clean text and split into chunks]
    Clean --> Embed[MiniLM creates embeddings]
    Embed --> Store[ChromaDB stores chunks and metadata]
~~~

Uploaded PDFs are checked for a valid PDF signature and size. PyMuPDF extracts text page by page so the source page number can be retained. The text is split into chunks of up to 1,000 characters with 150 characters of overlap. Sentence Transformers creates an embedding for each chunk. The ChromaDB collection is named research_papers and stores passage text, vectors, paper identifiers, titles, and page metadata.

The starter seed indexes ten open-access papers: the two proposal papers plus eight related papers on RAG, research agents, and scientific NLP. It skips arXiv identifiers already in the library and can be rerun after a partial seed.

## Search and retrieval modes

- **Search:** queries arXiv and Semantic Scholar for paper metadata. Search results alone are not indexed evidence.
- **Answer and summarize:** use the existing ChromaDB library and do not automatically search for and download papers.
- **Compare and literature review:** inspect the library and may search for and add open-access sources when more evidence is needed. A comparison needs evidence from at least two distinct papers; a literature review needs at least three.
- **Add to library:** downloads and indexes a supported open-access PDF or accepts a user-uploaded PDF.

Semantic Scholar may rate-limit unauthenticated requests. When one provider is unavailable, the app may still use another provider or the existing library, with an appropriate warning.

## Persistent data

| Data | Container path | Docker Compose volume |
| --- | --- | --- |
| ChromaDB, uploaded PDFs, embedding cache | /app/data | app_data |
| MLflow database and artifacts | /app/mlruns | mlflow_data |

Compose named volumes are managed by Docker outside the container filesystem. They survive normal container stops and rebuilds. Avoid docker compose down -v unless deleting the stored paper and tracking data is intentional.

It is expected that ChromaDB files may not appear in the repository folder: in Docker Compose they are stored in the app_data volume and mounted inside the API container.

## Docker and Compose

Docker Desktop runs the Docker Engine. VS Code is not directly connected to Docker; its terminal runs the Docker CLI. The CLI sends docker compose commands to the Engine, and the Engine reads docker-compose.yml to build and start the services.

The local Compose setup runs three containers on the same computer:

- API container: built from backend/Dockerfile.
- Frontend container: built from frontend/Dockerfile.
- MLflow container: built from backend/Dockerfile.mlflow.

The containers use ports 5173, 8000, and 5000 on the host. Inside the Compose network, services can use names such as mlflow:5000 to reach one another. The containers are isolated processes, not separate cloud servers.

docker compose up -d starts built images and returns the terminal prompt. Add --build when code, dependencies, or a Dockerfile changed and the image needs to be rebuilt.

## MLflow tracking

Each research task creates an MLflow run. Depending on the workflow result, the API logs task mode, model and embedding settings, chunk size and overlap, workflow plan, evidence and paper counts, tool calls, response status, and citation checks.

The separate MLflow service owns its database and artifact directory. The API sends tracking requests to http://mlflow:5000. MLflow helps inspect how the system ran; it does not guarantee that a generated answer is factually complete.

The retrieval evaluation script uses a 16-query golden set and reports passage Recall@5, paper Hit@5, and MRR. This is a small smoke evaluation, not a broad answer-accuracy benchmark.

## Configuration and credentials

Local variables are read from the root .env file. Start with .env.example and set GEMINI_API_KEY for generated answers. Keep .env private and do not put credentials in frontend variables or public source files.

APP_ACCESS_PASSWORD is optional for a private local workspace. Public demo mode requires a separate access password of at least 24 characters. The optional SEMANTIC_SCHOLAR_API_KEY can improve provider request limits.

## Run and stop

From PowerShell at the repository root:

~~~powershell
docker compose up -d
docker compose ps
~~~

Open the frontend at http://localhost:5173, API docs at http://localhost:8000/docs, and MLflow at http://localhost:5000.

To stop and later restart while retaining volumes:

~~~powershell
docker compose stop
docker compose up -d
~~~

The seed command and paper-count check are:

~~~powershell
docker compose exec api python -u scripts/seed_proposal_papers.py
docker compose exec api python -c "from app.rag import list_indexed_papers; print('Papers:', len(list_indexed_papers()))"
~~~

If seeding exits with code 137, the process was likely killed by memory pressure. Temporarily stopping MLflow may free memory:

~~~powershell
docker compose stop mlflow
docker compose exec api python -u scripts/seed_proposal_papers.py
docker compose start mlflow
~~~

## Repository map

~~~text
frontend/                              React/Vite interface
backend/app/main.py                    FastAPI routes, upload, streaming, MLflow logging
backend/app/agent.py                   Agent workflow, tools, task modes, evidence checks
backend/app/rag.py                     PDF extraction, chunking, embeddings, ChromaDB retrieval
backend/app/papers.py                  arXiv and Semantic Scholar search
backend/app/llm.py                     Gemini calls and retry handling
backend/scripts/seed_proposal_papers.py Starter paper indexing
backend/evaluation/                    Retrieval golden set and evaluation
docker-compose.yml                     Local services, ports, health checks, and volumes
Dockerfile                             Single-container Hugging Face Docker Space build
docs/                                  Public guides for architecture, development, demo, and deployment
~~~

The root Dockerfile packages the frontend and API together for a Hugging Face Docker Space. Local Docker Compose keeps the frontend, API, and MLflow dashboard in separate containers. Hosted deployment needs the required account plan, private secrets, and persistent storage configured separately. See [Deployment Guide](deployment.md).

## Limitations

- Answers depend on the indexed papers and may be incomplete or incorrect. Review retrieved passages and cited pages before relying on claims.
- The starter library is a useful demonstration corpus, not comprehensive coverage of every research field.
- Search and generation depend on internet access, valid provider credentials, provider availability, and local machine resources.
- Hosted storage must be configured separately if uploaded papers should survive hosted container restarts.
