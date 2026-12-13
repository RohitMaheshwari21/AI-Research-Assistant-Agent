# Local development

## Requirements

- Python 3.11 or newer
- Node.js 20 or newer
- A Gemini API key for generated summaries and synthesis (optional for the evidence-only fallback)

## Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

Set project environment variables in the root `.env` file. `CHROMA_PATH`, `UPLOAD_DIR`, and `MLFLOW_TRACKING_URI` are relative to the backend process in local mode; use absolute paths if needed.
`HF_HUB_OFFLINE` defaults to `false` so the embedding model can download on the first indexing request. Set it to `true` only after the model is cached locally.

## Frontend

```powershell
cd frontend
npm install
npm run dev
```

The dev UI is at `http://localhost:5173`; the API is at `http://localhost:8000`. Vite uses `VITE_API_BASE` if the API is hosted elsewhere. `npm run dev` binds to localhost for local use; the Docker image binds to all interfaces inside its container.

## MLflow UI

From the backend folder, run ` .\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///./mlflow.db --default-artifact-root file:./mlruns --host 127.0.0.1 --port 5000`. Open `http://localhost:5000` to inspect runs and evaluation metrics.

## API sketch

- `GET /health` — readiness check
- `GET /api/papers` — papers currently indexed in ChromaDB
- `POST /api/papers/upload` — multipart PDF upload and indexing
- `POST /api/papers/import` — safely download and index an open-access result from arXiv or Semantic Scholar
- `POST /api/tasks/stream` — JSON `{ "task": "...", "mode": "auto" }`, streamed as Server-Sent Events

## Evaluation

`backend/evaluation/golden_queries.jsonl` contains evidence queries for the two starter papers named by the proposal. Index both PDFs, then run `python evaluation/evaluate_retrieval.py` from the backend folder while the configured MLflow tracking service is available. The script reports passage Recall@5, paper Hit@5, and MRR, then logs all three metrics to MLflow. It is a small smoke evaluation; add more question/passage pairs before reporting broader research results.

Use `python scripts/seed_proposal_papers.py` from the backend folder to download and index the two proposal papers from arXiv. The script skips papers already in the library.

Supported task modes: `auto`, `answer`, `search`, `summarize`, `compare`, and `literature_review`.
