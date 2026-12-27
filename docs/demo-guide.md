# Final project demo checklist

## Start the application

1. Start Docker Desktop and open PowerShell in the project folder.
2. Check `.env` has your Gemini API key. Keep the key in this file; do not paste it into the UI or share it in screenshots.
3. Start the services:

   ```powershell
   docker compose up --build
   ```

4. Wait until the API, frontend, and MLflow services report healthy. Open:
   - Web app: <http://localhost:5173>
   - API docs: <http://localhost:8000/docs>
   - MLflow: <http://localhost:5000>

The first build downloads model and Python packages; the first PDF indexing request also downloads the embedding model. Keep the terminal open while demonstrating.

## Load the starter library

On a fresh install, open a second PowerShell window at the project root and seed the ten-paper starter library once. It includes both papers named in the proposal plus foundational RAG, agent, and scientific NLP papers:

```powershell
docker compose exec api python scripts/seed_proposal_papers.py
```

The script skips papers that are already in the library, so it is safe to rerun. The PDFs and Chroma index persist in the Compose `app_data` volume.

## Walk through the features

1. **Upload and index:** choose **Add PDF** and select a research PDF. Confirm the title appears in the paper library.
2. **Ask a cited question:** enter “What are the two sublayers in each Transformer encoder layer?” The response should include page citations. Open **Retrieved sources** and compare the cited passages with the answer.
3. **Search:** choose **Search papers** and enter “recent papers on retrieval augmented generation evaluation”. Check the result list and add a supported open-access paper to the library.
4. **Summarize:** choose **Summarize papers** and ask for the methods, results, and limitations in the library.
5. **Compare:** choose **Compare papers** and ask “Find three recent open-access papers on RAG evaluation and compare their methods, data, results, and limitations.” The agent should show its plan and live search/index/retrieval steps.
6. **Literature review:** choose **Literature review** and ask for a short review on LLM research agents. Verify that each substantive claim has citations.
7. **Inspect the API:** in `/docs`, try `GET /health` and `GET /api/papers`. Use the browser app for uploads and streamed tasks.
8. **Inspect tracking:** in MLflow, open the `ai-research-assistant` experiment and review run parameters, tool calls, evidence counts, status, and citation checks. Run the golden evaluation from another PowerShell window:

   ```powershell
   docker compose exec api python evaluation/evaluate_retrieval.py
   ```

   Then open `ai-research-assistant-evaluation` in MLflow and inspect passage Recall@5, Paper Hit@5, and MRR.

Gemini generation and public paper search require outbound network access. If those providers are unavailable, the UI should display a warning and retain any retrieved evidence it can provide.

## Stop after the demo

Press **Ctrl+C** in the Compose terminal. This stops the services and keeps the persistent paper and MLflow volumes. Avoid `docker compose down -v` unless you intentionally want to erase the local database and uploaded papers.

## Public deployment

The root `Dockerfile` is prepared for the proposal's Docker Space deployment. Follow [deployment.md](deployment.md) to create the Space and add `GEMINI_API_KEY` and a separate `APP_ACCESS_PASSWORD` as private secrets. The project owner must complete account sign-in and secret entry; never send those values in chat.

## Live execution evidence

The local app answered an encoder question from *Attention Is All You Need*. Open the [agent steps](screenshots/trace.png), [cited answer](screenshots/answer.png) and [invalid PDF response](screenshots/invalid.png).

To exercise retrieval and agent tools, seed the library and add arXiv papers 1810.04805 and 2506.22486. With the local API running on port 8000, run `python -X utf8 backend/scripts/check_hybrid.py` from the repository root. This sends 21 live requests including negative tests and external searches. Gemini usage counts against the configured account. Review the JSON events in local-test-results privately. The script skips existing records. Use an empty output directory for a fresh run. Only use a non-sensitive test library.
