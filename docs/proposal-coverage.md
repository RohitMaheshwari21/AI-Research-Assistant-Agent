# Proposal coverage check

Project title in the submitted proposal: **AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review**. The PDF is treated as a feature specification; its assignment and milestone text is not treated as a request to submit work to the instructor or to create an account on the owner's behalf.

## Implemented in the project

| Proposal requirement | Implementation |
| --- | --- |
| Hybrid agent plus RAG architecture | A LangGraph workflow coordinates paper search, indexing, retrieval, and response generation. ChromaDB supplies the persistent RAG library. |
| arXiv and Semantic Scholar search | Both providers are called with bounded retries. Results are deduplicated; provider errors are surfaced as warnings when the other source can still respond. |
| PDF uploads and open-access downloads | The API parses uploaded PDFs. Search results from supported arXiv and Semantic Scholar PDF hosts have an **Add to library** action. Redirects are checked against the supported hosts and downloads are size-limited. |
| Page-aware extraction and cleaning | PyMuPDF extracts text page by page. Repeated headers, footers, page numbers, and extra whitespace are cleaned; page numbers and paper metadata stay with each passage. |
| Recursive 1,000-character chunks with 150-character overlap | `langchain-text-splitters` provides a recursive character splitter with the proposal's size and overlap. A local fallback keeps unit checks usable before that dependency is installed. |
| all-MiniLM-L6-v2 embeddings and persistent ChromaDB | Chunks and metadata are embedded and stored by paper ID in persistent ChromaDB; the query uses the same embedding model and cosine similarity. |
| Top-five retrieval, evidence-only answers, citations | Retrieval is capped at five passages. The response prompt requires page citations and limits claims to the retrieved text. Page citations are checked against retrieved paper/page pairs; missing citations, unmatched citations, and weak nearest matches receive a visible caution and are logged to MLflow. References are formatted with paper metadata in an IEEE-style list. |
| Add, update, avoid duplicate papers | Re-indexing replaces chunks for the paper ID. arXiv versions and matching titles are deduplicated in the library/import flow. |
| Search, answer, summarize, compare, literature review | All five modes are available through the UI/API. Compare and literature review draw evidence across multiple papers and return structured responses. |
| Live React progress and FastAPI service | The React app streams the workflow log from FastAPI. The interface now uses the proposal title, a readable first-use guide, example requests, a live API status, and a visible paper library on mobile and desktop. |
| Public demo credential handling | The optional API access code protects paper, import, upload, and task endpoints. Public-demo Docker startup requires this value; the browser keeps it only in the current tab session. |
| Gemini, retry/fallback, error handling | Gemini is the configured provider. Transient generation/search failures get bounded retries; unavailable generation returns the retrieved passages rather than fabricating a synthesis. OpenAI was listed as an alternative, not the proposal's selected provider. |
| MLflow experiment and evaluation tracking | Agent runs log selected mode, model, embedding/chunk settings, response status, paper/evidence counts, plan/tool-call counts, citation checks, and prompt template version. The retrieval golden-set script logs passage Recall@5, paper Hit@5, and MRR. |
| Docker Compose packaging | Compose defines the API, frontend, MLflow server, health check, and persistent volumes. The API image includes the proposal-paper seeding and retrieval-evaluation scripts so a fresh Docker installation can run both workflows. |

## Verification and remaining limits

- The automated Python unit/API suite passes: **33 passed**. It includes mocked Gemini/tool calls, API authentication and upload cases, PDF fixtures, metadata and duplicate-update behavior, citation checks, retrieval metrics, starter-seed retry behavior, and multi-paper evidence safeguards. These tests do not prove factual correctness of every generated answer; the proposal's manual citation review remains part of the final demonstration.
- The frontend production build passes with Vite, and Docker Compose configuration validates. On the expanded local starter corpus, the 16-query retrieval golden set recorded **Passage Recall@5 = 1.000, Paper Hit@5 = 1.000, and MRR = 0.631**. This is a small smoke benchmark, not a broad accuracy guarantee.
- The expanded local library retained 12 papers and 1,188 passages after API container recreation. The 16-query evaluation on this library recorded passage Recall@5 of 0.9375, paper Hit@5 of 1.000 and MRR of 0.621. GraphRAG was retrieved but the expected phrase was absent. These metrics measure retrieval, not answer accuracy.
- Live checks covered PDF upload, arXiv import and duplicate detection, answers, summaries, comparison and MLflow logging. A review of original RAG, Self-RAG and GraphRAG on the updated API produced one plan and 15 matching page citations. Page matching alone does not establish that the source supports every claim.
- MLflow runs as a separate Compose service with one HTTP worker. The API sends tracking requests to that service over HTTP; MLflow owns its SQLite database and persistent volume.
- Docker Space deployment files are prepared, but the public demo is not published. Hugging Face currently lists CPU Basic at $0/hour, while Docker Space creation requires a paid personal PRO plan (or eligible Team/Enterprise plan). The owner must confirm account eligibility, create the Space, and add its secrets. Persistent hosted storage must also be enabled if uploaded papers should survive rebuilds. A real public deployment must be smoke-tested after account configuration.
- Semantic Scholar may rate-limit unauthenticated requests. arXiv can still return results when that provider is unavailable.
