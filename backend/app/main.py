import asyncio
import base64
import hmac
import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent import run_agent
from .config import get_settings
from .rag import canonical_arxiv_id, index_pdf, list_indexed_papers
from .schemas import PaperImportRequest, TaskRequest, UploadResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research-assistant")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.public_demo and len(settings.app_access_password) < 24:
        raise RuntimeError("Set APP_ACCESS_PASSWORD to a private code of at least 24 characters before starting the public demo")
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    yield


@lru_cache(maxsize=1)
def _tracking_client():
    # MLflow is only needed when a research task is run. Keep health checks and
    # first page loads fast on machines where the ML dependencies start slowly.
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("ai-research-assistant")
    return mlflow


app = FastAPI(title="AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review",
              version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[settings.frontend_origin], allow_methods=["*"],
                   allow_headers=["*"], allow_credentials=False)


def require_access(authorization: str | None = Header(default=None)) -> None:
    if not settings.app_access_password:
        return
    expected = "Basic " + base64.b64encode(
        f"researcher:{settings.app_access_password}".encode("utf-8")
    ).decode("ascii")
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(401, "Enter the research workspace access code.",
                            headers={"WWW-Authenticate": "Basic"})


@app.get("/health")
async def health():
    return {"status": "ok", "service": "research-assistant-api"}


@app.get("/api/papers", dependencies=[Depends(require_access)])
async def papers():
    return {"papers": await asyncio.to_thread(list_indexed_papers)}


@app.post("/api/papers/upload", response_model=UploadResult, dependencies=[Depends(require_access)])
async def upload_paper(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(400, "Please upload a PDF file.")
    raw = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"PDF exceeds the {settings.max_upload_mb} MB limit.")
    if not raw.startswith(b"%PDF"):
        raise HTTPException(400, "The uploaded file is not a valid PDF.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename).name)[:120]
    dest = settings.upload_path / f"{uuid.uuid4().hex[:10]}_{safe_name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    try:
        # Let the PDF parser use embedded title/author/date/arXiv metadata before
        # falling back to the uploaded filename.
        info = await asyncio.to_thread(index_pdf, dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        logger.exception("PDF indexing failed")
        raise HTTPException(422, f"Could not index this PDF: {str(exc)[:180]}") from exc
    return UploadResult(filename=safe_name, **info)


@app.post("/api/papers/import", dependencies=[Depends(require_access)])
async def import_open_access_paper(request: PaperImportRequest):
    parsed = urlparse(request.pdf_url)
    allowed_hosts = {"arxiv.org", "export.arxiv.org", "pdfs.semanticscholar.org"}
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in allowed_hosts:
        raise HTTPException(400, "Only open-access PDFs from arXiv or Semantic Scholar can be added.")

    rows = await asyncio.to_thread(list_indexed_papers)
    canonical_id = canonical_arxiv_id(request.arxiv_id)
    normalized_title = re.sub(r"[^a-z0-9]+", " ", request.title.casefold()).strip()
    for row in rows:
        row_title = re.sub(r"[^a-z0-9]+", " ", (row.get("title") or "").casefold()).strip()
        if (request.paper_id == row.get("paper_id") or
                (canonical_id and canonical_id == canonical_arxiv_id(row.get("arxiv_id"))) or
                (normalized_title and normalized_title == row_title)):
            return {**row, "already_indexed": True}

    url = request.pdf_url
    content = bytearray()
    dest = None
    try:
        async with httpx.AsyncClient(timeout=35, follow_redirects=False) as client:
            for _ in range(4):
                async with client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("location", ""))
                        redirected = urlparse(url)
                        if redirected.scheme != "https" or (redirected.hostname or "").lower() not in allowed_hosts:
                            raise ValueError("The download link redirected outside supported research sources")
                        continue
                    response.raise_for_status()
                    async for part in response.aiter_bytes():
                        content.extend(part)
                        if len(content) > settings.max_upload_mb * 1024 * 1024:
                            raise ValueError(f"PDF exceeds the {settings.max_upload_mb} MB limit")
                    break
            else:
                raise ValueError("The PDF source redirected too many times")
        if not content.startswith(b"%PDF"):
            raise ValueError("The selected source did not return a valid PDF")
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", request.paper_id)[:120]
        filename = f"{safe_id or uuid.uuid4().hex}.pdf"
        dest = settings.upload_path / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        info = await asyncio.to_thread(index_pdf, dest, request.title, request.paper_id,
                                       request.authors, request.year, request.arxiv_id)
        return {"filename": filename, **info, "already_indexed": False}
    except Exception as exc:
        if dest:
            dest.unlink(missing_ok=True)
        logger.warning("Open-access paper import failed for %s: %s", request.paper_id, exc)
        raise HTTPException(422, f"Could not add this paper: {str(exc)[:180]}") from exc


@app.post("/api/tasks/stream", dependencies=[Depends(require_access)])
async def stream_task(request: TaskRequest):
    async def events():
        run_id = uuid.uuid4().hex
        queue: asyncio.Queue = asyncio.Queue()

        async def report(step: str, message: str):
            await queue.put({"type": "step", "step": step, "message": message})

        mlflow = _tracking_client()
        with mlflow.start_run(run_name=f"{request.mode}-{run_id[:8]}"):
            mlflow.log_param("mode", request.mode)
            mlflow.log_param("task_chars", len(request.task))
            mlflow.log_param("llm_provider", "google-gemini")
            mlflow.log_param("llm_model", settings.gemini_model)
            mlflow.log_param("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
            mlflow.log_param("chunk_size", 1000)
            mlflow.log_param("chunk_overlap", 150)
            mlflow.log_param("prompt_template", "academic-cited-answer-v1")
            try:
                agent_task = asyncio.create_task(run_agent(request.task, request.mode, on_step=report))
                while not agent_task.done():
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.2)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        continue
                while not queue.empty():
                    event = queue.get_nowait()
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                result = await agent_task
                mlflow.log_param("resolved_mode", result.get("mode", "unknown"))
                mlflow.log_param("agent_plan", " -> ".join(result.get("plan", []))[:500])
                mlflow.log_metric("evidence_count", len(result.get("evidence", [])))
                mlflow.log_metric("paper_count", len(result.get("papers", [])))
                mlflow.log_metric("tool_calls", result.get("tool_calls", 0))
                mlflow.log_param("status", result.get("status", "unknown"))
                citation_check = result.get("citation_check")
                if citation_check is not None:
                    mlflow.log_metric("citations_valid", int(citation_check.get("valid", False)))
                    mlflow.log_metric("citations_found", citation_check.get("citations_found", 0))
                for error in result.get("errors", []):
                    yield f"data: {json.dumps({'type':'warning','message':error})}\n\n"
                payload = {"type": "result", **result}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            except Exception as exc:
                logger.exception("Agent run failed")
                yield f"data: {json.dumps({'type':'error','message':str(exc)[:240]})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


frontend_dist = Path(__file__).resolve().parents[1] / "frontend_dist"
if frontend_dist.is_dir() and (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
