"""FastAPI application exposing Google Drive sync, document status, and RAG Q&A."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.deps import AppContainer, build_container
from app.connectors.base import ConnectorError
from app.embedding.embedder import EmbeddingError
from app.models import AskRequest, AskResponse, DocumentRecord, SyncRequest, SyncResponse
from app.rag.llm import LLMError
from app.search.opensearch_store import VectorStoreError


def create_app(container: AppContainer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "container") or application.state.container is None:
            application.state.container = build_container()
        yield

    application = FastAPI(
        title="Nimbus RAG - Google Drive AI Assistant",
        description="Syncs Google Drive PDFs/Docs/TXTs into OpenSearch and answers grounded questions.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.container = container
    application.mount("/static", StaticFiles(directory="static"), name="static")

    def get_container() -> AppContainer:
        if application.state.container is None:
            application.state.container = build_container()
        return application.state.container

    @application.get("/", include_in_schema=False)
    def home():
        return FileResponse("static/index.html")

    @application.get("/health")
    def health():
        c = get_container()
        os_status = c.store.health_check()
        return {
            "status": "ok" if os_status.get("reachable") else "degraded",
            "opensearch": os_status,
            "embedding_provider": c.settings.embedding_provider,
            "embedding_model": c.embedder.model_name,
            "embedding_dimension": c.embedder.dimension,
            "llm_provider": c.settings.llm_provider,
            "llm_model": c.llm.model_name,
            "index_epoch": c.state.get_index_epoch(),
        }

    async def _run_sync_job(c: AppContainer, req: SyncRequest, job_id: str) -> None:
        c.jobs[job_id] = SyncResponse(status="running", job_id=job_id)
        try:
            res = await c.sync_engine.sync_drive(req, job_id=job_id)
            c.jobs[job_id] = res
        except Exception as exc:
            c.jobs[job_id] = SyncResponse(status="failed", job_id=job_id, error=str(exc))

    @application.post("/sync-drive", response_model=SyncResponse)
    async def sync_drive(
        body: SyncRequest | None = Body(default=None),
        async_mode: bool = Query(default=False, description="Run sync asynchronously and return 202"),
    ):
        c = get_container()
        req = body or SyncRequest()
        if async_mode:
            req = req.model_copy(update={"async_mode": True})

        if req.async_mode:
            job_id = uuid.uuid4().hex[:12]
            queued = SyncResponse(status="queued", job_id=job_id)
            c.jobs[job_id] = queued
            asyncio.create_task(_run_sync_job(c, req, job_id))
            return JSONResponse(status_code=202, content=queued.model_dump())

        try:
            return await c.sync_engine.sync_drive(req)
        except ConnectorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (VectorStoreError, EmbeddingError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.get("/sync-status/{job_id}", response_model=SyncResponse)
    def sync_status(job_id: str):
        c = get_container()
        job = c.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown job_id '{job_id}'")
        return job

    @application.get("/documents", response_model=list[DocumentRecord])
    def list_documents(include_deleted: bool = False):
        c = get_container()
        return [
            DocumentRecord(**d)
            for d in c.state.get_all_documents(include_deleted=include_deleted)
        ]

    @application.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest):
        c = get_container()
        try:
            return await c.rag.ask(body)
        except (VectorStoreError, EmbeddingError, LLMError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/cache/clear")
    def clear_cache():
        c = get_container()
        c.rag.clear_caches()
        return {"cleared": True}

    return application


app = create_app()
