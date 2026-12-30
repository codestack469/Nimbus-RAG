"""Application dependency container and async background job registry."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import Settings, get_settings
from app.connectors.base import DocumentConnector
from app.connectors.gdrive import GoogleDriveConnector
from app.embedding.embedder import Embedder
from app.models import SyncResponse
from app.rag.llm import LLMClient
from app.rag.pipeline import RAGPipeline, SyncEngine
from app.search.opensearch_store import OpenSearchStore
from app.search.sync_state import SyncStateStore


@dataclass
class AppContainer:
    settings: Settings
    state: SyncStateStore
    embedder: Embedder
    store: OpenSearchStore
    llm: LLMClient
    connector: DocumentConnector
    sync_engine: SyncEngine
    rag: RAGPipeline
    jobs: dict[str, SyncResponse] = field(default_factory=dict)


def build_container(
    settings: Settings | None = None,
    *,
    connector: DocumentConnector | None = None,
    store: OpenSearchStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
) -> AppContainer:
    cfg = settings or get_settings()
    state = SyncStateStore(cfg.sync_db_path)
    emb = embedder or Embedder(cfg)
    vec_store = store or OpenSearchStore(cfg)
    llm_client = llm or LLMClient(cfg)
    drive_conn = connector or GoogleDriveConnector(cfg)

    sync_engine = SyncEngine(
        settings=cfg,
        connector=drive_conn,
        embedder=emb,
        store=vec_store,
        state=state,
    )
    rag = RAGPipeline(
        settings=cfg,
        embedder=emb,
        store=vec_store,
        llm=llm_client,
        state=state,
    )
    return AppContainer(
        settings=cfg,
        state=state,
        embedder=emb,
        store=vec_store,
        llm=llm_client,
        connector=drive_conn,
        sync_engine=sync_engine,
        rag=rag,
    )
