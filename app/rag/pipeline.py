"""End-to-end async Drive sync engine and grounded RAG query pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

from app.config import Settings
from app.connectors.base import ConnectorError, DocumentConnector, RemoteFile
from app.embedding.embedder import Embedder, EmbeddingError
from app.models import (
    AskFilters,
    AskRequest,
    AskResponse,
    Citation,
    SyncFileReport,
    SyncRequest,
    SyncResponse,
)
from app.processing.chunker import _infer_access_level, _infer_is_archived, chunk_document
from app.processing.extractor import ExtractionError, UnsupportedFileError, extract_document, is_supported_file
from app.rag.cache import TTLCache
from app.rag.llm import REFUSAL_PHRASE, LLMClient
from app.search.opensearch_store import OpenSearchStore, VectorStoreError
from app.search.sync_state import SyncStateStore


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "document"


class SyncEngine:
    """Orchestrates full and incremental Google Drive -> OpenSearch ingestion."""

    def __init__(
        self,
        *,
        settings: Settings,
        connector: DocumentConnector,
        embedder: Embedder,
        store: OpenSearchStore,
        state: SyncStateStore,
    ):
        self.settings = settings
        self.connector = connector
        self.embedder = embedder
        self.store = store
        self.state = state

    def _save_raw_locally(self, remote: RemoteFile, raw_bytes: bytes) -> None:
        os.makedirs(self.settings.raw_files_dir, exist_ok=True)
        path = os.path.join(
            self.settings.raw_files_dir,
            f"{remote.doc_id}_{_safe_filename(remote.file_name)}",
        )
        with open(path, "wb") as f:
            f.write(raw_bytes)

    def _needs_reindex(self, remote: RemoteFile, existing: dict[str, Any] | None, force_full: bool) -> bool:
        if force_full or existing is None:
            return True
        if existing.get("retry_pending"):
            return True
        if existing.get("status") != "indexed":
            # Re-attempt skipped/non-retryable failed files only if modified or forced
            return (
                existing.get("modified_time") != remote.modified_time
                or existing.get("md5_checksum") != remote.md5_checksum
                or existing.get("version") != remote.version
            )
        return (
            existing.get("md5_checksum") != remote.md5_checksum
            or existing.get("modified_time") != remote.modified_time
            or existing.get("version") != remote.version
        )

    def _needs_rename_or_move(self, remote: RemoteFile, existing: dict[str, Any] | None) -> bool:
        if existing is None or existing.get("status") != "indexed":
            return False
        return (
            existing.get("file_name") != remote.file_name
            or existing.get("folder_path") != remote.folder_path
        )

    async def _process_remote_file(
        self,
        remote: RemoteFile,
        existing: dict[str, Any] | None,
        force_full: bool,
        semaphore: asyncio.Semaphore,
    ) -> SyncFileReport:
        async with semaphore:
            if remote.trashed:
                if existing and existing.get("status") != "deleted":
                    await self.store.adelete_by_doc_id(remote.doc_id)
                    self.state.mark_deleted(remote.doc_id)
                    return SyncFileReport(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path or existing.get("folder_path", ""),
                        action="deleted",
                    )
                return SyncFileReport(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    action="unchanged",
                )

            if not self._needs_reindex(remote, existing, force_full):
                if self._needs_rename_or_move(remote, existing):
                    top_folder = (remote.folder_path or "root").split("/")[0]
                    await self.store.aupdate_document_metadata(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        top_folder=top_folder,
                        access_level=_infer_access_level(remote.folder_path),
                        is_archived=_infer_is_archived(remote.folder_path, remote.file_name),
                        modified_time=remote.modified_time,
                        version=remote.version,
                    )
                    self.state.upsert_document(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        mime_type=remote.mime_type,
                        source=remote.source,
                        modified_time=remote.modified_time,
                        md5_checksum=remote.md5_checksum,
                        version=remote.version,
                        status="indexed",
                        chunk_count=int(existing.get("chunk_count", 0)),
                    )
                    return SyncFileReport(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        action="renamed",
                        chunks=int(existing.get("chunk_count", 0)),
                    )

                if existing and existing.get("status") in {"skipped", "failed"}:
                    return SyncFileReport(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        action=existing["status"],
                        reason=existing.get("error_reason"),
                    )

                return SyncFileReport(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    action="unchanged",
                    chunks=int((existing or {}).get("chunk_count", 0)),
                )

            # Quick MIME check for non-Google-Workspace files before downloading large binaries
            if not remote.mime_type.startswith("application/vnd.google-apps.") and not is_supported_file(
                remote.file_name, remote.mime_type
            ):
                reason = f"Unsupported file type '{remote.mime_type}'"
                self.state.upsert_document(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    mime_type=remote.mime_type,
                    source=remote.source,
                    modified_time=remote.modified_time,
                    md5_checksum=remote.md5_checksum,
                    version=remote.version,
                    status="skipped",
                    chunk_count=0,
                    error_reason=reason,
                )
                return SyncFileReport(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    action="skipped",
                    reason=reason,
                )

            try:
                raw_bytes, effective_mime = await asyncio.to_thread(self.connector.download_file, remote)
                await asyncio.to_thread(self._save_raw_locally, remote, raw_bytes)
                extracted = await asyncio.to_thread(
                    extract_document,
                    raw_bytes,
                    remote.file_name,
                    effective_mime,
                    self.settings.enable_ocr,
                )
                chunks = chunk_document(
                    extracted,
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    mime_type=remote.mime_type,
                    source=remote.source,
                    modified_time=remote.modified_time,
                    version=remote.version,
                    target_words=self.settings.chunk_target_words,
                    overlap_words=self.settings.chunk_overlap_words,
                )
                if not chunks:
                    reason = "No text chunks produced after extraction"
                    # Preserve previously indexed chunks if an update yields empty chunks
                    if existing and int(existing.get("chunk_count", 0)) > 0:
                        self.state.record_failure(
                            doc_id=remote.doc_id,
                            file_name=remote.file_name,
                            folder_path=remote.folder_path,
                            mime_type=remote.mime_type,
                            source=remote.source,
                            error_reason=reason,
                            retry_pending=True,
                        )
                        return SyncFileReport(
                            doc_id=remote.doc_id,
                            file_name=remote.file_name,
                            folder_path=remote.folder_path,
                            action="failed",
                            chunks=int(existing.get("chunk_count", 0)),
                            reason=reason,
                        )
                    self.state.upsert_document(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        mime_type=remote.mime_type,
                        source=remote.source,
                        modified_time=remote.modified_time,
                        md5_checksum=remote.md5_checksum,
                        version=remote.version,
                        status="skipped",
                        chunk_count=0,
                        error_reason=reason,
                        retry_pending=False,
                    )
                    return SyncFileReport(
                        doc_id=remote.doc_id,
                        file_name=remote.file_name,
                        folder_path=remote.folder_path,
                        action="skipped",
                        reason=reason,
                    )

                embeddings = await self.embedder.aembed_documents([c["chunk_text"] for c in chunks])
                indexed_count = await self.store.aupsert_document_chunks(remote.doc_id, chunks, embeddings)
            except UnsupportedFileError as exc:
                reason = str(exc)
                self.state.upsert_document(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    mime_type=remote.mime_type,
                    source=remote.source,
                    modified_time=remote.modified_time,
                    md5_checksum=remote.md5_checksum,
                    version=remote.version,
                    status="skipped",
                    chunk_count=0,
                    error_reason=reason,
                    retry_pending=False,
                )
                return SyncFileReport(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    action="skipped",
                    reason=reason,
                )
            except (ExtractionError, ConnectorError, EmbeddingError, VectorStoreError, OSError) as exc:
                reason = str(exc) or type(exc).__name__
                logger.warning(
                    "File processing failed for '%s' (%s); preserving prior indexed state if any: %s",
                    remote.file_name,
                    remote.doc_id,
                    reason,
                )
                # CRITICAL: never delete existing indexed chunks on temporary download, extraction,
                # embedding, or store errors, and do not overwrite last indexed checksum/version/timestamp.
                has_prior_chunks = bool(existing and int(existing.get("chunk_count", 0)) > 0)
                should_retry = has_prior_chunks or not isinstance(exc, ExtractionError)
                self.state.record_failure(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    mime_type=remote.mime_type,
                    source=remote.source,
                    error_reason=reason,
                    retry_pending=should_retry,
                )
                return SyncFileReport(
                    doc_id=remote.doc_id,
                    file_name=remote.file_name,
                    folder_path=remote.folder_path,
                    action="failed",
                    chunks=int(existing.get("chunk_count", 0)) if has_prior_chunks else 0,
                    reason=reason,
                )

            is_update = existing is not None and (
                existing.get("status") != "deleted" or int(existing.get("chunk_count", 0)) > 0
            )
            self.state.upsert_document(
                doc_id=remote.doc_id,
                file_name=remote.file_name,
                folder_path=remote.folder_path,
                mime_type=remote.mime_type,
                source=remote.source,
                modified_time=remote.modified_time,
                md5_checksum=remote.md5_checksum,
                version=remote.version,
                status="indexed",
                chunk_count=indexed_count,
                error_reason=None,
                retry_pending=False,
            )
            return SyncFileReport(
                doc_id=remote.doc_id,
                file_name=remote.file_name,
                folder_path=remote.folder_path,
                action="updated" if is_update and int((existing or {}).get("chunk_count", 0)) > 0 else "added",
                chunks=indexed_count,
            )

    async def sync_drive(self, req: SyncRequest | None = None, job_id: str | None = None) -> SyncResponse:
        t0 = time.monotonic()
        req = req or SyncRequest()

        await asyncio.to_thread(self.store.ensure_index, self.embedder.dimension)

        if req.force_full_sync:
            await asyncio.to_thread(self.store.reset_index)
            await asyncio.to_thread(self.store.ensure_index, self.embedder.dimension)
            self.state.clear_all_documents()

        saved_root = self.state.get_meta("drive_root_id")
        saved_token = self.state.get_meta("drive_page_token")
        target_override = bool(req.folder_id or req.folder_name)

        use_changes_api = (
            not req.force_full_sync
            and not target_override
            and bool(saved_root)
            and bool(saved_token)
        )

        reports: list[SyncFileReport] = []
        sync_mode = "incremental"

        if use_changes_api:
            try:
                remote_files, new_token = await asyncio.to_thread(
                    self.connector.list_changes, saved_root, saved_token
                )
                root_id = saved_root
            except ConnectorError:
                use_changes_api = False

        if not use_changes_api:
            sync_mode = "full" if req.force_full_sync or not saved_token else "incremental"
            root_id, remote_files, new_token = await asyncio.to_thread(
                self.connector.list_files, req.folder_id, req.folder_name
            )
        else:
            # Ensure previously failed downloads/updates are retried even if Drive Changes API
            # already moved past their change event.
            seen_in_changes = {rf.doc_id for rf in remote_files}
            for pending in self.state.get_retry_pending_documents():
                pid = pending["doc_id"]
                if pid in seen_in_changes:
                    continue
                try:
                    meta = await asyncio.to_thread(
                        self.connector.get_file_metadata, pid, root_id
                    )
                    if meta is not None:
                        remote_files.append(meta)
                except ConnectorError as exc:
                    logger.warning("Could not refresh metadata for pending retry '%s': %s", pid, exc)

        existing_docs = {d["doc_id"]: d for d in self.state.get_all_documents(include_deleted=True)}
        semaphore = asyncio.Semaphore(max(1, self.settings.sync_concurrency))

        tasks = [
            self._process_remote_file(
                rf,
                existing_docs.get(rf.doc_id),
                req.force_full_sync,
                semaphore,
            )
            for rf in remote_files
        ]
        if tasks:
            reports.extend(await asyncio.gather(*tasks))

        # When doing a folder listing (not delta changes), delete docs removed from the folder
        if not use_changes_api:
            seen_ids = {rf.doc_id for rf in remote_files}
            for doc_id, rec in existing_docs.items():
                if rec.get("status") != "deleted" and doc_id not in seen_ids:
                    await self.store.adelete_by_doc_id(doc_id)
                    self.state.mark_deleted(doc_id)
                    reports.append(
                        SyncFileReport(
                            doc_id=doc_id,
                            file_name=rec["file_name"],
                            folder_path=rec["folder_path"],
                            action="deleted",
                        )
                    )

        self.state.set_meta("drive_root_id", root_id)
        if new_token:
            self.state.set_meta("drive_page_token", new_token)

        mutating = any(r.action in {"added", "updated", "renamed", "deleted"} for r in reports)
        index_epoch = self.state.bump_index_epoch() if mutating else self.state.get_index_epoch()

        counts = {
            k: sum(1 for r in reports if r.action == k)
            for k in ("added", "updated", "renamed", "deleted", "unchanged", "skipped", "failed")
        }
        if use_changes_api:
            changed_ids = {rf.doc_id for rf in remote_files}
            counts["unchanged"] += sum(
                1
                for doc_id, rec in existing_docs.items()
                if rec.get("status") != "deleted" and doc_id not in changed_ids
            )
        total_chunks = sum(
            int(d.get("chunk_count", 0))
            for d in self.state.get_all_documents(include_deleted=False)
        )

        return SyncResponse(
            status="completed",
            job_id=job_id,
            sync_mode=sync_mode,
            added=counts["added"],
            updated=counts["updated"],
            renamed=counts["renamed"],
            deleted=counts["deleted"],
            unchanged=counts["unchanged"],
            skipped=counts["skipped"],
            failed=counts["failed"],
            total_chunks_indexed=total_chunks,
            index_epoch=index_epoch,
            duration_ms=int((time.monotonic() - t0) * 1000),
            files=reports,
        )


class RAGPipeline:
    """Executes query embedding, filtered hybrid search, caching, and grounded answering."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        store: OpenSearchStore,
        llm: LLMClient,
        state: SyncStateStore,
    ):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.state = state
        self.query_vec_cache: TTLCache[list[float]] = TTLCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self.answer_cache: TTLCache[AskResponse] = TTLCache(
            max_size=settings.cache_max_size,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def clear_caches(self) -> None:
        self.query_vec_cache.clear()
        self.answer_cache.clear()

    def _cache_key(self, query: str, filters: AskFilters | None, top_k: int, epoch: int) -> str:
        norm_q = " ".join(query.lower().split())
        filt_json = json.dumps(filters.model_dump(exclude_none=True) if filters else {}, sort_keys=True)
        return f"v{epoch}|k{top_k}|{filt_json}|{norm_q}"

    async def ask(self, req: AskRequest) -> AskResponse:
        top_k = req.top_k or self.settings.top_k
        epoch = self.state.get_index_epoch()
        key = self._cache_key(req.query, req.filters, top_k, epoch)

        if req.use_cache:
            cached = self.answer_cache.get(key)
            if cached is not None:
                return cached.model_copy(update={"cached": True})

        vec_key = " ".join(req.query.lower().split())
        q_vec = self.query_vec_cache.get(vec_key) if req.use_cache else None
        if q_vec is None:
            q_vec = await self.embedder.aembed_query(req.query)
            if req.use_cache:
                self.query_vec_cache.set(vec_key, q_vec)

        hits = await self.store.ahybrid_search(
            query_text=req.query,
            query_vector=q_vec,
            top_k=top_k * 2,
            filters=req.filters,
        )

        # Deduplicate identical chunk texts (e.g. duplicate files across folders)
        unique_hits: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        for h in hits:
            norm_txt = " ".join((h.get("chunk_text") or "").split())
            if norm_txt in seen_texts:
                continue
            seen_texts.add(norm_txt)
            unique_hits.append(h)
            if len(unique_hits) >= top_k:
                break

        filters_applied = req.filters.model_dump(exclude_none=True) if req.filters else {"include_archived": False}

        if not unique_hits:
            return AskResponse(
                answer=REFUSAL_PHRASE,
                sources=[],
                citations=[],
                grounded=False,
                cached=False,
                filters_applied=filters_applied,
            )

        best_vec = max(float(h.get("vector_score") or 0.0) for h in unique_hits)
        best_bm25 = max(float(h.get("bm25_score") or 0.0) for h in unique_hits)

        if best_vec < self.settings.min_vector_sim and best_bm25 < 1.5:
            return AskResponse(
                answer=REFUSAL_PHRASE,
                sources=[],
                citations=[],
                grounded=False,
                cached=False,
                filters_applied=filters_applied,
            )

        # Keep chunks that stay close to the top hybrid match (or top semantic match
        # when synonym queries have zero BM25 overlap on the true target chunk) so
        # unrelated distractors and prompt-injection files don't confuse small LLMs.
        top_rrf = float(unique_hits[0].get("rrf_score") or 0.0)
        top_vec = float(unique_hits[0].get("vector_score") or 0.0)
        if best_vec > top_vec + 0.055:
            focused_hits = [
                h
                for h in unique_hits
                if float(h.get("vector_score") or 0.0) >= best_vec - 0.055
            ] or [unique_hits[0]]
        else:
            focused_hits = [unique_hits[0]]
            for h in unique_hits[1:]:
                rrf = float(h.get("rrf_score") or 0.0)
                v = float(h.get("vector_score") or 0.0)
                b = float(h.get("bm25_score") or 0.0)
                if top_rrf >= 0.025 and rrf < top_rrf * 0.72:
                    continue
                if (v >= best_vec - 0.055 and v > 0) or (
                    best_vec < self.settings.min_vector_sim and best_bm25 > 0 and b >= best_bm25 * 0.6
                ):
                    focused_hits.append(h)

        answer_text = await self.llm.agenerate(req.query, focused_hits)
        is_refusal = answer_text.strip().lower().startswith(
            "i couldn't find any information about that"
        )

        if is_refusal:
            return AskResponse(
                answer=REFUSAL_PHRASE,
                sources=[],
                citations=[],
                grounded=False,
                cached=False,
                filters_applied=filters_applied,
            )

        seen_sources: list[str] = []
        citations: list[Citation] = []
        for h in focused_hits:
            fname = h["file_name"]
            if fname not in seen_sources:
                seen_sources.append(fname)
            citations.append(
                Citation(
                    doc_id=h["doc_id"],
                    file_name=fname,
                    folder_path=h["folder_path"],
                    source=h.get("source", "gdrive"),
                    page=h.get("page"),
                    section=h.get("section"),
                    score=round(float(h.get("rrf_score") or 0.0), 5),
                    vector_score=round(float(h.get("vector_score") or 0.0), 4),
                    snippet=(h.get("chunk_text") or "")[:1000],
                )
            )

        resp = AskResponse(
            answer=answer_text,
            sources=seen_sources,
            citations=citations,
            grounded=True,
            cached=False,
            filters_applied=filters_applied,
        )
        if req.use_cache:
            self.answer_cache.set(key, resp)
        return resp
