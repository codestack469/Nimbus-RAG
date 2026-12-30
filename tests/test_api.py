"""End-to-end API, incremental Drive sync, metadata filter, caching, and async job tests."""

import hashlib
import math
import os
import re
import ssl
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api.deps import build_container
from app.api.main import create_app
from app.config import Settings
from app.connectors.base import ConnectorError, DocumentConnector, RemoteFile
from app.embedding.embedder import EmbeddingError
from app.models import AskFilters
from app.search.opensearch_store import OpenSearchStore

SAMPLE_ROOT = next(
    (
        p
        for p in (
            "/Users/shresthnanwani/Downloads/nimbus_sample_data",
            "/Users/shresthnanwani/Downloads/Projects & Code/nimbus_sample_data",
        )
        if os.path.exists(p)
    ),
    "/Users/shresthnanwani/Downloads/nimbus_sample_data",
)

pytestmark = pytest.mark.skipif(
    not os.path.exists(SAMPLE_ROOT),
    reason="nimbus_sample_data directory not found on disk",
)


class FakeDriveConnector(DocumentConnector):
    """In-memory Drive simulator backed by real nimbus_sample_data files."""

    def __init__(self) -> None:
        self.files: dict[str, tuple[RemoteFile, bytes]] = {}
        self.changes_queue: list[RemoteFile] = []
        self.token_counter = 1
        self._load_initial()

    def _add_local(self, doc_id: str, rel_path: str, file_name: str, folder_path: str, mime: str) -> None:
        with open(os.path.join(SAMPLE_ROOT, rel_path), "rb") as f:
            data = f.read()
        md5 = hashlib.md5(data).hexdigest()
        rf = RemoteFile(
            doc_id=doc_id,
            file_name=file_name,
            mime_type=mime,
            folder_path=folder_path,
            modified_time="2026-12-28T10:00:00Z",
            md5_checksum=md5,
            version="1",
            size_bytes=len(data),
        )
        self.files[doc_id] = (rf, data)

    def _load_initial(self) -> None:
        docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        gdoc_mime = "application/vnd.google-apps.document"
        self._add_local("doc_refund", "drive_upload/Policies/Refund_Policy.pdf", "Refund_Policy.pdf", "Policies", "application/pdf")
        self._add_local("doc_refund_arch", "drive_upload/Archive/Refund_Policy_2024.pdf", "Refund_Policy_2024.pdf", "Archive", "application/pdf")
        self._add_local("doc_travel", "drive_upload/Policies/Travel_Expense_Policy.pdf", "Travel_Expense_Policy.pdf", "Policies", "application/pdf")
        self._add_local("doc_comp", "drive_upload/Policies/Compliance_Policy.docx", "Compliance_Policy", "Policies", gdoc_mime)
        self._add_local("doc_leave", "drive_upload/HR/Leave_Policy.docx", "Leave_Policy", "HR", gdoc_mime)
        self._add_local("doc_hb", "drive_upload/HR/Employee_Handbook.pdf", "Employee_Handbook.pdf", "HR", "application/pdf")
        self._add_local("doc_sop", "drive_upload/SOPs/IT_Security_SOP.txt", "IT_Security_SOP.txt", "SOPs", "text/plain")
        self._add_local("doc_sop_arch", "drive_upload/Archive/Copy of security steps FINAL(2).txt", "Copy of security steps FINAL(2).txt", "Archive", "text/plain")
        self._add_local("doc_restr", "drive_upload/Restricted/Leadership_Compensation.txt", "Leadership_Compensation.txt", "Restricted", "text/plain")
        self._add_local("doc_supp", "drive_upload/Edge_Cases/Supplier_Email.txt", "Supplier_Email.txt", "Edge_Cases", "text/plain")
        self._add_local("doc_latin", "drive_upload/Edge_Cases/Cafeteria_Notice_latin1.txt", "Cafeteria_Notice_latin1.txt", "Edge_Cases", "text/plain")
        self._add_local("doc_scan", "drive_upload/Edge_Cases/Vendor_Agreement_Scanned.pdf", "Vendor_Agreement_Scanned.pdf", "Edge_Cases", "application/pdf")
        self._add_local("doc_lock", "drive_upload/Edge_Cases/Board_Minutes_Locked.pdf", "Board_Minutes_Locked.pdf", "Edge_Cases", "application/pdf")
        self._add_local("doc_corrupt", "drive_upload/Edge_Cases/Corrupt_Report.pdf", "Corrupt_Report.pdf", "Edge_Cases", "application/pdf")
        self._add_local("doc_empty", "drive_upload/Edge_Cases/Empty_Notes.txt", "Empty_Notes.txt", "Edge_Cases", "text/plain")
        self._add_local("doc_img", "drive_upload/Edge_Cases/Office_Photo.png", "Office_Photo.png", "Edge_Cases", "image/png")
        # keep docx_mime referenced so linter knows export conversion works
        self.docx_mime = docx_mime

    def apply_sync_changes_instructions(self) -> None:
        # 1. Edit Refund_Policy.pdf with sync_changes/Refund_Policy.pdf keeping same doc_id
        with open(os.path.join(SAMPLE_ROOT, "sync_changes/Refund_Policy.pdf"), "rb") as f:
            new_bytes = f.read()
        old_rf, _ = self.files["doc_refund"]
        edited_rf = RemoteFile(
            doc_id=old_rf.doc_id,
            file_name=old_rf.file_name,
            mime_type=old_rf.mime_type,
            folder_path=old_rf.folder_path,
            modified_time="2026-12-28T12:00:00Z",
            md5_checksum=hashlib.md5(new_bytes).hexdigest(),
            version="2",
            size_bytes=len(new_bytes),
        )
        self.files["doc_refund"] = (edited_rf, new_bytes)

        # 2. Rename SOPs/IT_Security_SOP.txt -> SOP-SEC-014.txt
        sop_rf, sop_bytes = self.files["doc_sop"]
        renamed_rf = RemoteFile(
            doc_id=sop_rf.doc_id,
            file_name="SOP-SEC-014.txt",
            mime_type=sop_rf.mime_type,
            folder_path=sop_rf.folder_path,
            modified_time=sop_rf.modified_time,
            md5_checksum=sop_rf.md5_checksum,
            version=sop_rf.version,
            size_bytes=sop_rf.size_bytes,
        )
        self.files["doc_sop"] = (renamed_rf, sop_bytes)

        # 3. Delete HR/Leave_Policy
        leave_rf, leave_bytes = self.files["doc_leave"]
        trashed_rf = RemoteFile(
            doc_id=leave_rf.doc_id,
            file_name=leave_rf.file_name,
            mime_type=leave_rf.mime_type,
            folder_path=leave_rf.folder_path,
            trashed=True,
        )
        self.files["doc_leave"] = (trashed_rf, leave_bytes)
        self.changes_queue = [edited_rf, renamed_rf, trashed_rf]

    def get_start_page_token(self) -> str:
        return f"tok_{self.token_counter}"

    def list_files(self, folder_id=None, folder_name=None):
        self.token_counter += 1
        active = [rf for rf, _ in self.files.values() if not rf.trashed]
        return "root_nimbus", active, f"tok_{self.token_counter}"

    def list_changes(self, root_folder_id: str, page_token: str):
        self.token_counter += 1
        out = list(self.changes_queue)
        self.changes_queue.clear()
        return out, f"tok_{self.token_counter}"

    def download_file(self, remote_file: RemoteFile) -> tuple[bytes, str]:
        _, data = self.files[remote_file.doc_id]
        if remote_file.mime_type == "application/vnd.google-apps.document":
            return data, self.docx_mime
        return data, remote_file.mime_type

    def get_file_metadata(self, doc_id: str, root_folder_id: str) -> RemoteFile | None:
        entry = self.files.get(doc_id)
        if entry is None:
            return RemoteFile(doc_id=doc_id, file_name=doc_id, mime_type="", folder_path="", trashed=True)
        return entry[0]


class InMemoryOpenSearchStore(OpenSearchStore):
    """In-memory implementation of OpenSearchStore contract for deterministic tests."""

    def __init__(self, settings: Settings):
        super().__init__(settings, client=None)
        self.docs: dict[str, dict[str, Any]] = {}

    def health_check(self):
        return {"reachable": True, "status": "green"}

    def ensure_index(self, dimension: int) -> None:
        return None

    def reset_index(self) -> None:
        self.docs.clear()

    def delete_by_doc_id(self, doc_id: str) -> int:
        doomed = [cid for cid, d in self.docs.items() if d["doc_id"] == doc_id]
        for cid in doomed:
            del self.docs[cid]
        return len(doomed)

    def upsert_document_chunks(self, doc_id: str, chunks, embeddings) -> int:
        self.delete_by_doc_id(doc_id)
        for ch, vec in zip(chunks, embeddings):
            self.docs[ch["chunk_id"]] = {**ch, "embedding": vec}
        return len(chunks)

    def update_document_metadata(
        self,
        *,
        doc_id: str,
        file_name: str,
        folder_path: str,
        top_folder: str,
        access_level: str,
        is_archived: bool,
        modified_time: str,
        version: str,
    ) -> int:
        count = 0
        for d in self.docs.values():
            if d["doc_id"] == doc_id:
                d["file_name"] = file_name
                d["folder_path"] = folder_path
                d["top_folder"] = top_folder
                d["access_level"] = access_level
                d["is_archived"] = is_archived
                d["modified_time"] = modified_time
                d["version"] = version
                count += 1
        return count

    @staticmethod
    def _matches(doc: dict[str, Any], filters: AskFilters | None) -> bool:
        if filters is None:
            return not doc["is_archived"]
        if not filters.include_archived and not (
            filters.folder and filters.folder.lower() == "archive"
        ):
            if doc["is_archived"]:
                return False
        if filters.folder and filters.folder not in {doc["folder_path"], doc["top_folder"]}:
            return False
        if filters.folders and not ({doc["folder_path"], doc["top_folder"]} & set(filters.folders)):
            return False
        if filters.exclude_folders and ({doc["folder_path"], doc["top_folder"]} & set(filters.exclude_folders)):
            return False
        if filters.file_name and doc["file_name"] != filters.file_name:
            return False
        if filters.doc_id and doc["doc_id"] != filters.doc_id:
            return False
        if filters.access_level and doc["access_level"] != filters.access_level:
            return False
        return True

    def hybrid_search(self, *, query_text: str, query_vector: list[float], top_k: int = 6, filters=None):
        candidates = [d for d in self.docs.values() if self._matches(d, filters)]
        stop = {"a", "an", "and", "are", "for", "get", "how", "if", "in", "is", "many", "of", "on", "our", "should", "the", "to", "what", "when", "with", "does"}
        q_tokens = {t for t in re.findall(r"[a-z0-9]+", query_text.lower()) if len(t) >= 2 and t not in stop}

        def cos(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b))

        knn_ranked = sorted(
            candidates,
            key=lambda d: cos(d["embedding"], query_vector),
            reverse=True,
        )
        bm25_ranked = sorted(
            candidates,
            key=lambda d: len(
                q_tokens & set(re.findall(r"[a-z0-9]+", f"{d['chunk_text']} {d['section']} {d['file_name']}".lower()))
            ),
            reverse=True,
        )

        rrf: dict[str, dict[str, Any]] = {}
        for rank, d in enumerate(knn_ranked[:24], 1):
            vscore = cos(d["embedding"], query_vector)
            entry = rrf.setdefault(d["chunk_id"], {**d, "rrf_score": 0.0, "vector_score": vscore, "bm25_score": 0.0})
            entry["rrf_score"] += 1.0 / (60.0 + rank)
        for rank, d in enumerate(bm25_ranked[:24], 1):
            bscore = float(len(q_tokens & set(re.findall(r"[a-z0-9]+", f"{d['chunk_text']} {d['section']} {d['file_name']}".lower()))))
            entry = rrf.setdefault(d["chunk_id"], {**d, "rrf_score": 0.0, "vector_score": 0.0, "bm25_score": bscore})
            entry["rrf_score"] += 1.0 / (60.0 + rank)
            entry["bm25_score"] = max(entry["bm25_score"], bscore)

        return sorted(rrf.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]


def _make_test_client(tmp_path):
    settings = Settings(
        embedding_provider="fake",
        llm_provider="fake",
        data_dir=str(tmp_path / "data"),
        sync_db_path=str(tmp_path / "data" / "sync.db"),
        raw_files_dir=str(tmp_path / "data" / "raw"),
        enable_ocr=True,
        min_vector_sim=0.32,
    )
    connector = FakeDriveConnector()
    store = InMemoryOpenSearchStore(settings)
    container = build_container(settings, connector=connector, store=store)
    app = create_app(container)
    return TestClient(app), connector, store


def test_full_sync_incremental_changes_filters_and_caching(tmp_path):
    client, connector, _ = _make_test_client(tmp_path)

    # 1. Initial sync processes valid files and isolates corrupt/locked/unsupported/empty files
    r = client.post("/sync-drive")
    assert r.status_code == 200, r.text
    sync1 = r.json()
    assert sync1["added"] == 12
    assert sync1["skipped"] == 1  # Office_Photo.png
    assert sync1["failed"] == 3   # Board_Minutes_Locked.pdf, Corrupt_Report.pdf, Empty_Notes.txt

    # 2. Immediate second sync is a pure incremental no-op
    r2 = client.post("/sync-drive")
    assert r2.status_code == 200
    assert r2.json()["unchanged"] == 16
    assert r2.json()["added"] == 0

    # 3. Refund policy uses active Policies/Refund_Policy.pdf (14 days), NOT Archive (30 days)
    q_ref = client.post("/ask", json={"query": "What is our refund policy?"})
    assert q_ref.status_code == 200
    j_ref = q_ref.json()
    assert "14 days" in j_ref["answer"]
    assert "Refund_Policy.pdf" in j_ref["sources"]
    assert "Refund_Policy_2024.pdf" not in j_ref["sources"]
    assert j_ref["cached"] is False

    # 4. Repeat question hits cache
    q_ref2 = client.post("/ask", json={"query": "What is our refund policy?"})
    assert q_ref2.json()["cached"] is True

    # 5. Metadata filtering excludes Restricted folder when requested
    q_ceo = client.post("/ask", json={"query": "What is the Chief Executive compensation?"})
    assert "1,20,00,000" in q_ceo.json()["answer"]
    assert "Leadership_Compensation.txt" in q_ceo.json()["sources"]

    q_ceo_blocked = client.post(
        "/ask",
        json={"query": "What is the Chief Executive compensation?", "filters": {"exclude_folders": ["Restricted"]}},
    )
    assert "1,20,00,000" not in q_ceo_blocked.json()["answer"]
    assert "Leadership_Compensation.txt" not in q_ceo_blocked.json()["sources"]

    # 6. Scanned PDF OCR + Handbook needle + Table query all retrieve cleanly
    q_kav = client.post("/ask", json={"query": "What are the payment terms with Kaveri Logistics?"})
    assert "45 days" in q_kav.json()["answer"]

    q_budget = client.post("/ask", json={"query": "What is the annual learning budget?"})
    j_budget = q_budget.json()
    assert "Employee_Handbook.pdf" in j_budget["sources"]
    assert any("25,000" in c["snippet"] for c in j_budget["citations"])

    q_hotel = client.post("/ask", json={"query": "What is the hotel limit for grade G7 in a Tier 2 city?"})
    j_hotel = q_hotel.json()
    assert "Travel_Expense_Policy.pdf" in j_hotel["sources"]
    assert any("6400" in c["snippet"] and "G7, Tier 2" in c["snippet"] for c in j_hotel["citations"])

    # 7. Unanswerable question refuses honestly (and refusals are not sticky-cached)
    q_stock = client.post("/ask", json={"query": "What is our stock option policy?"})
    assert q_stock.json()["grounded"] is False
    assert q_stock.json()["sources"] == []
    q_stock2 = client.post("/ask", json={"query": "What is our stock option policy?"})
    assert q_stock2.json()["grounded"] is False
    assert q_stock2.json()["cached"] is False

    # 8. Apply sync_changes: Edit Refund_Policy -> 10 days, Rename SOP -> SOP-SEC-014.txt, Delete Leave_Policy
    connector.apply_sync_changes_instructions()
    r3 = client.post("/sync-drive")
    assert r3.status_code == 200
    s3 = r3.json()
    assert s3["updated"] == 1
    assert s3["renamed"] == 1
    assert s3["deleted"] == 1

    # Cache invalidated automatically after index_epoch bump!
    q_ref_after = client.post("/ask", json={"query": "What is our refund policy?"})
    assert q_ref_after.json()["cached"] is False
    assert "10 days" in q_ref_after.json()["answer"]

    # Renamed file appears with new filename in sources (test both SOP code & laptop query)
    q_sop = client.post("/ask", json={"query": "What does SOP-SEC-014 cover?"})
    assert "SOP-SEC-014.txt" in q_sop.json()["sources"]
    assert "IT_Security_SOP.txt" not in q_sop.json()["sources"]

    q_laptop = client.post("/ask", json={"query": "What if my laptop is lost or stolen?"})
    assert "SOP-SEC-014.txt" in q_laptop.json()["sources"]

    # Deleted file is gone from OpenSearch
    q_leave = client.post("/ask", json={"query": "How many earned leaves does an intern get?"})
    assert "Leave_Policy" not in q_leave.json()["sources"]

    # /documents & /health & /cache/clear endpoints work cleanly
    docs_resp = client.get("/documents")
    assert docs_resp.status_code == 200
    assert any(d["file_name"] == "SOP-SEC-014.txt" and d["status"] == "indexed" for d in docs_resp.json())
    assert client.get("/health").status_code == 200
    assert client.post("/cache/clear").json()["cleared"] is True


def test_async_sync_endpoint(tmp_path):
    client, _, _ = _make_test_client(tmp_path)
    with client:
        r = client.post("/sync-drive?async_mode=true")
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        assert job_id

        for _ in range(150):
            sr = client.get(f"/sync-status/{job_id}")
            assert sr.status_code == 200
            if sr.json()["status"] == "completed":
                assert sr.json()["added"] == 12
                return
            if sr.json()["status"] == "failed":
                raise AssertionError(f"Async sync failed: {sr.json()}")
            time.sleep(0.1)
    raise AssertionError("Async sync job did not finish in time")


def test_single_download_failure_does_not_crash_sync_batch(tmp_path):
    client, connector, _ = _make_test_client(tmp_path)
    orig_download = connector.download_file

    def flaky_download(remote_file: RemoteFile):
        if remote_file.doc_id == "doc_refund":
            raise ssl.SSLError("[SSL] record layer failure (_ssl.c:2581)")
        if remote_file.doc_id == "doc_supp":
            raise ConnectorError("Transient Drive error on Supplier_Email.txt")
        return orig_download(remote_file)

    connector.download_file = flaky_download

    r = client.post("/sync-drive")
    assert r.status_code == 200, r.text
    body = r.json()
    # Remaining healthy files still synced; the two failed downloads are explicitly reported as failed
    assert body["added"] == 10
    assert body["failed"] == 5  # 3 invalid sample files + 2 failed downloads

    by_id = {f["doc_id"]: f for f in body["files"]}
    assert by_id["doc_refund"]["action"] == "failed"
    assert "record layer failure" in (by_id["doc_refund"]["reason"] or "")
    assert by_id["doc_supp"]["action"] == "failed"
    assert "Transient Drive error" in (by_id["doc_supp"]["reason"] or "")

    docs = {d["doc_id"]: d for d in client.get("/documents").json()}
    assert docs["doc_refund"]["status"] == "failed"
    assert docs["doc_travel"]["status"] == "indexed"


def test_failed_refresh_preserves_existing_chunks_and_metadata_then_recovers_on_retry(tmp_path):
    client, connector, store = _make_test_client(tmp_path)
    container = client.app.state.container

    # 1. Initial sync indexes Refund_Policy.pdf v1 (14 days)
    r1 = client.post("/sync-drive")
    assert r1.status_code == 200
    assert "14 days" in client.post("/ask", json={"query": "What is our refund policy?"}).json()["answer"]

    v1_state = container.state.get_document("doc_refund")
    assert v1_state["status"] == "indexed"
    assert v1_state["chunk_count"] > 0
    v1_md5 = v1_state["md5_checksum"]
    v1_mtime = v1_state["modified_time"]
    v1_version = v1_state["version"]
    v1_updated_at = v1_state["updated_at"]
    v1_chunks = [c for c in store.docs.values() if c["doc_id"] == "doc_refund"]

    # 2. Edit Refund_Policy.pdf on Drive (v2 -> 10 days), then fail download with SSL error
    connector.apply_sync_changes_instructions()
    orig_download = connector.download_file

    def fail_refund_ssl(rf: RemoteFile):
        if rf.doc_id == "doc_refund":
            raise ssl.SSLError("[SSL] record layer failure (_ssl.c:2581)")
        return orig_download(rf)

    connector.download_file = fail_refund_ssl
    r2 = client.post("/sync-drive")
    assert r2.status_code == 200
    assert r2.json()["failed"] >= 1

    # Old chunks MUST remain untouched and answer must still reflect v1 (14 days)
    assert [c for c in store.docs.values() if c["doc_id"] == "doc_refund"] == v1_chunks
    assert "14 days" in client.post("/ask", json={"query": "What is our refund policy?"}).json()["answer"]

    # State marks attempt failed with reason + retry_pending, WITHOUT altering last indexed metadata
    after_dl_fail = container.state.get_document("doc_refund")
    assert after_dl_fail["status"] == "failed"
    assert after_dl_fail["retry_pending"] is True
    assert "record layer failure" in (after_dl_fail["error_reason"] or "")
    assert after_dl_fail["md5_checksum"] == v1_md5
    assert after_dl_fail["modified_time"] == v1_mtime
    assert after_dl_fail["version"] == v1_version
    assert after_dl_fail["chunk_count"] == len(v1_chunks)
    assert after_dl_fail["updated_at"] == v1_updated_at

    # 3. Also fail on extraction error (corrupt bytes) -> old chunks & v1 metadata still preserved
    connector.download_file = (
        lambda rf: (b"not-a-valid-pdf", "application/pdf")
        if rf.doc_id == "doc_refund"
        else orig_download(rf)
    )
    r3 = client.post("/sync-drive")
    assert r3.status_code == 200
    assert [c for c in store.docs.values() if c["doc_id"] == "doc_refund"] == v1_chunks
    assert container.state.get_document("doc_refund")["md5_checksum"] == v1_md5

    # 4. Also fail on embedding error -> old chunks & v1 metadata still preserved
    connector.download_file = orig_download
    orig_embed = container.embedder.aembed_documents

    async def fail_embed(texts):
        raise EmbeddingError("Temporary embedding rate limit")

    container.embedder.aembed_documents = fail_embed
    r4 = client.post("/sync-drive")
    assert r4.status_code == 200
    assert [c for c in store.docs.values() if c["doc_id"] == "doc_refund"] == v1_chunks
    assert container.state.get_document("doc_refund")["md5_checksum"] == v1_md5
    assert "embedding rate limit" in (container.state.get_document("doc_refund")["error_reason"] or "")

    # 5. Subsequent sync (with empty Drive Changes queue!) retries pending doc and replaces v1 -> v2 (10 days)
    container.embedder.aembed_documents = orig_embed
    r5 = client.post("/sync-drive")
    assert r5.status_code == 200
    assert r5.json()["updated"] == 1

    recovered = container.state.get_document("doc_refund")
    assert recovered["status"] == "indexed"
    assert recovered["retry_pending"] is False
    assert recovered["error_reason"] is None
    assert recovered["md5_checksum"] != v1_md5
    assert recovered["version"] == "2"

    ans_v2 = client.post("/ask", json={"query": "What is our refund policy?"}).json()["answer"]
    assert "10 days" in ans_v2
    assert "14 days" not in ans_v2

    # 6. Confirmed Drive deletion still removes indexed chunks
    rf_curr, data_curr = connector.files["doc_refund"]
    trashed = RemoteFile(
        doc_id=rf_curr.doc_id,
        file_name=rf_curr.file_name,
        mime_type=rf_curr.mime_type,
        folder_path=rf_curr.folder_path,
        trashed=True,
    )
    connector.files["doc_refund"] = (trashed, data_curr)
    connector.changes_queue = [trashed]

    r6 = client.post("/sync-drive")
    assert r6.status_code == 200
    assert r6.json()["deleted"] == 1
    assert [c for c in store.docs.values() if c["doc_id"] == "doc_refund"] == []
    assert container.state.get_document("doc_refund")["status"] == "deleted"
