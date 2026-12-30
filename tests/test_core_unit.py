"""Self-contained unit tests for cache, sync ledger, and API validation/error codes."""

import math
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import httpx
import httplib2
import pytest
from fastapi.testclient import TestClient
from googleapiclient.errors import HttpError

from app.api.deps import build_container
from app.api.main import create_app
from app.config import Settings
from app.connectors.base import ConnectorError, DocumentConnector, RemoteFile
from app.connectors.gdrive import GoogleDriveConnector
from app.embedding.embedder import Embedder, EmbeddingError
from app.rag.cache import TTLCache
from app.rag.llm import LLMClient, LLMError, SYSTEM_PROMPT
from app.search.opensearch_store import OpenSearchStore, VectorStoreError
from app.search.sync_state import SyncStateStore


class BrokenConnector(DocumentConnector):
    def list_files(self, folder_id=None, folder_name=None):
        raise ConnectorError("Drive credentials missing")

    def list_changes(self, root_folder_id: str, page_token: str):
        raise ConnectorError("Token expired")

    def download_file(self, remote_file: RemoteFile):
        raise ConnectorError("Download failed")


class BrokenStore(OpenSearchStore):
    def health_check(self):
        return {"reachable": False, "status": "unreachable"}

    def ensure_index(self, dimension: int) -> None:
        raise VectorStoreError("OpenSearch down")

    def hybrid_search(self, **kwargs):
        raise VectorStoreError("OpenSearch down")


def test_ttl_cache_eviction_and_expiry():
    cache: TTLCache[str] = TTLCache(max_size=2, ttl_seconds=1)
    cache.set("a", "1")
    cache.set("b", "2")
    assert cache.get("a") == "1"  # promotes 'a', so 'b' is LRU
    cache.set("c", "3")
    assert cache.get("b") is None
    assert cache.get("a") == "1"
    assert cache.get("c") == "3"

    time.sleep(1.05)
    assert cache.get("a") is None
    assert len(cache) == 0


def test_sync_state_epoch_and_lifecycle(tmp_path):
    state = SyncStateStore(str(tmp_path / "state.db"))
    assert state.get_index_epoch() == 1
    assert state.bump_index_epoch() == 2

    state.upsert_document(
        doc_id="d1",
        file_name="policy.pdf",
        folder_path="Policies",
        mime_type="application/pdf",
        chunk_count=4,
    )
    assert state.get_document("d1")["chunk_count"] == 4
    state.mark_deleted("d1")
    assert state.get_document("d1")["status"] == "deleted"
    assert state.get_all_documents(include_deleted=False) == []


def test_api_validation_and_error_codes(tmp_path):
    settings = Settings(
        embedding_provider="fake",
        llm_provider="fake",
        sync_db_path=str(tmp_path / "state.db"),
    )
    container = build_container(
        settings,
        connector=BrokenConnector(),
        store=BrokenStore(settings),
    )
    client = TestClient(create_app(container))

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "degraded"
    assert client.get("/sync-status/missing123").status_code == 404

    # Invalid /ask payloads -> 422
    for bad_q in ["", "   ", "a", "x" * 1001]:
        assert client.post("/ask", json={"query": bad_q}).status_code == 422

    # OpenSearch down -> 503 on /ask and /sync-drive
    assert client.post("/ask", json={"query": "What is our refund policy?"}).status_code == 503
    assert client.post("/sync-drive").status_code == 503


def test_gdrive_extract_folder_id_from_url():
    assert GoogleDriveConnector._extract_folder_id("https://drive.google.com/drive/folders/1AbC_dEf234?usp=sharing") == "1AbC_dEf234"
    assert GoogleDriveConnector._extract_folder_id("1AbC_dEf234") == "1AbC_dEf234"


def test_gdrive_service_is_isolated_per_thread():
    conn = GoogleDriveConnector(Settings())
    conn._creds = MagicMock(valid=True)
    barrier = threading.Barrier(4, timeout=5)

    with patch("app.connectors.gdrive.build", side_effect=lambda *a, **kw: MagicMock(http_obj=kw["http"])):
        def grab_ids(_):
            barrier.wait()
            s1 = conn.service
            s2 = conn.service
            assert s1 is s2  # same thread reuses its own client
            return threading.get_ident(), id(s1), id(s1.http_obj.http)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(grab_ids, range(4)))

    tids = {r[0] for r in results}
    svc_ids = {r[1] for r in results}
    http_ids = {r[2] for r in results}
    assert len(tids) == 4
    assert len(svc_ids) == 4
    assert len(http_ids) == 4


def test_gdrive_download_retries_transient_ssl_error_and_resets_service():
    conn = GoogleDriveConnector(Settings(), max_download_retries=3)
    conn._creds = MagicMock(valid=True)

    attempts = {"count": 0}
    built_services = []
    seen_req_ids = []
    seen_downloader_ids = []

    def fake_build(*args, **kwargs):
        svc = MagicMock()
        svc.files.return_value.get_media.side_effect = lambda **kw: MagicMock()
        built_services.append((svc, kwargs["http"]))
        return svc

    class FakeDownloader:
        def __init__(self, buf, req):
            self.buf = buf
            seen_req_ids.append(id(req))
            seen_downloader_ids.append(id(self))

        def next_chunk(self, num_retries=0):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ssl.SSLError("[SSL] record layer failure (_ssl.c:2581)")
            self.buf.write(b"hello-pdf-bytes")
            return None, True

    rf = RemoteFile(
        doc_id="f1",
        file_name="Refund_Policy.pdf",
        mime_type="application/pdf",
        folder_path="Policies",
    )

    with (
        patch("app.connectors.gdrive.build", side_effect=fake_build),
        patch("app.connectors.gdrive.MediaIoBaseDownload", FakeDownloader),
        patch("app.connectors.gdrive.time.sleep"),
    ):
        data, mime = conn.download_file(rf)

    assert data == b"hello-pdf-bytes"
    assert mime == "application/pdf"
    assert attempts["count"] == 2
    assert len(built_services) == 2
    assert built_services[0][0] is not built_services[1][0]
    assert built_services[0][1] is not built_services[1][1]
    assert len(set(seen_req_ids)) == 2
    assert len(set(seen_downloader_ids)) == 2


def test_gdrive_concurrent_downloads_use_separate_connections():
    conn = GoogleDriveConnector(Settings(), max_download_retries=2)
    conn._creds = MagicMock(valid=True)
    barrier = threading.Barrier(4, timeout=5)
    http_ids = []
    lock = threading.Lock()

    def fake_build(*args, **kwargs):
        svc = MagicMock()
        svc.http_ref = kwargs["http"]
        svc.files.return_value.get_media.return_value = svc
        return svc

    class ConcurrentDownloader:
        def __init__(self, buf, req):
            self.buf = buf
            self.svc = req

        def next_chunk(self, num_retries=0):
            barrier.wait()
            with lock:
                http_ids.append(id(self.svc.http_ref.http))
            self.buf.write(b"ok")
            return None, True

    files = [
        RemoteFile(doc_id=f"d{i}", file_name=f"f{i}.txt", mime_type="text/plain", folder_path="SOPs")
        for i in range(4)
    ]

    with (
        patch("app.connectors.gdrive.build", side_effect=fake_build),
        patch("app.connectors.gdrive.MediaIoBaseDownload", ConcurrentDownloader),
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        results = list(pool.map(conn.download_file, files))

    assert all(data == b"ok" and mime == "text/plain" for data, mime in results)
    assert len(set(http_ids)) == 4


def test_gdrive_download_raises_connector_error_after_exhausted_ssl_retries():
    conn = GoogleDriveConnector(Settings(), max_download_retries=2)
    conn._creds = MagicMock(valid=True)

    class AlwaysFailingDownloader:
        def __init__(self, buf, req):
            pass

        def next_chunk(self, num_retries=0):
            raise ssl.SSLError("[SSL] record layer failure (_ssl.c:2581)")

    rf = RemoteFile(
        doc_id="f_bad",
        file_name="Broken.pdf",
        mime_type="application/pdf",
        folder_path="Policies",
    )

    with (
        patch("app.connectors.gdrive.build", side_effect=lambda *a, **kw: MagicMock()),
        patch("app.connectors.gdrive.MediaIoBaseDownload", AlwaysFailingDownloader),
        patch("app.connectors.gdrive.time.sleep"),
        pytest.raises(ConnectorError, match="Failed downloading 'Broken.pdf'"),
    ):
        conn.download_file(rf)


def test_gdrive_google_doc_export_falls_back_to_plain_text():
    conn = GoogleDriveConnector(Settings(), max_download_retries=2)
    conn._creds = MagicMock(valid=True)

    calls = []

    def fake_export_media(fileId, mimeType):
        calls.append(mimeType)
        return mimeType

    svc = MagicMock()
    svc.files.return_value.export_media.side_effect = fake_export_media

    class FallbackDownloader:
        def __init__(self, buf, req):
            self.buf = buf
            self.mime_req = req

        def next_chunk(self, num_retries=0):
            if self.mime_req != "text/plain":
                resp = httplib2.Response({"status": 403})
                raise HttpError(resp, b"Export size limit exceeded")
            self.buf.write(b"Exported plain text content")
            return None, True

    rf = RemoteFile(
        doc_id="gdoc_1",
        file_name="Compliance_Policy",
        mime_type="application/vnd.google-apps.document",
        folder_path="Policies",
    )

    with (
        patch("app.connectors.gdrive.build", return_value=svc),
        patch("app.connectors.gdrive.MediaIoBaseDownload", FallbackDownloader),
    ):
        data, out_mime = conn.download_file(rf)

    assert calls == [
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
    ]
    assert out_mime == "text/plain"
    assert data == b"Exported plain text content"


def test_embedder_provider_selection_and_dimensions():
    ollama_cfg = Settings(
        embedding_provider="ollama",
        ollama_url="http://host.docker.internal:11434",
        ollama_embed_model="mxbai-embed-large",
        ollama_embed_dim=1024,
    )
    emb_ollama = Embedder(ollama_cfg)
    assert emb_ollama.provider == "ollama"
    assert emb_ollama.model_name == "mxbai-embed-large"
    assert emb_ollama.dimension == 1024

    openai_cfg = Settings(embedding_provider="openai", openai_embed_dim=1536)
    emb_openai = Embedder(openai_cfg)
    assert emb_openai.provider == "openai"
    assert emb_openai.dimension == 1536

    fake_cfg = Settings(embedding_provider="fake", fake_embed_dim=256)
    emb_fake = Embedder(fake_cfg)
    assert emb_fake.dimension == 256
    assert len(emb_fake.embed_query("refund policy")) == 256

    with pytest.raises(EmbeddingError, match="Unsupported EMBEDDING_PROVIDER"):
        Embedder(Settings(embedding_provider="unknown")).embed_query("hello")


def test_ollama_embedding_generation_normalizes_and_uses_mxbai_query_prompt():
    cfg = Settings(
        embedding_provider="ollama",
        ollama_url="http://host.docker.internal:11434",
        ollama_embed_model="mxbai-embed-large",
        ollama_embed_dim=1024,
    )
    emb = Embedder(cfg)
    captured = []

    def fake_post(url, json, timeout):
        captured.append((url, json))
        n = len(json["input"])
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"embeddings": [[3.0] + [0.0] * 1023 for _ in range(n)]}
        return resp

    with patch("app.embedding.embedder.httpx.post", side_effect=fake_post):
        doc_vecs = emb.embed_documents([f"doc {i}" for i in range(20)])  # tests 16 + 4 batching
        q_vec = emb.embed_query("What is our refund policy?")

    assert len(doc_vecs) == 20
    assert len(captured) == 3  # 2 doc batches + 1 query call
    assert captured[0][0] == "http://host.docker.internal:11434/api/embed"
    assert captured[0][1]["model"] == "mxbai-embed-large"
    assert captured[0][1]["input"][0] == "doc 0"  # no doc prefix for mxbai-embed-large
    assert captured[2][1]["input"][0].startswith("Represent this sentence for searching relevant passages: ")
    assert len(q_vec) == 1024
    assert math.isclose(math.sqrt(sum(x * x for x in q_vec)), 1.0, rel_tol=1e-6)


def test_ollama_embedding_dimension_mismatch_raises():
    cfg = Settings(
        embedding_provider="ollama",
        ollama_embed_model="mxbai-embed-large",
        ollama_embed_dim=1024,
    )
    emb = Embedder(cfg)

    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"embeddings": [[0.1] * 768]}  # wrong dim

    with (
        patch("app.embedding.embedder.httpx.post", return_value=resp),
        pytest.raises(EmbeddingError, match="dimension mismatch.*configured dimension=1024, model returned 768"),
    ):
        emb.embed_query("hello")


def test_ollama_embedding_error_handling():
    cfg = Settings(
        embedding_provider="ollama",
        ollama_url="http://host.docker.internal:11434",
        ollama_embed_model="mxbai-embed-large",
        ollama_embed_dim=1024,
    )
    emb = Embedder(cfg)

    with (
        patch("app.embedding.embedder.httpx.post", side_effect=httpx.TimeoutException("timed out")),
        pytest.raises(EmbeddingError, match="timed out"),
    ):
        emb.embed_query("hello")

    req = httpx.Request("POST", "http://host.docker.internal:11434/api/embed")
    with (
        patch("app.embedding.embedder.httpx.post", side_effect=httpx.ConnectError("refused", request=req)),
        pytest.raises(EmbeddingError, match="unreachable"),
    ):
        emb.embed_query("hello")

    err_resp = httpx.Response(404, json={"error": "model 'mxbai-embed-large' not found"}, request=req)
    with (
        patch("app.embedding.embedder.httpx.post", return_value=err_resp),
        pytest.raises(EmbeddingError, match="not found"),
    ):
        emb.embed_query("hello")


def test_llm_provider_selection_and_health_without_openai_key(tmp_path):
    # Default Ollama config works with empty OpenAI/Groq keys
    cfg = Settings(
        embedding_provider="ollama",
        ollama_embed_model="mxbai-embed-large",
        ollama_embed_dim=1024,
        llm_provider="ollama",
        ollama_chat_model="llama3.2",
        openai_api_key="",
        groq_api_key="",
        sync_db_path=str(tmp_path / "state.db"),
    )
    llm = LLMClient(cfg)
    assert llm.provider == "ollama"
    assert llm.model_name == "llama3.2"

    assert LLMClient(Settings(llm_provider="openai", openai_chat_model="gpt-4o-mini")).model_name == "gpt-4o-mini"
    assert LLMClient(Settings(llm_provider="groq", groq_chat_model="llama-3.3-70b-versatile")).model_name == "llama-3.3-70b-versatile"

    with pytest.raises(LLMError, match="OPENAI_API_KEY is missing"):
        LLMClient(Settings(llm_provider="openai", openai_api_key="")).generate("q", [])

    with pytest.raises(LLMError, match="Unsupported LLM_PROVIDER"):
        LLMClient(Settings(llm_provider="unknown")).generate("q", [])

    container = build_container(cfg, connector=BrokenConnector(), store=BrokenStore(cfg))
    client = TestClient(create_app(container))
    health = client.get("/health").json()
    assert health["embedding_provider"] == "ollama"
    assert health["embedding_model"] == "mxbai-embed-large"
    assert health["embedding_dimension"] == 1024
    assert health["llm_provider"] == "ollama"
    assert health["llm_model"] == "llama3.2"


def test_ollama_chat_generation_payload_and_response():
    cfg = Settings(
        llm_provider="ollama",
        ollama_url="http://host.docker.internal:11434",
        ollama_chat_model="llama3.2",
        openai_api_key="",
    )
    llm = LLMClient(cfg)
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "message": {"role": "assistant", "content": "  Interns receive 6 earned leaves (Leave_Policy).  "}
        }
        return resp

    chunks = [
        {
            "file_name": "Leave_Policy",
            "folder_path": "HR",
            "page": 1,
            "section": "Entitlement",
            "chunk_text": "| Intern | 6 | 4 | 4 |",
        }
    ]
    with patch("app.rag.llm.httpx.post", side_effect=fake_post):
        ans = llm.generate("What is the leave policy for employees?", chunks)

    assert ans == "Interns receive 6 earned leaves (Leave_Policy)."
    assert captured["url"] == "http://host.docker.internal:11434/api/chat"
    assert captured["json"]["model"] == "llama3.2"
    assert captured["json"]["stream"] is False
    assert captured["json"]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "<context>" in captured["json"]["messages"][1]["content"]
    assert "Leave_Policy" in captured["json"]["messages"][1]["content"]


def test_ollama_chat_error_handling():
    cfg = Settings(
        llm_provider="ollama",
        ollama_url="http://host.docker.internal:11434",
        ollama_chat_model="llama3.2",
    )
    llm = LLMClient(cfg)
    chunks = [{"file_name": "Leave_Policy", "folder_path": "HR", "chunk_text": "Leave policy"}]

    with (
        patch("app.rag.llm.httpx.post", side_effect=httpx.TimeoutException("timed out")),
        pytest.raises(LLMError, match="timed out"),
    ):
        llm.generate("leave policy?", chunks)

    req = httpx.Request("POST", "http://host.docker.internal:11434/api/chat")
    with (
        patch("app.rag.llm.httpx.post", side_effect=httpx.ConnectError("refused", request=req)),
        pytest.raises(LLMError, match="unreachable"),
    ):
        llm.generate("leave policy?", chunks)

    err_resp = httpx.Response(404, json={"error": "model 'llama3.2' not found"}, request=req)
    with (
        patch("app.rag.llm.httpx.post", return_value=err_resp),
        pytest.raises(LLMError, match="not found"),
    ):
        llm.generate("leave policy?", chunks)

    bad_json_resp = MagicMock()
    bad_json_resp.raise_for_status.return_value = None
    bad_json_resp.json.side_effect = ValueError("invalid json")
    with (
        patch("app.rag.llm.httpx.post", return_value=bad_json_resp),
        pytest.raises(LLMError, match="Malformed JSON"),
    ):
        llm.generate("leave policy?", chunks)

    empty_msg_resp = MagicMock()
    empty_msg_resp.raise_for_status.return_value = None
    empty_msg_resp.json.return_value = {"message": {"content": "   "}}
    with (
        patch("app.rag.llm.httpx.post", return_value=empty_msg_resp),
        pytest.raises(LLMError, match="Malformed or empty message content"),
    ):
        llm.generate("leave policy?", chunks)
