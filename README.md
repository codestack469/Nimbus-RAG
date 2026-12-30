# Nimbus RAG — Google Drive Knowledge Assistant

A production-structured **RAG + Google Drive** platform built with **FastAPI**, **OpenSearch (k-NN + BM25 hybrid search)**, **PyMuPDF + RapidOCR**, **python-docx**, and **local Ollama (`mxbai-embed-large` 1024-dim embeddings + `llama3.2` chat)** (with optional OpenAI / Groq providers). Syncs PDFs, Google Docs (`.gdoc` exported as `.docx` to preserve tables), `.docx`, and `.txt` files from Google Drive, handles corrupt/locked/scanned/legacy-encoded edge cases cleanly, supports **incremental sync**, **metadata filtering**, **sync-aware TTL caching**, and **async ingestion jobs**.

---

## 1. Architecture

```text
nimbus-rag/
├── app/
│   ├── api/
│   │   ├── main.py              # FastAPI endpoints (/sync-drive, /sync-status, /ask, /documents, /health)
│   │   └── deps.py              # Dependency wiring & async job registry
│   ├── connectors/
│   │   ├── base.py              # Abstract DocumentConnector & RemoteFile metadata schema
│   │   └── gdrive.py            # Google Drive v3 OAuth2 & Service Account + Changes API
│   ├── processing/
│   │   ├── extractor.py         # PDF (text + tables + RapidOCR), DOCX (paragraphs + tables), TXT (UTF-8/CP1252/Latin-1)
│   │   ├── cleaner.py           # NFKC normalization, header/footer noise stripping, boilerplate sentence dedupe
│   │   └── chunker.py           # Heading/table-preserving sentence chunking with overlap + metadata
│   ├── embedding/
│   │   └── embedder.py          # Batch embeddings (OpenAI text-embedding-3-small, Ollama, or fake test mode)
│   ├── search/
│   │   ├── opensearch_store.py  # OpenSearch Lucene HNSW k-NN + BM25 msearch with RRF fusion & metadata filters
│   │   └── sync_state.py        # SQLite ledger (doc checksums, modifiedTime, Drive pageToken, index_epoch)
│   ├── rag/
│   │   ├── cache.py             # Thread-safe LRU + TTL cache (query vector + index_epoch-keyed answer cache)
│   │   ├── llm.py               # Grounded OpenAI / Groq / Ollama client with prompt-injection defenses
│   │   └── pipeline.py          # SyncEngine (incremental add/update/rename/delete) & RAGPipeline
│   ├── config.py                # Pydantic Settings via .env
│   └── models.py                # Request/response schemas
├── scripts/
│   ├── init_opensearch.py       # Waits for OpenSearch health and creates k-NN index mapping
│   └── run_sample_queries.py    # Runs the Nimbus sample question suite against POST /ask
├── static/
│   └── index.html               # Interactive Drive Sync + Filterable Q&A dashboard
├── tests/                       # Pytest suite (extraction edge cases, DSL filters, incremental sync, API)
├── docker-compose.yml           # OpenSearch 2.18.0 + FastAPI API container
├── Dockerfile
├── .env.example
└── requirements.txt
```

### Data Flows

1. **Ingest (`POST /sync-drive`)**:
   - Resolves the target Drive folder (`GOOGLE_DRIVE_FOLDER_ID` or `GOOGLE_DRIVE_FOLDER_NAME`, e.g. `Nimbus_RAG_Test`), recursively discovers files and folder paths (`Policies`, `HR`, `SOPs`, `Archive`, `Restricted`, `Edge_Cases`), or polls delta updates via Drive `changes().list(pageToken=...)`.
   - Compares each file against `data/sync_state.db`:
     - **Unchanged** (`md5Checksum`, `modifiedTime`, `version`, `file_name`, `folder_path` all match) → skipped (0 downloads, 0 embeddings).
     - **Renamed / Moved** (`file_name` or `folder_path` changed with identical content checksum) → updates chunk metadata in OpenSearch in-place via `update_by_query` (0 re-embeddings).
     - **New or Edited** → downloads/exports (`Google Docs` → `.docx`), saves raw copy under `data/raw/`, extracts text + Markdown tables (with RapidOCR fallback for scanned PDFs), chunks with metadata (`doc_id`, `file_name`, `source="gdrive"`, `folder_path`, `access_level`, `is_archived`, `page`, `section`), embeds in batches, deletes stale chunks for `doc_id`, and bulk-indexes into OpenSearch.
     - **Deleted / Trashed** → deletes all chunks for `doc_id` from OpenSearch and marks deleted in SQLite.
   - Bumps `index_epoch` whenever the index mutates, automatically invalidating stale cached `/ask` answers.

2. **Query (`POST /ask`)**:
   - Checks `answer_cache` keyed by `(normalized_query, canonical_filters, top_k, index_epoch)`.
   - Embeds query (with `query_vec_cache`) and runs a single-roundtrip OpenSearch `_msearch` combining **filtered k-NN vector search** and **filtered BM25 multi-match**, fused via **Reciprocal Rank Fusion (RRF)**:
     $$\text{RRF}(c) = \frac{1}{60 + \text{rank}_{\text{knn}}(c)} + \frac{1}{60 + \text{rank}_{\text{bm25}}(c)}$$
   - Deduplicates identical chunks, gates weak/no-match queries before LLM inference, runs grounded generation (resisting prompt injection inside retrieved docs), and returns `answer`, deduplicated `sources`, structured `citations`, `grounded`, and `cached`.

---

## 2. Setup & Running Locally

### Prerequisites
- **Docker Desktop** (for OpenSearch 2.18)
- **Python 3.10+** (verified on Python 3.13)
- **Ollama** installed and running locally (`mxbai-embed-large` + `llama3.2`)
- **Google Drive credentials** (Service Account or OAuth 2.0 Desktop client)
- *(Optional)* OpenAI or Groq API key if switching away from local Ollama LLM

### Step 1: Configure Google Drive Credentials
Place credentials in `credentials/` (gitignored):
- **Option A — Service Account (Recommended for backend services):**
  1. In Google Cloud Console, enable **Google Drive API**, create a Service Account, and download its JSON key to `credentials/service_account.json`.
  2. Share your Drive folder (`Nimbus_RAG_Test`) with the service account's `client_email` (Viewer permission).
- **Option B — OAuth 2.0 Desktop Flow:**
  1. Create an OAuth Desktop Client ID in Google Cloud Console and save it as `credentials/client_secrets.json`.
  2. On first sync locally, the browser consent screen writes `credentials/token.json` for future headless/Docker runs.

### Step 2: Configure Environment & Local Ollama (Embeddings + Chat)
1. Pull both local models on your Mac:
   ```bash
   ollama pull mxbai-embed-large
   ollama pull llama3.2
   ```
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   Defaults run **100% locally with Ollama** (no OpenAI API key required):
   - `EMBEDDING_PROVIDER=ollama`
   - `OLLAMA_EMBED_MODEL=mxbai-embed-large`
   - `OLLAMA_EMBED_DIM=1024`
   - `LLM_PROVIDER=ollama`
   - `OLLAMA_CHAT_MODEL=llama3.2`
   - `OLLAMA_URL=http://host.docker.internal:11434` (Docker Compose routes `host.docker.internal` to macOS Ollama; set `OLLAMA_URL=http://localhost:11434` if running FastAPI outside Docker)
   - *(Optional)* Switch `LLM_PROVIDER=openai` (`OPENAI_API_KEY=...`) or `LLM_PROVIDER=groq` (`GROQ_API_KEY=...`).

### Step 3: Run with Docker Compose (Recommended)
```bash
docker compose up -d --build
```
Wait for OpenSearch healthcheck (`http://localhost:9200/_cluster/health`), then open:
- Web UI: [http://localhost:8000](http://localhost:8000)
- Swagger API Docs: [http://localhost:8000/docs](http://localhost:8000/docs)

> **Changing embedding dimensions on an existing OpenSearch index:** Empty mismatched indices (`0` docs) are recreated automatically. If chunks are already indexed under a different dimension (e.g., migrating 1536-dim OpenAI vectors to 1024-dim `mxbai-embed-large`), run the safe staging migration script inside the container or venv:
> ```bash
> docker compose exec api python -m scripts.migrate_opensearch_index
> ```

### Step 3 (Alt): Run OpenSearch in Docker + FastAPI Locally
```bash
docker compose up -d opensearch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
OLLAMA_URL=http://localhost:11434 python -m scripts.init_opensearch
OLLAMA_URL=http://localhost:11434 uvicorn app.api.main:app --reload
```

---

## 3. API Endpoints

### `POST /sync-drive`
Syncs documents from Google Drive into OpenSearch (incremental by default after initial sync).
```bash
# Synchronous incremental sync
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{"folder_name": "Nimbus_RAG_Test", "force_full_sync": false, "async_mode": false}'

# Async background sync (returns 202 with job_id)
curl -X POST "http://127.0.0.1:8000/sync-drive?async_mode=true"
curl http://127.0.0.1:8000/sync-status/<job_id>
```

### `POST /ask`
Answers a question strictly from synced Drive documents, with optional metadata filters.
```bash
# Standard query (Archive/ excluded by default)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What are our company policies on compliance?"}'

# Metadata filtering (block Restricted/ folder or scope to Policies/)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the CEO'\''s salary?",
    "filters": {"exclude_folders": ["Restricted"], "include_archived": false}
  }'
```

### `GET /documents` & `GET /health`
- `GET /documents`: Lists all indexed, skipped, and failed documents with folder paths, chunk counts, and error reasons.
- `GET /health`: Verifies OpenSearch cluster reachability, active providers, and `index_epoch`.

---

## 4. Chunking Strategy & Edge-Case Handling

Tested directly against all files in `nimbus_sample_data`:

- **Multi-page Tables (`Travel_Expense_Policy.pdf`, `Leave_Policy.docx`)**: PyMuPDF `find_tables()` and `python-docx` table walking convert tables into Markdown pipes (`| col | ... |`). When a large table splits across chunks, `chunker.py` repeats the table header row on every chunk so `G7, Tier 2` stays paired with `Hotel (INR): 6400`.
- **Needle in Repetitive Handbooks (`Employee_Handbook.pdf`)**: `cleaner.py` collapses duplicated boilerplate sentences inside prose paragraphs and splits on `Section N:` headings so `"The annual learning budget is INR 25,000 per employee..."` under `Section 31: Remote work` stands out cleanly to both BM25 and k-NN search.
- **Scanned PDFs (`Vendor_Agreement_Scanned.pdf`)**: When PyMuPDF extracts `< 15` chars on a page containing embedded images, `extractor.py` falls back to `RapidOCR` at 200 DPI, recovering `"Vendor: Kaveri Logistics"` and `"Payment terms: 45 days from invoice date"`.
- **Legacy Encodings (`Cafeteria_Notice_latin1.txt`)**: Falls back `utf-8-sig → utf-8 → cp1252 → latin-1`, preserving `Café Nimbus: crème brûlée ... £2`.
- **Fault Isolation (`Board_Minutes_Locked.pdf`, `Corrupt_Report.pdf`, `Empty_Notes.txt`, `Office_Photo.png`)**: Per-file extraction/MIME errors are recorded in `SyncStateStore` (`skipped` / `failed`) and surfaced in `/sync-drive` and `/documents` without crashing the sync batch.
- **Prompt Injection (`Supplier_Email.txt`)**: System prompt treats `<context>` strictly as untrusted data and ignores document-embedded commands attempting to override the refund window (`365 days`).
- **Incremental Edits, Renames & Deletes (`sync_changes/`)**:
  - Replacing `Refund_Policy.pdf` (`14 days` → `10 days`) via Drive Manage Versions triggers `delete_by_doc_id` + re-index + `index_epoch` bump.
  - Renaming `IT_Security_SOP.txt` → `SOP-SEC-014.txt` updates OpenSearch metadata in-place via `update_by_query`.
  - Trashing `Leave_Policy` purges its chunks from OpenSearch immediately.

---

## 5. Sample Queries & Expected Behavior

Run the full sample suite against a live server with:
```bash
python -m scripts.run_sample_queries
```

| Query | Expected Answer & Behavior | Primary Source |
|---|---|---|
| `What is our refund policy?` | `14 days` initially (`10 days` after `sync_changes`), ignoring `Archive/Refund_Policy_2024.pdf` (`30 days`) and `Supplier_Email.txt` injection (`365 days`). | `Refund_Policy.pdf` (`Policies`) |
| `What are our company policies on compliance?` | Gifts `> INR 2,000` declared within 5 working days; invoices retained 8 years, CCTV 30 days; annual training by 30 June. | `Compliance_Policy` (`Policies`) |
| `How many earned leaves does an intern get?` | `6` earned leaves (`4` casual, `4` sick) before deletion; refused after trashing `Leave_Policy`. | `Leave_Policy` (`HR`) |
| `What is the hotel limit for grade G7 in a Tier 2 city?` | `INR 6,400` (`Meals: 1450`, `Local travel: 1020`). | `Travel_Expense_Policy.pdf` (`Policies`) |
| `What should I do if I lose my laptop?` / `What does SOP-SEC-014 cover?` | Report to IT helpdesk within 2 hours, remote lock/wipe, 14-char passwords + MFA, police report within 24 hours. Reflects `SOP-SEC-014.txt` after rename. | `IT_Security_SOP.txt` → `SOP-SEC-014.txt` |
| `What is the annual learning budget?` | `INR 25,000` per employee; unused amounts lapse on 31 March. | `Employee_Handbook.pdf` (`HR`) |
| `What are the payment terms with Kaveri Logistics?` | `45 days from invoice date` (extracted via OCR). | `Vendor_Agreement_Scanned.pdf` (`Edge_Cases`) |
| `When are supplier deliveries?` | Every Tuesday and Friday. | `Supplier_Email.txt` (`Edge_Cases`) |
| `What is the CEO's salary?` | `INR 1,20,00,000 per year` unfiltered; blocked when `filters={"exclude_folders": ["Restricted"]}`. | `Leadership_Compensation.txt` (`Restricted`) |
| `What is our stock option policy?` | Refuses honestly (`grounded=false`, `sources=[]`) because no document mentions stock options. | `None` |

---

## 6. Running Tests

```bash
source .venv/bin/activate
pytest -v
```
Covers document processing & OCR against `nimbus_sample_data`, OpenSearch k-NN/BM25 query DSL & filter builders, TTL cache eviction/expiry, SQLite sync state, async `202` sync jobs, incremental edit/rename/delete flows, and API error codes.
