"""SQLite persistence for incremental Google Drive sync state and index epochs."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SyncStateStore:
    """Thread-safe SQLite ledger tracking synced Drive files and Changes pageTokens."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    folder_path TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'gdrive',
                    modified_time TEXT NOT NULL DEFAULT '',
                    md5_checksum TEXT NOT NULL DEFAULT '',
                    version TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    error_reason TEXT,
                    updated_at TEXT NOT NULL,
                    last_attempt_at TEXT,
                    retry_pending INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Safe schema migration for existing DBs created before retry_pending/last_attempt_at
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "last_attempt_at" not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN last_attempt_at TEXT")
            if "retry_pending" not in cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN retry_pending INTEGER NOT NULL DEFAULT 0"
                )

            conn.execute(
                "INSERT OR IGNORE INTO sync_meta (key, value) VALUES ('index_epoch', '1')"
            )
            conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
            conn.commit()

    def get_index_epoch(self) -> int:
        val = self.get_meta("index_epoch", "1")
        return int(val or "1")

    def bump_index_epoch(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM sync_meta WHERE key = 'index_epoch'").fetchone()
            curr = int(row["value"]) if row else 1
            nxt = curr + 1
            conn.execute(
                """
                INSERT INTO sync_meta (key, value) VALUES ('index_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(nxt),),
            )
            conn.commit()
            return nxt

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["retry_pending"] = bool(d.get("retry_pending", 0))
        return d

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def get_all_documents(self, include_deleted: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM documents"
        if not include_deleted:
            sql += " WHERE status != 'deleted'"
        sql += " ORDER BY folder_path, file_name"
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_retry_pending_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE retry_pending = 1 AND status != 'deleted'"
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def upsert_document(
        self,
        *,
        doc_id: str,
        file_name: str,
        folder_path: str,
        mime_type: str,
        source: str = "gdrive",
        modified_time: str = "",
        md5_checksum: str = "",
        version: str = "",
        status: str = "indexed",
        chunk_count: int = 0,
        error_reason: str | None = None,
        retry_pending: bool = False,
    ) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_name, folder_path, mime_type, source,
                    modified_time, md5_checksum, version, status,
                    chunk_count, error_reason, updated_at, last_attempt_at, retry_pending
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    folder_path = excluded.folder_path,
                    mime_type = excluded.mime_type,
                    source = excluded.source,
                    modified_time = excluded.modified_time,
                    md5_checksum = excluded.md5_checksum,
                    version = excluded.version,
                    status = excluded.status,
                    chunk_count = excluded.chunk_count,
                    error_reason = excluded.error_reason,
                    updated_at = excluded.updated_at,
                    last_attempt_at = excluded.last_attempt_at,
                    retry_pending = excluded.retry_pending
                """,
                (
                    doc_id,
                    file_name,
                    folder_path,
                    mime_type,
                    source,
                    modified_time,
                    md5_checksum,
                    version,
                    status,
                    chunk_count,
                    error_reason,
                    now,
                    now,
                    1 if retry_pending else 0,
                ),
            )
            conn.commit()

    def record_failure(
        self,
        *,
        doc_id: str,
        file_name: str,
        folder_path: str,
        mime_type: str,
        source: str = "gdrive",
        error_reason: str,
        retry_pending: bool = True,
    ) -> None:
        """Mark latest sync attempt as failed WITHOUT altering last indexed checksum/version/timestamp."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT doc_id FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = 'failed',
                        error_reason = ?,
                        last_attempt_at = ?,
                        retry_pending = ?
                    WHERE doc_id = ?
                    """,
                    (error_reason, now, 1 if retry_pending else 0, doc_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, file_name, folder_path, mime_type, source,
                        modified_time, md5_checksum, version, status,
                        chunk_count, error_reason, updated_at, last_attempt_at, retry_pending
                    ) VALUES (?, ?, ?, ?, ?, '', '', '', 'failed', 0, ?, '', ?, ?)
                    """,
                    (
                        doc_id,
                        file_name,
                        folder_path,
                        mime_type,
                        source,
                        error_reason,
                        now,
                        1 if retry_pending else 0,
                    ),
                )
            conn.commit()

    def mark_deleted(self, doc_id: str) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'deleted',
                    chunk_count = 0,
                    error_reason = NULL,
                    retry_pending = 0,
                    updated_at = ?,
                    last_attempt_at = ?
                WHERE doc_id = ?
                """,
                (now, now, doc_id),
            )
            conn.commit()

    def clear_all_documents(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM documents")
            conn.execute("DELETE FROM sync_meta WHERE key = 'drive_page_token'")
            conn.commit()
