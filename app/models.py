"""Pydantic request/response models and shared domain schemas."""

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class SyncRequest(BaseModel):
    folder_id: str | None = Field(default=None, description="Override Drive folder ID")
    folder_name: str | None = Field(default=None, description="Override Drive folder name")
    force_full_sync: bool = Field(default=False, description="Ignore sync state and re-index all files")
    async_mode: bool = Field(default=False, description="Run sync in background and return job_id (202)")


class SyncFileReport(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    action: Literal["added", "updated", "renamed", "deleted", "unchanged", "skipped", "failed"]
    chunks: int = 0
    reason: str | None = None


class SyncResponse(BaseModel):
    status: Literal["completed", "queued", "running", "failed"]
    job_id: str | None = None
    sync_mode: Literal["full", "incremental"] = "incremental"
    added: int = 0
    updated: int = 0
    renamed: int = 0
    deleted: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    total_chunks_indexed: int = 0
    index_epoch: int = 0
    duration_ms: int = 0
    files: list[SyncFileReport] = Field(default_factory=list)
    error: str | None = None


class AskFilters(BaseModel):
    folder: str | None = Field(default=None, description="Exact top/sub-folder match, e.g. 'Policies'")
    folders: list[str] | None = Field(default=None, description="Match any folder in list")
    exclude_folders: list[str] | None = Field(default=None, description="Exclude folders, e.g. ['Archive', 'Restricted']")
    file_name: str | None = Field(default=None, description="Exact file name filter")
    doc_id: str | None = Field(default=None, description="Restrict search to a specific Drive file ID")
    mime_type: str | None = Field(default=None, description="Filter by source MIME type")
    access_level: Literal["internal", "restricted"] | None = Field(default=None)
    include_archived: bool = Field(default=False, description="Include documents inside Archive/ folders")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: AskFilters | None = None
    use_cache: bool = True

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("query must contain at least 2 non-whitespace characters")
        return cleaned


class Citation(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    source: str = "gdrive"
    page: int | None = None
    section: str | None = None
    score: float
    vector_score: float | None = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = True
    cached: bool = False
    filters_applied: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    doc_id: str
    file_name: str
    folder_path: str
    mime_type: str
    source: str = "gdrive"
    status: str
    chunk_count: int = 0
    modified_time: str | None = None
    version: str | None = None
    error_reason: str | None = None
    updated_at: str | None = None
    last_attempt_at: str | None = None
    retry_pending: bool = False
