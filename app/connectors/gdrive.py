"""Google Drive connector supporting Service Account and OAuth2 + incremental Changes API."""

from __future__ import annotations

import io
import logging
import os
import random
import re
import ssl
import threading
import time
from typing import Any

import httplib2
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google_auth_httplib2 import AuthorizedHttp
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from app.config import Settings
from app.connectors.base import ConnectorError, DocumentConnector, RemoteFile

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

EXPORT_MAP = {
    GOOGLE_DOC_MIME: DOCX_MIME,
    GOOGLE_SHEET_MIME: "text/csv",
}

FILE_FIELDS = (
    "id, name, mimeType, parents, modifiedTime, md5Checksum, "
    "version, size, trashed, webViewLink"
)

RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
TRANSIENT_DOWNLOAD_ERRORS = (
    ssl.SSLError,
    httplib2.HttpLib2Error,
    OSError,
    TimeoutError,
    ConnectionError,
)


class GoogleDriveConnector(DocumentConnector):
    """Connects to Google Drive via Service Account or OAuth2 and tracks incremental changes."""

    def __init__(self, settings: Settings, max_download_retries: int = 3):
        self.settings = settings
        self.max_download_retries = max(1, max_download_retries)
        self._creds: Any | None = None
        self._auth_lock = threading.Lock()
        self._thread_local = threading.local()

    def _get_credentials(self):
        """Load and refresh Google credentials once under a lock (thread-safe)."""
        with self._auth_lock:
            if self._creds is not None and getattr(self._creds, "valid", False):
                return self._creds

            sa_path = self.settings.google_service_account_file
            if sa_path and os.path.exists(sa_path):
                self._creds = service_account.Credentials.from_service_account_file(
                    sa_path, scopes=SCOPES
                )
                return self._creds

            token_path = self.settings.google_oauth_token_file
            client_secrets = self.settings.google_oauth_client_secrets
            creds: Credentials | None = self._creds

            if creds is None and token_path and os.path.exists(token_path):
                creds = Credentials.from_authorized_user_file(token_path, SCOPES)

            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    try:
                        creds.refresh(Request())
                    except Exception as exc:
                        raise ConnectorError(f"Failed to refresh Google OAuth token: {exc}") from exc
                elif client_secrets and os.path.exists(client_secrets):
                    try:
                        flow = InstalledAppFlow.from_client_secrets_file(client_secrets, SCOPES)
                        creds = flow.run_local_server(port=0)
                    except Exception as exc:
                        raise ConnectorError(
                            "OAuth browser flow could not complete in this environment. "
                            f"Generate {token_path} locally or provide {sa_path}: {exc}"
                        ) from exc
                else:
                    raise ConnectorError(
                        "Google Drive credentials not found. Provide either "
                        f"'{sa_path}' (Service Account) or '{client_secrets}' / '{token_path}' (OAuth2)."
                    )

                if token_path:
                    os.makedirs(os.path.dirname(token_path) or ".", exist_ok=True)
                    with open(token_path, "w", encoding="utf-8") as f:
                        f.write(creds.to_json())

            self._creds = creds
            return self._creds

    def _build_thread_service(self):
        """Build a thread-local Drive client with its own httplib2.Http SSL connection pool."""
        creds = self._get_credentials()
        http = AuthorizedHttp(creds, http=httplib2.Http(timeout=60))
        return build("drive", "v3", http=http, cache_discovery=False)

    @property
    def service(self):
        svc = getattr(self._thread_local, "service", None)
        if svc is None:
            svc = self._build_thread_service()
            self._thread_local.service = svc
        return svc

    def _reset_thread_service(self) -> None:
        """Discard the current thread's Drive client and close its HTTP connections."""
        svc = getattr(self._thread_local, "service", None)
        if svc is not None:
            http = getattr(svc, "_http", None)
            inner_http = getattr(http, "http", http)
            connections = getattr(inner_http, "connections", None)
            if isinstance(connections, dict):
                for conn in connections.values():
                    try:
                        conn.close()
                    except Exception:
                        pass
                connections.clear()
        self._thread_local.service = None

    @staticmethod
    def _extract_folder_id(value: str) -> str:
        """Accept either a raw Drive folder ID or a full https://drive.google.com/drive/folders/<id> URL."""
        val = value.strip()
        m = re.search(r"/folders/([A-Za-z0-9_-]+)", val)
        if m:
            return m.group(1)
        m = re.search(r"[?&]id=([A-Za-z0-9_-]+)", val)
        if m:
            return m.group(1)
        return val

    def _resolve_root_folder(self, folder_id: str | None, folder_name: str | None) -> str:
        fid = self._extract_folder_id(folder_id or self.settings.google_drive_folder_id or "")
        if fid:
            return fid

        fname = (folder_name or self.settings.google_drive_folder_name or "").strip()
        if not fname:
            return "root"

        if "drive.google.com" in fname:
            return self._extract_folder_id(fname)

        safe_name = fname.replace("'", "\\'")
        try:
            resp = self._execute_with_retries(
                lambda svc: svc.files().list(
                    q=(
                        f"name = '{safe_name}' and "
                        f"mimeType = '{GOOGLE_FOLDER_MIME}' and trashed = false"
                    ),
                    spaces="drive",
                    fields="files(id, name)",
                    pageSize=10,
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                ),
                label=f"folder lookup '{fname}'",
            )
        except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
            raise ConnectorError(f"Drive folder lookup failed: {exc}") from exc

        matches = resp.get("files", [])
        if matches:
            return matches[0]["id"]

        # Fallback: case-insensitive & space/underscore/hyphen-insensitive lookup across visible folders
        norm = lambda s: re.sub(r"[\s_-]+", "", s.lower())
        target_norm = norm(fname)
        try:
            all_folders = self._execute_with_retries(
                lambda svc: svc.files().list(
                    q=f"mimeType = '{GOOGLE_FOLDER_MIME}' and trashed = false",
                    spaces="drive",
                    fields="files(id, name)",
                    pageSize=100,
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                ),
                label="list visible folders",
            ).get("files", [])
        except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
            raise ConnectorError(f"Drive folder lookup failed: {exc}") from exc

        for f in all_folders:
            if norm(f.get("name", "")) == target_norm:
                return f["id"]

        visible = ", ".join(f"'{f['name']}'" for f in all_folders[:10]) or "none"
        raise ConnectorError(
            f"Google Drive folder '{fname}' not found. Visible folders: [{visible}]. "
            "If using a Service Account, share the folder with its client_email, "
            "or paste the folder ID/URL into GOOGLE_DRIVE_FOLDER_ID."
        )

    def _list_children(self, folder_id: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            try:
                resp = self._execute_with_retries(
                    lambda svc, pt=page_token: svc.files().list(
                        q=f"'{folder_id}' in parents and trashed = false",
                        spaces="drive",
                        fields=f"nextPageToken, files({FILE_FIELDS})",
                        pageSize=200,
                        pageToken=pt,
                        includeItemsFromAllDrives=True,
                        supportsAllDrives=True,
                    ),
                    label=f"list folder '{folder_id}'",
                )
            except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
                raise ConnectorError(f"Failed listing Drive folder '{folder_id}': {exc}") from exc

            items.extend(resp.get("files", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return items

    def get_start_page_token(self) -> str:
        try:
            resp = self._execute_with_retries(
                lambda svc: svc.changes().getStartPageToken(supportsAllDrives=True),
                label="getStartPageToken",
            )
            return resp["startPageToken"]
        except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
            raise ConnectorError(f"Failed getting Drive startPageToken: {exc}") from exc

    def _to_remote_file(self, item: dict[str, Any], folder_path: str, trashed: bool = False) -> RemoteFile:
        return RemoteFile(
            doc_id=item["id"],
            file_name=item["name"],
            mime_type=item.get("mimeType", "application/octet-stream"),
            folder_path=folder_path,
            source="gdrive",
            modified_time=item.get("modifiedTime", ""),
            md5_checksum=item.get("md5Checksum", ""),
            version=str(item.get("version", "")),
            size_bytes=int(item.get("size") or 0),
            trashed=trashed or bool(item.get("trashed", False)),
            web_view_link=item.get("webViewLink", ""),
        )

    def list_files(
        self,
        folder_id: str | None = None,
        folder_name: str | None = None,
    ) -> tuple[str, list[RemoteFile], str]:
        root_id = self._resolve_root_folder(folder_id, folder_name)
        token = self.get_start_page_token()

        collected: list[RemoteFile] = []
        queue: list[tuple[str, str]] = [(root_id, "")]
        visited_folders: set[str] = set()

        while queue:
            curr_id, curr_path = queue.pop(0)
            if curr_id in visited_folders:
                continue
            visited_folders.add(curr_id)

            for item in self._list_children(curr_id):
                if item.get("mimeType") == GOOGLE_FOLDER_MIME:
                    sub_path = f"{curr_path}/{item['name']}" if curr_path else item["name"]
                    queue.append((item["id"], sub_path))
                else:
                    collected.append(self._to_remote_file(item, curr_path or "root"))

        return root_id, collected, token

    def _resolve_folder_path(
        self,
        parents: list[str] | None,
        root_folder_id: str,
        folder_cache: dict[str, tuple[str, list[str]]],
    ) -> tuple[bool, str]:
        """Walk parent chain up to root_folder_id to check membership and build folder_path."""
        if not parents:
            return False, ""
        curr = parents[0]
        parts: list[str] = []
        seen: set[str] = set()

        while curr and curr not in seen:
            seen.add(curr)
            if curr == root_folder_id:
                return True, "/".join(reversed(parts)) or "root"
            if curr not in folder_cache:
                try:
                    meta = self._execute_with_retries(
                        lambda svc, fid=curr: svc.files().get(
                            fileId=fid,
                            fields="id, name, parents, trashed",
                            supportsAllDrives=True,
                        ),
                        label=f"folder metadata '{curr}'",
                    )
                except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS):
                    return False, ""
                if meta.get("trashed"):
                    return False, ""
                folder_cache[curr] = (meta.get("name", ""), meta.get("parents", []))

            name, up_parents = folder_cache[curr]
            if name:
                parts.append(name)
            curr = up_parents[0] if up_parents else ""

        return False, ""

    def list_changes(
        self,
        root_folder_id: str,
        page_token: str,
    ) -> tuple[list[RemoteFile], str]:
        changed: list[RemoteFile] = []
        token = page_token
        folder_cache: dict[str, tuple[str, list[str]]] = {}

        while True:
            try:
                resp = self._execute_with_retries(
                    lambda svc, pt=token: svc.changes().list(
                        pageToken=pt,
                        spaces="drive",
                        includeRemoved=True,
                        includeItemsFromAllDrives=True,
                        supportsAllDrives=True,
                        fields=f"nextPageToken, newStartPageToken, changes(fileId, removed, file({FILE_FIELDS}, parents))",
                    ),
                    label="list_changes",
                )
            except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
                raise ConnectorError(f"Failed fetching Drive changes: {exc}") from exc

            for ch in resp.get("changes", []):
                fid = ch.get("fileId")
                file_obj = ch.get("file") or {}
                if file_obj.get("mimeType") == GOOGLE_FOLDER_MIME:
                    continue

                if ch.get("removed") or file_obj.get("trashed"):
                    changed.append(
                        RemoteFile(
                            doc_id=fid,
                            file_name=file_obj.get("name", fid),
                            mime_type=file_obj.get("mimeType", ""),
                            folder_path="",
                            trashed=True,
                        )
                    )
                    continue

                in_subtree, folder_path = self._resolve_folder_path(
                    file_obj.get("parents"), root_folder_id, folder_cache
                )
                if in_subtree:
                    changed.append(self._to_remote_file(file_obj, folder_path))
                elif fid:
                    # File may have been moved out of the watched folder; mark trashed so sync removes it if tracked
                    changed.append(
                        RemoteFile(
                            doc_id=fid,
                            file_name=file_obj.get("name", fid),
                            mime_type=file_obj.get("mimeType", ""),
                            folder_path="",
                            trashed=True,
                        )
                    )

            if "nextPageToken" in resp:
                token = resp["nextPageToken"]
            else:
                new_token = resp.get("newStartPageToken", token)
                return changed, new_token

    @staticmethod
    def _is_retryable_http_error(exc: HttpError) -> bool:
        status = getattr(getattr(exc, "resp", None), "status", None)
        return status in RETRYABLE_HTTP_STATUSES

    def _retry_op(self, label: str, op_fn):
        """Run a Drive operation with bounded exponential backoff and connection reset on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_download_retries + 1):
            try:
                return op_fn(self.service)
            except TRANSIENT_DOWNLOAD_ERRORS as exc:
                last_exc = exc
                self._reset_thread_service()
                logger.warning(
                    "Transient Drive error during %s (attempt %d/%d): %s",
                    label,
                    attempt,
                    self.max_download_retries,
                    exc,
                )
            except HttpError as exc:
                if not self._is_retryable_http_error(exc):
                    raise
                last_exc = exc
                logger.warning(
                    "Retryable Drive HTTP %s during %s (attempt %d/%d)",
                    getattr(getattr(exc, "resp", None), "status", "?"),
                    label,
                    attempt,
                    self.max_download_retries,
                )

            if attempt < self.max_download_retries:
                delay = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _execute_with_retries(self, request_builder, label: str = "API request"):
        return self._retry_op(label, lambda svc: request_builder(svc).execute())

    def get_file_metadata(self, doc_id: str, root_folder_id: str) -> RemoteFile | None:
        """Fetch current Drive metadata for a single doc_id (used to retry failed syncs)."""
        try:
            item = self._execute_with_retries(
                lambda svc: svc.files().get(
                    fileId=doc_id,
                    fields=f"{FILE_FIELDS}, parents",
                    supportsAllDrives=True,
                ),
                label=f"metadata '{doc_id}'",
            )
        except HttpError as exc:
            status = getattr(getattr(exc, "resp", None), "status", None)
            if status == 404:
                return RemoteFile(
                    doc_id=doc_id,
                    file_name=doc_id,
                    mime_type="",
                    folder_path="",
                    trashed=True,
                )
            raise ConnectorError(f"Failed fetching metadata for '{doc_id}': {exc}") from exc
        except TRANSIENT_DOWNLOAD_ERRORS as exc:
            raise ConnectorError(f"Failed fetching metadata for '{doc_id}': {exc}") from exc

        if item.get("trashed"):
            return self._to_remote_file(item, "", trashed=True)

        folder_cache: dict[str, tuple[str, list[str]]] = {}
        in_subtree, folder_path = self._resolve_folder_path(
            item.get("parents"), root_folder_id, folder_cache
        )
        if not in_subtree:
            return self._to_remote_file(item, "", trashed=True)
        return self._to_remote_file(item, folder_path)

    def _download_stream(self, svc, request_builder) -> bytes:
        buf = io.BytesIO()
        req = request_builder(svc)
        downloader = MediaIoBaseDownload(buf, req)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=3)
        return buf.getvalue()

    def _run_download_with_retries(self, remote_file: RemoteFile, request_builder) -> bytes:
        return self._retry_op(
            f"download '{remote_file.file_name}' ({remote_file.doc_id})",
            lambda svc: self._download_stream(svc, request_builder),
        )

    def download_file(self, remote_file: RemoteFile) -> tuple[bytes, str]:
        mime = remote_file.mime_type

        if mime in EXPORT_MAP:
            target_mime = EXPORT_MAP[mime]
            try:
                data = self._run_download_with_retries(
                    remote_file,
                    lambda svc: svc.files().export_media(
                        fileId=remote_file.doc_id, mimeType=target_mime
                    ),
                )
                return data, target_mime
            except HttpError as exc:
                # Fallback: if Google Docs DOCX export hits size/permission quirks, try text/plain export
                if mime == GOOGLE_DOC_MIME and not self._is_retryable_http_error(exc):
                    try:
                        data = self._run_download_with_retries(
                            remote_file,
                            lambda svc: svc.files().export_media(
                                fileId=remote_file.doc_id, mimeType="text/plain"
                            ),
                        )
                        return data, "text/plain"
                    except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as fallback_exc:
                        raise ConnectorError(
                            f"Failed exporting Google Doc '{remote_file.file_name}' ({remote_file.doc_id}): {fallback_exc}"
                        ) from fallback_exc
                raise ConnectorError(
                    f"Failed exporting '{remote_file.file_name}' ({remote_file.doc_id}): {exc}"
                ) from exc
            except TRANSIENT_DOWNLOAD_ERRORS as exc:
                raise ConnectorError(
                    f"Failed exporting '{remote_file.file_name}' ({remote_file.doc_id}) after {self.max_download_retries} attempts: {exc}"
                ) from exc

        try:
            data = self._run_download_with_retries(
                remote_file,
                lambda svc: svc.files().get_media(
                    fileId=remote_file.doc_id, supportsAllDrives=True
                ),
            )
            return data, mime
        except (HttpError, *TRANSIENT_DOWNLOAD_ERRORS) as exc:
            raise ConnectorError(
                f"Failed downloading '{remote_file.file_name}' ({remote_file.doc_id}): {exc}"
            ) from exc
