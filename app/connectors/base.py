"""Abstract connector types and Drive file metadata structures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


class ConnectorError(RuntimeError):
    """Raised when the external document source cannot be reached or authenticated."""


@dataclass(slots=True)
class RemoteFile:
    doc_id: str
    file_name: str
    mime_type: str
    folder_path: str
    source: str = "gdrive"
    modified_time: str = ""
    md5_checksum: str = ""
    version: str = ""
    size_bytes: int = 0
    trashed: bool = False
    web_view_link: str = ""


class DocumentConnector(ABC):
    """Interface for syncing documents from a remote source like Google Drive."""

    @abstractmethod
    def list_files(
        self,
        folder_id: str | None = None,
        folder_name: str | None = None,
    ) -> tuple[str, list[RemoteFile], str]:
        """Return (root_folder_id, files_in_subtree, current_change_token)."""

    @abstractmethod
    def list_changes(
        self,
        root_folder_id: str,
        page_token: str,
    ) -> tuple[list[RemoteFile], str]:
        """Return (changed_or_trashed_files, next_page_token)."""

    @abstractmethod
    def download_file(self, remote_file: RemoteFile) -> tuple[bytes, str]:
        """Download or export file content, returning (raw_bytes, effective_mime_type)."""

    def get_file_metadata(
        self,
        doc_id: str,
        root_folder_id: str,
    ) -> RemoteFile | None:
        """Fetch latest metadata for a single file inside root_folder_id (for retrying failed syncs)."""
        return None
