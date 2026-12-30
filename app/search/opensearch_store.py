"""OpenSearch vector + BM25 hybrid store with metadata filtering and incremental updates."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from opensearchpy import OpenSearch, helpers
from opensearchpy.exceptions import OpenSearchException

from app.config import Settings
from app.models import AskFilters


class VectorStoreError(RuntimeError):
    """Raised when OpenSearch is unreachable or returns an index/query error."""


def build_filter_clause(filters: AskFilters | None) -> dict[str, Any] | None:
    """Translate AskFilters into an OpenSearch bool filter clause."""
    must: list[dict[str, Any]] = []
    must_not: list[dict[str, Any]] = []

    if filters is None:
        must.append({"term": {"is_archived": False}})
    else:
        if not filters.include_archived and not (
            filters.folder and filters.folder.lower() == "archive"
        ) and not (
            filters.folders and any(f.lower() == "archive" for f in filters.folders)
        ):
            must.append({"term": {"is_archived": False}})

        if filters.folder:
            must.append(
                {
                    "bool": {
                        "should": [
                            {"term": {"folder_path": filters.folder}},
                            {"term": {"top_folder": filters.folder}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            )

        if filters.folders:
            must.append(
                {
                    "bool": {
                        "should": [
                            {"terms": {"folder_path": filters.folders}},
                            {"terms": {"top_folder": filters.folders}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            )

        if filters.exclude_folders:
            must_not.append(
                {
                    "bool": {
                        "should": [
                            {"terms": {"folder_path": filters.exclude_folders}},
                            {"terms": {"top_folder": filters.exclude_folders}},
                        ],
                        "minimum_should_match": 1,
                    }
                }
            )

        if filters.file_name:
            must.append({"term": {"file_name.keyword": filters.file_name}})
        if filters.doc_id:
            must.append({"term": {"doc_id": filters.doc_id}})
        if filters.mime_type:
            must.append({"term": {"mime_type": filters.mime_type}})
        if filters.access_level:
            must.append({"term": {"access_level": filters.access_level}})

    if not must and not must_not:
        return None
    clause: dict[str, Any] = {}
    if must:
        clause["filter"] = must
    if must_not:
        clause["must_not"] = must_not
    return {"bool": clause}


class OpenSearchStore:
    """Manages the OpenSearch k-NN + BM25 index for document chunks."""

    def __init__(self, settings: Settings, client: OpenSearch | None = None):
        self.settings = settings
        self.index_name = settings.opensearch_index
        self._client = client

    @property
    def client(self) -> OpenSearch:
        if self._client is None:
            kwargs: dict[str, Any] = {
                "hosts": [self.settings.opensearch_url],
                "use_ssl": self.settings.opensearch_url.startswith("https"),
                "verify_certs": False,
                "ssl_show_warn": False,
                "timeout": 30,
                "max_retries": 2,
                "retry_on_timeout": True,
            }
            if self.settings.opensearch_username:
                kwargs["http_auth"] = (
                    self.settings.opensearch_username,
                    self.settings.opensearch_password,
                )
            self._client = OpenSearch(**kwargs)
        return self._client

    def health_check(self) -> dict[str, Any]:
        try:
            info = self.client.cluster.health()
            return {"reachable": True, "status": info.get("status", "unknown")}
        except Exception as exc:
            return {"reachable": False, "status": "unreachable", "error": str(exc)}

    def index_mapping(self, dimension: int) -> dict[str, Any]:
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "knn.algo_param.ef_search": 100,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "source": {"type": "keyword"},
                    "folder_path": {"type": "keyword"},
                    "top_folder": {"type": "keyword"},
                    "mime_type": {"type": "keyword"},
                    "modified_time": {"type": "keyword"},
                    "version": {"type": "keyword"},
                    "access_level": {"type": "keyword"},
                    "is_archived": {"type": "boolean"},
                    "ocr_used": {"type": "boolean"},
                    "chunk_index": {"type": "integer"},
                    "page": {"type": "integer"},
                    "ingest_tag": {"type": "keyword"},
                    "section": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "chunk_text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                            "parameters": {"ef_construction": 128, "m": 16},
                        },
                    },
                }
            },
        }

    def ensure_index(self, dimension: int) -> None:
        try:
            exists = self.client.indices.exists(index=self.index_name)
            if not exists:
                self.client.indices.create(
                    index=self.index_name,
                    body=self.index_mapping(dimension),
                )
                return

            mapping = self.client.indices.get_mapping(index=self.index_name)
            props = mapping[self.index_name]["mappings"]["properties"]
            existing_dim = props.get("embedding", {}).get("dimension")
            if existing_dim and int(existing_dim) != int(dimension):
                doc_count = int(self.client.count(index=self.index_name).get("count", 0))
                if doc_count == 0:
                    # Safe to recreate when empty (zero indexed documents exist)
                    self.client.indices.delete(index=self.index_name)
                    self.client.indices.create(
                        index=self.index_name,
                        body=self.index_mapping(dimension),
                    )
                    return
                raise VectorStoreError(
                    f"Index '{self.index_name}' has embedding dimension {existing_dim} "
                    f"with {doc_count} indexed chunk(s), but current embedder produces {dimension}. "
                    "Run 'python -m scripts.migrate_opensearch_index' to re-embed and migrate safely."
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Cannot initialize OpenSearch index '{self.index_name}' at "
                f"{self.settings.opensearch_url}: {exc}"
            ) from exc

    def migrate_index_dimension(self, embedder: Any, batch_size: int = 32) -> dict[str, int | str]:
        """Safely re-embed existing chunks into a staging index before replacing an older-dim index."""
        target_dim = int(embedder.dimension)
        if not self.client.indices.exists(index=self.index_name):
            self.ensure_index(target_dim)
            return {"status": "created", "migrated_chunks": 0, "dimension": target_dim}

        mapping = self.client.indices.get_mapping(index=self.index_name)
        props = mapping[self.index_name]["mappings"]["properties"]
        existing_dim = int(props.get("embedding", {}).get("dimension") or 0)
        doc_count = int(self.client.count(index=self.index_name).get("count", 0))

        if existing_dim == target_dim:
            return {"status": "unchanged", "migrated_chunks": doc_count, "dimension": target_dim}
        if doc_count == 0:
            self.ensure_index(target_dim)
            return {"status": "recreated_empty", "migrated_chunks": 0, "dimension": target_dim}

        staging_index = f"{self.index_name}_staging_{target_dim}_{uuid.uuid4().hex[:8]}"
        self.client.indices.create(index=staging_index, body=self.index_mapping(target_dim))

        migrated = 0
        try:
            scroll_resp = self.client.search(
                index=self.index_name,
                scroll="2m",
                size=batch_size,
                body={"query": {"match_all": {}}, "_source": {"excludes": ["embedding"]}},
            )
            scroll_id = scroll_resp.get("_scroll_id")
            hits = scroll_resp.get("hits", {}).get("hits", [])

            while hits:
                sources = [h["_source"] for h in hits]
                vecs = embedder.embed_documents([s["chunk_text"] for s in sources])
                actions = [
                    {
                        "_op_type": "index",
                        "_index": staging_index,
                        "_id": h["_id"],
                        "_source": {**src, "embedding": vec},
                    }
                    for h, src, vec in zip(hits, sources, vecs)
                ]
                success, errors = helpers.bulk(
                    self.client, actions, refresh="wait_for", raise_on_error=False
                )
                if errors:
                    raise VectorStoreError(f"Staging migration bulk errors: {errors[:2]}")
                migrated += int(success)

                scroll_resp = self.client.scroll(scroll_id=scroll_id, scroll="2m")
                scroll_id = scroll_resp.get("_scroll_id")
                hits = scroll_resp.get("hits", {}).get("hits", [])

            if scroll_id:
                try:
                    self.client.clear_scroll(scroll_id=scroll_id)
                except Exception:
                    pass

            if migrated != doc_count:
                raise VectorStoreError(
                    f"Migration count mismatch: expected {doc_count}, staged {migrated}. Aborting swap."
                )

            # Staging index is verified complete; recreate main index at target_dim and copy from staging
            self.client.indices.delete(index=self.index_name)
            self.client.indices.create(index=self.index_name, body=self.index_mapping(target_dim))
            self.client.reindex(
                body={"source": {"index": staging_index}, "dest": {"index": self.index_name}},
                wait_for_completion=True,
                refresh=True,
            )
            self.client.indices.delete(index=staging_index)
            return {"status": "migrated", "migrated_chunks": migrated, "dimension": target_dim}
        except Exception:
            try:
                if self.client.indices.exists(index=staging_index):
                    self.client.indices.delete(index=staging_index)
            except Exception:
                pass
            raise

    def delete_by_doc_id(self, doc_id: str) -> int:
        try:
            if not self.client.indices.exists(index=self.index_name):
                return 0
            resp = self.client.delete_by_query(
                index=self.index_name,
                body={"query": {"term": {"doc_id": doc_id}}},
                refresh=True,
                conflicts="proceed",
            )
            return int(resp.get("deleted", 0))
        except Exception as exc:
            raise VectorStoreError(f"Failed deleting chunks for doc '{doc_id}': {exc}") from exc

    def upsert_document_chunks(
        self,
        doc_id: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            return 0

        self.ensure_index(len(embeddings[0]))
        ingest_tag = uuid.uuid4().hex[:12]

        actions = []
        for chunk, vec in zip(chunks, embeddings):
            doc = {**chunk, "ingest_tag": ingest_tag, "embedding": vec}
            actions.append(
                {
                    "_op_type": "index",
                    "_index": self.index_name,
                    "_id": f"{chunk['chunk_id']}::{ingest_tag}",
                    "_source": doc,
                }
            )

        try:
            success, errors = helpers.bulk(
                self.client,
                actions,
                refresh="wait_for",
                raise_on_error=False,
            )
            if errors:
                # Roll back only the partially written new generation, preserving prior chunks
                self.client.delete_by_query(
                    index=self.index_name,
                    body={
                        "query": {
                            "bool": {
                                "filter": [
                                    {"term": {"doc_id": doc_id}},
                                    {"term": {"ingest_tag": ingest_tag}},
                                ]
                            }
                        }
                    },
                    refresh=True,
                    conflicts="proceed",
                )
                raise VectorStoreError(f"OpenSearch bulk indexing errors: {errors[:2]}")

            # Only remove old chunks after the new generation is completely indexed
            self.client.delete_by_query(
                index=self.index_name,
                body={
                    "query": {
                        "bool": {
                            "filter": [{"term": {"doc_id": doc_id}}],
                            "must_not": [{"term": {"ingest_tag": ingest_tag}}],
                        }
                    }
                },
                refresh=True,
                conflicts="proceed",
            )
            return int(success)
        except VectorStoreError:
            raise
        except Exception as exc:
            try:
                self.client.delete_by_query(
                    index=self.index_name,
                    body={
                        "query": {
                            "bool": {
                                "filter": [
                                    {"term": {"doc_id": doc_id}},
                                    {"term": {"ingest_tag": ingest_tag}},
                                ]
                            }
                        }
                    },
                    refresh=True,
                    conflicts="proceed",
                )
            except Exception:
                pass
            raise VectorStoreError(f"OpenSearch bulk upsert failed: {exc}") from exc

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
        """Update file metadata in-place (for renames/moves without re-embedding)."""
        try:
            if not self.client.indices.exists(index=self.index_name):
                return 0
            resp = self.client.update_by_query(
                index=self.index_name,
                body={
                    "script": {
                        "source": (
                            "ctx._source.file_name = params.file_name;"
                            "ctx._source.folder_path = params.folder_path;"
                            "ctx._source.top_folder = params.top_folder;"
                            "ctx._source.access_level = params.access_level;"
                            "ctx._source.is_archived = params.is_archived;"
                            "ctx._source.modified_time = params.modified_time;"
                            "ctx._source.version = params.version;"
                        ),
                        "lang": "painless",
                        "params": {
                            "file_name": file_name,
                            "folder_path": folder_path,
                            "top_folder": top_folder,
                            "access_level": access_level,
                            "is_archived": is_archived,
                            "modified_time": modified_time,
                            "version": version,
                        },
                    },
                    "query": {"term": {"doc_id": doc_id}},
                },
                refresh=True,
                conflicts="proceed",
            )
            return int(resp.get("updated", 0))
        except Exception as exc:
            raise VectorStoreError(f"Failed updating metadata for '{doc_id}': {exc}") from exc

    def hybrid_search(
        self,
        *,
        query_text: str,
        query_vector: list[float],
        top_k: int = 6,
        filters: AskFilters | None = None,
    ) -> list[dict[str, Any]]:
        """Run filtered k-NN + BM25 via msearch and combine with Reciprocal Rank Fusion."""
        try:
            if not self.client.indices.exists(index=self.index_name):
                return []

            candidate_k = max(top_k * 4, 24)
            filter_clause = build_filter_clause(filters)

            knn_body: dict[str, Any] = {
                "vector": query_vector,
                "k": candidate_k,
            }
            if filter_clause:
                knn_body["filter"] = filter_clause

            knn_query = {
                "size": candidate_k,
                "_source": {"excludes": ["embedding"]},
                "query": {"knn": {"embedding": knn_body}},
            }

            bm25_must: list[dict[str, Any]] = [
                {
                    "multi_match": {
                        "query": query_text,
                        "fields": ["chunk_text^2", "section^1.5", "file_name^1.5"],
                        "type": "best_fields",
                    }
                }
            ]
            bm25_bool: dict[str, Any] = {"must": bm25_must}
            if filter_clause and "bool" in filter_clause:
                if "filter" in filter_clause["bool"]:
                    bm25_bool["filter"] = filter_clause["bool"]["filter"]
                if "must_not" in filter_clause["bool"]:
                    bm25_bool["must_not"] = filter_clause["bool"]["must_not"]

            bm25_query = {
                "size": candidate_k,
                "_source": {"excludes": ["embedding"]},
                "query": {"bool": bm25_bool},
            }

            body = [
                {"index": self.index_name},
                knn_query,
                {"index": self.index_name},
                bm25_query,
            ]
            resp = self.client.msearch(body=body)
        except OpenSearchException as exc:
            raise VectorStoreError(f"OpenSearch hybrid search failed: {exc}") from exc
        except Exception as exc:
            raise VectorStoreError(f"OpenSearch unreachable during search: {exc}") from exc

        responses = resp.get("responses", [])
        knn_hits = responses[0].get("hits", {}).get("hits", []) if len(responses) > 0 else []
        bm25_hits = responses[1].get("hits", {}).get("hits", []) if len(responses) > 1 else []

        rrf_k = 60.0
        merged: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(knn_hits, start=1):
            cid = hit["_id"]
            src = hit["_source"]
            # Lucene cosinesimil OpenSearch score = (1 + cos) / 2 in [0, 1] -> convert approx cos
            raw_knn = float(hit.get("_score") or 0.0)
            entry = merged.setdefault(
                cid,
                {
                    **src,
                    "chunk_id": cid,
                    "rrf_score": 0.0,
                    "vector_score": raw_knn,
                    "bm25_score": 0.0,
                },
            )
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            entry["vector_score"] = max(entry["vector_score"], raw_knn)

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["_id"]
            src = hit["_source"]
            raw_bm25 = float(hit.get("_score") or 0.0)
            entry = merged.setdefault(
                cid,
                {
                    **src,
                    "chunk_id": cid,
                    "rrf_score": 0.0,
                    "vector_score": 0.0,
                    "bm25_score": raw_bm25,
                },
            )
            entry["rrf_score"] += 1.0 / (rrf_k + rank)
            entry["bm25_score"] = max(entry["bm25_score"], raw_bm25)

        ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
        return ranked[:top_k]

    def reset_index(self) -> None:
        try:
            if self.client.indices.exists(index=self.index_name):
                self.client.indices.delete(index=self.index_name)
        except Exception as exc:
            raise VectorStoreError(f"Failed deleting index '{self.index_name}': {exc}") from exc

    async def aupsert_document_chunks(
        self,
        doc_id: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        return await asyncio.to_thread(self.upsert_document_chunks, doc_id, chunks, embeddings)

    async def adelete_by_doc_id(self, doc_id: str) -> int:
        return await asyncio.to_thread(self.delete_by_doc_id, doc_id)

    async def aupdate_document_metadata(self, **kwargs: Any) -> int:
        return await asyncio.to_thread(self.update_document_metadata, **kwargs)

    async def ahybrid_search(self, **kwargs: Any) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.hybrid_search, **kwargs)
