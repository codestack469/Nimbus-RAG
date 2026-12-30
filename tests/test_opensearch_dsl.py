"""Tests for OpenSearch index mapping, filter builder, safe upsert, and hybrid RRF scoring."""

from unittest.mock import MagicMock, patch
import pytest

from app.config import Settings
from app.models import AskFilters
from app.search.opensearch_store import OpenSearchStore, VectorStoreError, build_filter_clause


def test_build_filter_clause_defaults_exclude_archived():
    clause = build_filter_clause(None)
    assert clause == {"bool": {"filter": [{"term": {"is_archived": False}}]}}


def test_build_filter_clause_folder_and_exclusions():
    flt = AskFilters(
        folder="Policies",
        exclude_folders=["Restricted"],
        access_level="internal",
        include_archived=False,
    )
    clause = build_filter_clause(flt)
    assert "filter" in clause["bool"]
    assert "must_not" in clause["bool"]
    assert {"term": {"access_level": "internal"}} in clause["bool"]["filter"]


def test_build_filter_clause_explicit_archive_folder_allows_archive():
    flt = AskFilters(folder="Archive")
    clause = build_filter_clause(flt)
    terms = clause["bool"]["filter"]
    assert {"term": {"is_archived": False}} not in terms


def test_hybrid_search_rrf_fuses_knn_and_bm25():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.msearch.return_value = {
        "responses": [
            {
                "hits": {
                    "hits": [
                        {
                            "_id": "c1",
                            "_score": 0.91,
                            "_source": {
                                "doc_id": "d1",
                                "file_name": "Refund_Policy.pdf",
                                "folder_path": "Policies",
                                "chunk_text": "Refund within 14 days",
                            },
                        },
                        {
                            "_id": "c2",
                            "_score": 0.72,
                            "_source": {
                                "doc_id": "d2",
                                "file_name": "Handbook.pdf",
                                "folder_path": "HR",
                                "chunk_text": "Dress code",
                            },
                        },
                    ]
                }
            },
            {
                "hits": {
                    "hits": [
                        {
                            "_id": "c1",
                            "_score": 6.4,
                            "_source": {
                                "doc_id": "d1",
                                "file_name": "Refund_Policy.pdf",
                                "folder_path": "Policies",
                                "chunk_text": "Refund within 14 days",
                            },
                        }
                    ]
                }
            },
        ]
    }

    store = OpenSearchStore(Settings(), client=mock_client)
    hits = store.hybrid_search(
        query_text="refund policy",
        query_vector=[0.1, 0.2, 0.3],
        top_k=2,
        filters=None,
    )
    assert len(hits) == 2
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["rrf_score"] > hits[1]["rrf_score"]
    assert hits[0]["vector_score"] == 0.91
    assert hits[0]["bm25_score"] == 6.4


def test_upsert_document_chunks_preserves_old_chunks_on_bulk_error():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "nimbus_chunks": {"mappings": {"properties": {"embedding": {"dimension": 3}}}}
    }
    store = OpenSearchStore(Settings(), client=mock_client)

    chunks = [{"chunk_id": "d1::c0000", "doc_id": "d1", "chunk_text": "new"}]
    vecs = [[0.1, 0.2, 0.3]]

    with (
        patch("app.search.opensearch_store.helpers.bulk", return_value=(0, [{"error": "boom"}])),
        pytest.raises(VectorStoreError, match="bulk indexing errors"),
    ):
        store.upsert_document_chunks("d1", chunks, vecs)

    # Should only roll back the failed ingest_tag, never delete all chunks for doc_id
    mock_client.delete_by_query.assert_called_once()
    q_body = mock_client.delete_by_query.call_args.kwargs["body"]["query"]
    assert "must_not" not in q_body["bool"]
    assert len(q_body["bool"]["filter"]) == 2  # doc_id + ingest_tag


def test_upsert_document_chunks_deletes_old_tag_only_after_success():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "nimbus_chunks": {"mappings": {"properties": {"embedding": {"dimension": 3}}}}
    }
    store = OpenSearchStore(Settings(), client=mock_client)

    chunks = [{"chunk_id": "d1::c0000", "doc_id": "d1", "chunk_text": "new"}]
    vecs = [[0.1, 0.2, 0.3]]

    with patch("app.search.opensearch_store.helpers.bulk", return_value=(1, [])):
        count = store.upsert_document_chunks("d1", chunks, vecs)

    assert count == 1
    mock_client.delete_by_query.assert_called_once()
    q_body = mock_client.delete_by_query.call_args.kwargs["body"]["query"]
    assert q_body["bool"]["filter"] == [{"term": {"doc_id": "d1"}}]
    assert "ingest_tag" in q_body["bool"]["must_not"][0]["term"]


def test_ensure_index_recreates_empty_mismatched_dimension_index():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "nimbus_chunks": {"mappings": {"properties": {"embedding": {"dimension": 1536}}}}
    }
    mock_client.count.return_value = {"count": 0}
    store = OpenSearchStore(Settings(), client=mock_client)

    store.ensure_index(1024)
    mock_client.indices.delete.assert_called_once_with(index="nimbus_chunks")
    mock_client.indices.create.assert_called_once()
    created_dim = mock_client.indices.create.call_args.kwargs["body"]["mappings"]["properties"]["embedding"]["dimension"]
    assert created_dim == 1024


def test_ensure_index_refuses_to_delete_non_empty_mismatched_index():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "nimbus_chunks": {"mappings": {"properties": {"embedding": {"dimension": 1536}}}}
    }
    mock_client.count.return_value = {"count": 42}
    store = OpenSearchStore(Settings(), client=mock_client)

    with pytest.raises(VectorStoreError, match="42 indexed chunk\\(s\\)"):
        store.ensure_index(1024)
    mock_client.indices.delete.assert_not_called()


def test_migrate_index_dimension_reembeds_via_staging_index():
    mock_client = MagicMock()
    mock_client.indices.exists.return_value = True
    mock_client.indices.get_mapping.return_value = {
        "nimbus_chunks": {"mappings": {"properties": {"embedding": {"dimension": 1536}}}}
    }
    mock_client.count.return_value = {"count": 2}
    mock_client.search.return_value = {
        "_scroll_id": "scr1",
        "hits": {
            "hits": [
                {"_id": "c1", "_source": {"doc_id": "d1", "chunk_text": "alpha"}},
                {"_id": "c2", "_source": {"doc_id": "d1", "chunk_text": "beta"}},
            ]
        },
    }
    mock_client.scroll.return_value = {"_scroll_id": "scr1", "hits": {"hits": []}}

    fake_embedder = MagicMock(dimension=1024)
    fake_embedder.embed_documents.return_value = [[0.1] * 1024, [0.2] * 1024]

    store = OpenSearchStore(Settings(), client=mock_client)
    with patch("app.search.opensearch_store.helpers.bulk", return_value=(2, [])):
        res = store.migrate_index_dimension(fake_embedder)

    assert res["status"] == "migrated"
    assert res["migrated_chunks"] == 2
    assert res["dimension"] == 1024
    mock_client.reindex.assert_called_once()
    # Main index deleted only after staging succeeded, then staging cleaned up
    assert mock_client.indices.delete.call_count == 2
