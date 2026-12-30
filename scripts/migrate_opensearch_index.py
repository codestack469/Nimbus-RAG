"""Safely migrate OpenSearch k-NN index dimension by re-embedding via staging index."""

from app.config import get_settings
from app.embedding.embedder import Embedder
from app.search.opensearch_store import OpenSearchStore


def main() -> None:
    settings = get_settings()
    embedder = Embedder(settings)
    store = OpenSearchStore(settings)
    result = store.migrate_index_dimension(embedder)
    print("Migration result:", result)


if __name__ == "__main__":
    main()
