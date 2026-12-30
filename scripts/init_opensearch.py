"""Initialize the OpenSearch k-NN index (waits for cluster health)."""

import time
from app.config import get_settings
from app.search.opensearch_store import OpenSearchStore


def main() -> None:
    settings = get_settings()
    store = OpenSearchStore(settings)

    for attempt in range(1, 31):
        health = store.health_check()
        if health.get("reachable"):
            print(f"OpenSearch reachable ({health.get('status')}) on attempt {attempt}")
            break
        print(f"Waiting for OpenSearch ({attempt}/30)...")
        time.sleep(2)
    else:
        raise RuntimeError(f"OpenSearch unreachable at {settings.opensearch_url}")

    store.ensure_index(settings.embed_dimension)
    print(f"Index '{settings.opensearch_index}' ready (dim={settings.embed_dimension})")


if __name__ == "__main__":
    main()
