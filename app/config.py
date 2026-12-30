"""Application settings via environment variables and .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Google Drive auth & target folder
    google_service_account_file: str = "credentials/service_account.json"
    google_oauth_client_secrets: str = "credentials/client_secrets.json"
    google_oauth_token_file: str = "credentials/token.json"
    google_drive_folder_id: str = ""
    google_drive_folder_name: str = "Nimbus_RAG_Test"

    # Embedding provider: ollama | openai | fake
    embedding_provider: str = "ollama"
    openai_api_key: str = ""
    openai_embed_model: str = "text-embedding-3-small"
    openai_embed_dim: int = 1536
    fake_embed_dim: int = 256

    # LLM provider: ollama | openai | groq | fake
    llm_provider: str = "ollama"
    openai_chat_model: str = "gpt-4o-mini"
    groq_api_key: str = ""
    groq_chat_model: str = "llama-3.3-70b-versatile"

    # Local Ollama embeddings & chat
    ollama_url: str = "http://localhost:11434"
    ollama_embed_model: str = "mxbai-embed-large"
    ollama_embed_dim: int = 1024
    ollama_chat_model: str = "llama3.2"

    # OpenSearch
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "nimbus_chunks"
    opensearch_username: str = ""
    opensearch_password: str = ""

    # Processing, retrieval, caching
    chunk_target_words: int = 180
    chunk_overlap_words: int = 35
    top_k: int = 6
    min_score_threshold: float = 0.012  # RRF scores are typically ~0.015-0.033; min_vector_sim gates semantic match
    min_vector_sim: float = 0.25
    enable_ocr: bool = True
    cache_ttl_seconds: int = 600
    cache_max_size: int = 256

    # Storage & concurrency
    data_dir: str = "data"
    sync_db_path: str = "data/sync_state.db"
    raw_files_dir: str = "data/raw"
    sync_concurrency: int = 4

    @property
    def embed_dimension(self) -> int:
        prov = self.embedding_provider.lower()
        if prov == "openai":
            return self.openai_embed_dim
        if prov == "ollama":
            return self.ollama_embed_dim
        return self.fake_embed_dim


@lru_cache
def get_settings() -> Settings:
    return Settings()
