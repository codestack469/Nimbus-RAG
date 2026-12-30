"""Batch embedding layer supporting local Ollama, OpenAI, and deterministic offline test mode."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Iterable

import httpx
from openai import OpenAI

from app.config import Settings


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails, dimensions mismatch, or config is missing."""


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "get", "how", "if", "in", "is", "it", "many", "of", "on", "or",
    "our", "should", "that", "the", "to", "what", "when", "where", "which",
    "who", "why", "with",
}


def _fake_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    ]
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        idx = int(hashlib.md5(bg.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 0.7
    return _l2_normalize(vec)


def _batches(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _ollama_prefix(model_name: str, is_query: bool) -> str:
    m = model_name.lower()
    if "nomic" in m:
        return "search_query: " if is_query else "search_document: "
    if "mxbai-embed-large" in m:
        return "Represent this sentence for searching relevant passages: " if is_query else ""
    return ""


class Embedder:
    """Batch text embedder with provider abstraction and normalized vectors."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.embedding_provider.lower().strip()
        self._openai_client: OpenAI | None = None

    @property
    def dimension(self) -> int:
        return self.settings.embed_dimension

    @property
    def model_name(self) -> str:
        if self.provider == "openai":
            return self.settings.openai_embed_model
        if self.provider == "ollama":
            return self.settings.ollama_embed_model
        return "fake-hash"

    def _get_openai(self) -> OpenAI:
        if not self.settings.openai_api_key:
            raise EmbeddingError(
                "OPENAI_API_KEY is missing. Set it in .env or set EMBEDDING_PROVIDER=ollama."
            )
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self.settings.openai_api_key, timeout=60.0)
        return self._openai_client

    def _validate_batch_vectors(self, vectors: list[list[float]], expected_count: int) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embeddings from '{self.provider}/{self.model_name}', "
                f"got {len(vectors)}."
            )
        expected_dim = self.dimension
        out: list[list[float]] = []
        for vec in vectors:
            floats = [float(x) for x in vec]
            if len(floats) != expected_dim:
                raise EmbeddingError(
                    f"Embedding dimension mismatch for '{self.provider}/{self.model_name}': "
                    f"configured dimension={expected_dim}, model returned {len(floats)}."
                )
            out.append(_l2_normalize(floats))
        return out

    def _embed_ollama_batch(self, batch: list[str], *, is_query: bool) -> list[list[float]]:
        prefix = _ollama_prefix(self.settings.ollama_embed_model, is_query=is_query)
        inputs = [prefix + (t.replace("\x00", " ").strip() or " ") for t in batch]
        url = f"{self.settings.ollama_url.rstrip('/')}/api/embed"
        try:
            r = httpx.post(
                url,
                json={"model": self.settings.ollama_embed_model, "input": inputs},
                timeout=120.0,
            )
            r.raise_for_status()
            payload = r.json()
            raw_vecs = payload["embeddings"]
        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                f"Ollama embedding request timed out at {url} for model '{self.settings.ollama_embed_model}'."
            ) from exc
        except httpx.RequestError as exc:
            raise EmbeddingError(
                f"Ollama is unreachable at {url}. Ensure Ollama is running on the host: {exc}"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = ""
            try:
                detail = exc.response.json().get("error", "")
            except Exception:
                detail = exc.response.text[:200]
            raise EmbeddingError(
                f"Ollama embedding failed ({exc.response.status_code}) for model "
                f"'{self.settings.ollama_embed_model}': {detail or exc}"
            ) from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise EmbeddingError(f"Unexpected response payload from Ollama {url}: {exc}") from exc

        return self._validate_batch_vectors(raw_vecs, len(batch))

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []

        if self.provider == "fake":
            return [_fake_embed(t, self.dimension) for t in texts]

        if self.provider == "openai":
            client = self._get_openai()
            out: list[list[float]] = []
            try:
                for batch in _batches(texts, 64):
                    cleaned = [t.replace("\x00", " ").strip() or " " for t in batch]
                    resp = client.embeddings.create(
                        model=self.settings.openai_embed_model,
                        input=cleaned,
                    )
                    out.extend(
                        self._validate_batch_vectors(
                            [list(item.embedding) for item in resp.data],
                            len(batch),
                        )
                    )
                return out
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(f"OpenAI embedding failed: {exc}") from exc

        if self.provider == "ollama":
            out = []
            for batch in _batches(texts, 16):
                out.extend(self._embed_ollama_batch(batch, is_query=is_query))
            return out

        raise EmbeddingError(f"Unsupported EMBEDDING_PROVIDER: '{self.settings.embedding_provider}'")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_texts(texts, is_query=False)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query], is_query=True)[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, query: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, query)
