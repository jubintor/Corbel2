"""Modular adapter protocols and deterministic dummy/production factories for Corbel v17.

Default mode (`CORBEL_ADAPTER_MODE=dummy`) runs with zero GPU, network, or API keys
for rapid local development and pytest verification. Flip to `CORBEL_ADAPTER_MODE=production`
to wire real embeddings, LLMs, Qdrant, Redis Stack, Docling v2 2B, and web search.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class AdapterSettings:
    mode: str = "dummy"  # "dummy" | "production"
    postgres_dsn: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "corbel_chunks"
    redis_url: str = "redis://localhost:6379/0"
    docling_serve_url: str = "http://localhost:5001"
    docling_model: str = "ibm-granite/granite-docling-2b-v2"
    s3_bucket: str = "corbel-docs"
    s3_endpoint_url: str = ""
    web_search_provider: str = "disabled"  # "disabled" | "dummy" | "tavily" | "brave"
    dense_dim: int = 64
    embedding_model: str = ""
    grader_model: str = ""
    reranker_url: str = ""
    reranker_model: str = ""
    reranker_api_key: str = ""
    cache_similarity_threshold: float = 0.92

    @classmethod
    def from_env(cls) -> "AdapterSettings":
        return cls(
            mode=os.getenv("CORBEL_ADAPTER_MODE", "dummy").strip().lower(),
            postgres_dsn=os.getenv("CORBEL_POSTGRES_DSN", ""),
            qdrant_url=os.getenv("CORBEL_QDRANT_URL", "http://localhost:6333"),
            qdrant_api_key=os.getenv("CORBEL_QDRANT_API_KEY", ""),
            qdrant_collection=os.getenv("CORBEL_QDRANT_COLLECTION", "corbel_chunks"),
            redis_url=os.getenv("CORBEL_REDIS_URL", "redis://localhost:6379/0"),
            docling_serve_url=os.getenv("CORBEL_DOCLING_URL", "http://localhost:5001"),
            docling_model=os.getenv("CORBEL_DOCLING_MODEL", "ibm-granite/granite-docling-2b-v2"),
            s3_bucket=os.getenv("CORBEL_S3_BUCKET", "corbel-docs"),
            s3_endpoint_url=os.getenv("CORBEL_S3_ENDPOINT_URL", ""),
            web_search_provider=os.getenv("CORBEL_WEB_SEARCH_PROVIDER", "disabled").strip().lower(),
            dense_dim=int(os.getenv("CORBEL_DENSE_DIM", "64")),
            embedding_model=os.getenv("CORBEL_EMBEDDING_MODEL", ""),
            grader_model=os.getenv("CORBEL_GRADER_MODEL", ""),
            reranker_url=os.getenv("CORBEL_RERANKER_URL", ""),
            reranker_model=os.getenv("CORBEL_RERANKER_MODEL", ""),
            reranker_api_key=os.getenv("CORBEL_RERANKER_API_KEY", ""),
            cache_similarity_threshold=float(os.getenv("CORBEL_CACHE_SIMILARITY_THRESHOLD", "0.92")),
        )


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


@runtime_checkable
class EmbeddingProvider(Protocol):
    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...
    def embed_sparse_bm25(self, texts: list[str]) -> list[SparseVector]: ...


@runtime_checkable
class GraderLLMProvider(Protocol):
    def grade_relevance(self, query: str, chunks: list[str]) -> bool: ...
    def rewrite_query(self, query: str, attempt: int) -> str: ...


@runtime_checkable
class RerankerProvider(Protocol):
    def rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class WebSearchProvider(Protocol):
    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]: ...


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class DummyEmbeddingProvider:
    """Deterministic local embedding + BM25 sparse tokenizer for dev and pytest."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = _TOKEN_RE.findall(text.lower()) or ["_empty_"]
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def embed_sparse_bm25(self, texts: list[str]) -> list[SparseVector]:
        out: list[SparseVector] = []
        for text in texts:
            counts: dict[int, float] = {}
            for tok in _TOKEN_RE.findall(text.lower()):
                bucket = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "big") % 100_000
                counts[bucket] = counts.get(bucket, 0.0) + 1.0
            items = sorted(counts.items())
            out.append(
                SparseVector(
                    indices=[i for i, _ in items],
                    values=[round(1.0 + math.log(c), 4) for _, c in items],
                )
            )
        return out


class DummyGraderLLM:
    """Scriptable / token-overlap grader & query rewriter for deterministic CRAG testing."""

    def __init__(self, min_token_overlap: int = 1) -> None:
        self.min_token_overlap = min_token_overlap

    def grade_relevance(self, query: str, chunks: list[str]) -> bool:
        if not chunks:
            return False
        q_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 2}
        if not q_tokens:
            return True
        corpus_tokens = {t for c in chunks for t in _TOKEN_RE.findall(c.lower())}
        return len(q_tokens & corpus_tokens) >= self.min_token_overlap

    def rewrite_query(self, query: str, attempt: int) -> str:
        cleaned = " ".join(_TOKEN_RE.findall(query.lower()))
        return f"{cleaned} specification details v{attempt}".strip()


class DummyWebSearchProvider:
    """Offline deterministic web fallback provider for smoke tests."""

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "title": f"External Reference for: {query}",
                "url": "https://example.org/corbel-web-fallback",
                "snippet": f"Verified external web fallback summary for '{query}'.",
                "source": "web",
            }
        ][:limit]


class DisabledWebSearchProvider:
    """No-op web search provider when external search is disabled."""

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        return []


class NoOpReranker:
    """Pass-through reranker preserving RRF ordering for dummy/dev mode."""

    def rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        return list(hits[:top_k])


class HttpRerankerProvider:
    """Production reranker client compatible with Cohere / TEI / Jina `/rerank` HTTP APIs."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        model: str = "rerank-v3.5",
        api_key: str = "",
        timeout_seconds: float = 30.0,
        http_client: Any | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        *,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not hits:
            return []
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [str(h.get("text", "")) for h in hits],
            "top_n": min(top_k, len(hits)),
        }
        if self._http_client is not None:
            resp = self._http_client.post(
                self.endpoint_url, json=payload, headers=headers, timeout=self.timeout_seconds
            )
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(self.endpoint_url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()

        raw_results = data.get("results") or data.get("data") or []
        reranked: list[dict[str, Any]] = []
        for entry in raw_results:
            idx = int(entry["index"])
            if 0 <= idx < len(hits):
                item = dict(hits[idx])
                score = entry.get("relevance_score", entry.get("score"))
                if score is not None:
                    item["rerank_score"] = round(float(score), 6)
                reranked.append(item)
        return reranked[:top_k] if reranked else list(hits[:top_k])


_PLACEHOLDER_OPENAI_KEYS = frozenset({"sk-local-docker-placeholder", "changeme", "your-api-key"})


def has_real_openai_api_key() -> bool:
    """Return True when OPENAI_API_KEY is set to a non-empty, non-placeholder value (never logs key)."""
    raw = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(raw) and raw.lower() not in _PLACEHOLDER_OPENAI_KEYS


def has_real_llm_api_key(model_name: str = "") -> bool:
    """Return True when the provider API key for model_name is configured."""
    lower = (model_name or "").strip().lower()
    if lower.startswith(("google_genai:", "google_vertexai:", "gemini")):
        return bool(os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip())
    if lower.startswith("anthropic:"):
        return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
    return has_real_openai_api_key()


def _normalize_chat_model_name(model_name: str) -> str:
    clean = (model_name or "").strip() or "openai:gpt-6-luna"
    if ":" not in clean:
        return f"openai:{clean}"
    return clean


class OpenAIEmbeddingProvider:
    """Production dense embedding provider using lazy `langchain_openai.OpenAIEmbeddings`.

    Automatically falls back to deterministic local embeddings (matching `dimensions`)
    when `OPENAI_API_KEY` is blank or a local placeholder so container smoke tests pass
    without requiring an external API key.
    """

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dimensions: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model or "text-embedding-3-small"
        self.dimensions = dimensions
        self._client = client
        self._sparse_fallback = DummyEmbeddingProvider(dim=dimensions or 64)

    def _get_client(self) -> Any:
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings

            kwargs: dict[str, Any] = {"model": self.model}
            if self.dimensions:
                kwargs["dimensions"] = self.dimensions
            if os.getenv("OPENAI_BASE_URL", "").strip():
                kwargs["check_embedding_ctx_length"] = False
            self._client = OpenAIEmbeddings(**kwargs)
        return self._client

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._client is None and not has_real_openai_api_key():
            return self._sparse_fallback.embed_dense(texts)
        return self._get_client().embed_documents(texts)

    def embed_sparse_bm25(self, texts: list[str]) -> list[SparseVector]:
        return self._sparse_fallback.embed_sparse_bm25(texts)


class FastEmbedProvider:
    """Local CPU dense embedding provider using `fastembed.TextEmbedding` (zero API cost/rate limits)."""

    def __init__(
        self,
        *,
        model: str = "BAAI/bge-small-en-v1.5",
        dimensions: int | None = None,
    ) -> None:
        clean = (model or "").strip()
        if clean.lower().startswith("fastembed:"):
            clean = clean.split(":", 1)[1].strip()
        elif clean.lower() == "fastembed":
            clean = ""
        self.model = clean or "BAAI/bge-small-en-v1.5"
        self.dimensions = dimensions
        self._client: Any | None = None
        self._sparse_fallback = DummyEmbeddingProvider(dim=dimensions or 384)

    def _get_client(self) -> Any:
        if self._client is None:
            from fastembed import TextEmbedding

            cache_dir = os.getenv("FASTEMBED_CACHE_PATH", "").strip() or None
            kwargs: dict[str, Any] = {"model_name": self.model}
            if cache_dir:
                kwargs["cache_dir"] = cache_dir
            self._client = TextEmbedding(**kwargs)
        return self._client

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = [vec.tolist() for vec in self._get_client().embed(texts)]
        return vecs

    def embed_sparse_bm25(self, texts: list[str]) -> list[SparseVector]:
        return self._sparse_fallback.embed_sparse_bm25(texts)


class LLMGraderProvider:
    """Production CRAG relevance grader & query rewriter using lazy `init_chat_model`.

    Normalizes bare model names (e.g. `gpt-6-luna` -> `openai:gpt-6-luna`) and falls back
    cleanly to `DummyGraderLLM` when `OPENAI_API_KEY` is blank or a local placeholder.
    """

    def __init__(self, *, model_name: str = "openai:gpt-6-luna", model: Any | None = None) -> None:
        self.model_name = _normalize_chat_model_name(model_name)
        self._model = model
        self._local_fallback = DummyGraderLLM()

    def _get_model(self) -> Any:
        if self._model is None:
            from langchain.chat_models import init_chat_model

            self._model = init_chat_model(self.model_name)
        return self._model

    def grade_relevance(self, query: str, chunks: list[str]) -> bool:
        if not chunks:
            return False
        if self._model is None and not has_real_llm_api_key(self.model_name):
            return self._local_fallback.grade_relevance(query, chunks)
        joined = "\n---\n".join(chunks[:5])
        prompt = (
            "You are a strict RAG relevance grader. Answer ONLY 'YES' or 'NO'.\n"
            f"Query: {query}\n"
            f"Retrieved context:\n{joined}\n"
            "Does the retrieved context contain relevant evidence to answer the query?"
        )
        resp = self._get_model().invoke(prompt)
        raw_content = getattr(resp, "content", resp)
        if isinstance(raw_content, list):
            raw_content = "\n".join(
                item["text"] for item in raw_content if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        text = str(raw_content).strip().upper()
        return text.startswith("YES")

    def rewrite_query(self, query: str, attempt: int) -> str:
        if self._model is None and not has_real_llm_api_key(self.model_name):
            return self._local_fallback.rewrite_query(query, attempt)
        prompt = (
            "Rewrite the following search query to improve hybrid dense+BM25 retrieval recall. "
            "Return ONLY the rewritten query text.\n"
            f"Original query: {query}\n"
            f"Retry attempt: {attempt}"
        )
        resp = self._get_model().invoke(prompt)
        raw_content = getattr(resp, "content", resp)
        if isinstance(raw_content, list):
            raw_content = "\n".join(
                item["text"] for item in raw_content if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        rewritten = str(raw_content).strip()
        return rewritten or query


class TavilyWebSearchProvider:
    """Production web search fallback calling the Tavily Search API via httpx."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 20.0,
        http_client: Any | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("TAVILY_API_KEY", "")
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is required when CORBEL_WEB_SEARCH_PROVIDER=tavily.")
        import httpx

        payload = {"api_key": self.api_key, "query": query, "max_results": limit}
        if self._http_client is not None:
            resp = self._http_client.post(
                "https://api.tavily.com/search", json=payload, timeout=self.timeout_seconds
            )
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post("https://api.tavily.com/search", json=payload)
                resp.raise_for_status()
                data = resp.json()

        return [
            {
                "title": str(item.get("title", "Web Result")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("content", "")),
                "source": "web",
            }
            for item in (data.get("results") or [])[:limit]
        ]


class BraveWebSearchProvider:
    """Production web search fallback calling the Brave Search API via httpx."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 20.0,
        http_client: Any | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("BRAVE_API_KEY", "")
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("BRAVE_API_KEY is required when CORBEL_WEB_SEARCH_PROVIDER=brave.")
        import httpx

        headers = {"Accept": "application/json", "X-Subscription-Token": self.api_key}
        params = {"q": query, "count": limit}
        if self._http_client is not None:
            resp = self._http_client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers=headers,
                params=params,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    headers=headers,
                    params=params,
                )
                resp.raise_for_status()
                data = resp.json()

        results = ((data.get("web") or {}).get("results")) or []
        return [
            {
                "title": str(item.get("title", "Web Result")),
                "url": str(item.get("url", "")),
                "snippet": str(item.get("description", "")),
                "source": "web",
            }
            for item in results[:limit]
        ]


def build_embedding_provider(settings: AdapterSettings) -> EmbeddingProvider:
    embed_model = settings.embedding_model.strip()
    embed_lower = embed_model.lower()
    if embed_lower == "fastembed" or embed_lower.startswith("fastembed:"):
        return FastEmbedProvider(model=embed_model, dimensions=settings.dense_dim)
    if settings.mode == "production" and embed_lower not in {"local", "dummy"}:
        return OpenAIEmbeddingProvider(
            model=embed_model or "text-embedding-3-small",
            dimensions=settings.dense_dim,
        )
    return DummyEmbeddingProvider(dim=settings.dense_dim)


def build_grader_provider(settings: AdapterSettings) -> GraderLLMProvider:
    if settings.mode == "production" and settings.grader_model.strip().lower() not in {"local", "dummy"}:
        return LLMGraderProvider(model_name=settings.grader_model or "openai:gpt-4.1-mini")
    return DummyGraderLLM()


def build_reranker_provider(settings: AdapterSettings) -> RerankerProvider:
    if settings.mode == "production" and settings.reranker_url:
        return HttpRerankerProvider(
            endpoint_url=settings.reranker_url,
            model=settings.reranker_model or "rerank-v3.5",
            api_key=settings.reranker_api_key,
        )
    return NoOpReranker()


def build_web_search_provider(settings: AdapterSettings) -> WebSearchProvider:
    provider = settings.web_search_provider
    if provider == "tavily":
        return TavilyWebSearchProvider()
    if provider == "brave":
        return BraveWebSearchProvider()
    if provider == "dummy":
        return DummyWebSearchProvider()
    if settings.mode == "dummy":
        return DummyWebSearchProvider()
    return DisabledWebSearchProvider()
