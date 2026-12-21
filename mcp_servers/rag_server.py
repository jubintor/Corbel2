"""Agentic Hybrid RAG engine + MCP server for Corbel v17.

Implements:
1. Tenant- and corpus_epoch-scoped Semantic Cache (in-memory in `dummy` mode,
   RedisVL `SemanticCache` with strict `FilterExpression` on `tenant_id` AND
   `corpus_epoch` in `production` mode).
2. Hybrid retrieval combining Dense cosine similarity + BM25 sparse scoring merged
   via RRF (in-memory in `dummy` mode, single Qdrant `query_points()` call with
   `prefetch` + `models.Document(text=query, model="Qdrant/bm25")` +
   `models.FusionQuery(fusion=models.Fusion.RRF)` + 8-bit scalar quantization +
   `is_tenant=True` payload index in `production` mode), followed by a pluggable
   reranker step.
3. LangGraph CRAG self-correction loop (capped at `max_retries=2` query rewrites).
4. Tenant policy-gated Web Search fallback (`source="web"`) only when retries are
   exhausted and web fallback is enabled for that tenant.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypedDict, runtime_checkable

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from langgraph.graph import END, START, StateGraph

from core.adapters import (
    AdapterSettings,
    EmbeddingProvider,
    GraderLLMProvider,
    RerankerProvider,
    SparseVector,
    WebSearchProvider,
    build_embedding_provider,
    build_grader_provider,
    build_reranker_provider,
    build_web_search_provider,
)
from ingestion.docling_parser import DocumentChunk

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
BM25_MODEL_NAME = "Qdrant/bm25"


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _sparse_dot(a: SparseVector | None, b: SparseVector | None) -> float:
    if a is None or b is None:
        return 0.0
    b_map = dict(zip(b.indices, b.values))
    return sum(val * b_map.get(idx, 0.0) for idx, val in zip(a.indices, a.values))


def reciprocal_rank_fusion(
    dense_ranked_ids: list[str],
    sparse_ranked_ids: list[str],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (RRF) matching Qdrant Fusion.RRF semantics."""
    scores: dict[str, float] = {}
    for rank, pid in enumerate(dense_ranked_ids, start=1):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    for rank, pid in enumerate(sparse_ranked_ids, start=1):
        scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# --- Atomic Tenant corpus_epoch Store ---


def corpus_epoch_redis_key(tenant_id: str) -> str:
    return f"corbel:epoch:{tenant_id}"


@runtime_checkable
class CorpusEpochStore(Protocol):
    def get_epoch(self, tenant_id: str) -> int: ...
    def bump_epoch(self, tenant_id: str) -> int: ...


class InMemoryCorpusEpochStore:
    def __init__(self) -> None:
        self._epochs: dict[str, int] = {}

    def get_epoch(self, tenant_id: str) -> int:
        return self._epochs.get(tenant_id, 0)

    def bump_epoch(self, tenant_id: str) -> int:
        new_epoch = self._epochs.get(tenant_id, 0) + 1
        self._epochs[tenant_id] = new_epoch
        return new_epoch


class RedisCorpusEpochStore:
    """Atomic Redis `INCR corbel:epoch:{tenant_id}` counter with lazy `redis` import."""

    def __init__(self, *, redis_url: str = "redis://localhost:6379/0", redis_client: Any | None = None) -> None:
        self.redis_url = redis_url
        self._redis = redis_client

    def _get_redis(self) -> Any:
        if self._redis is None:
            import redis

            self._redis = redis.Redis.from_url(self.redis_url, decode_responses=True)
        return self._redis

    def get_epoch(self, tenant_id: str) -> int:
        val = self._get_redis().get(corpus_epoch_redis_key(tenant_id))
        return int(val) if val is not None else 0

    def bump_epoch(self, tenant_id: str) -> int:
        return int(self._get_redis().incr(corpus_epoch_redis_key(tenant_id)))


# --- Semantic Cache Backends ---


@dataclass
class SemanticCacheEntry:
    tenant_id: str
    corpus_epoch: int
    query_vec: list[float]
    response: dict[str, Any]


@runtime_checkable
class SemanticCacheBackend(Protocol):
    def lookup(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
    ) -> dict[str, Any] | None: ...

    def store(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
        response: dict[str, Any],
    ) -> None: ...


class InMemorySemanticCache:
    """In-memory semantic cache strictly filtered by `(tenant_id, corpus_epoch)`."""

    def __init__(self, *, similarity_threshold: float = 0.92) -> None:
        self.similarity_threshold = similarity_threshold
        self._entries: list[SemanticCacheEntry] = []

    def lookup(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
    ) -> dict[str, Any] | None:
        best_score = -1.0
        best_payload: dict[str, Any] | None = None
        for entry in self._entries:
            if entry.tenant_id != tenant_id or entry.corpus_epoch != corpus_epoch:
                continue
            sim = _cosine_sim(query_vec, entry.query_vec)
            if sim >= self.similarity_threshold and sim > best_score:
                best_score = sim
                best_payload = dict(entry.response)
        if best_payload is not None:
            best_payload["cache_hit"] = True
        return best_payload

    def store(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
        response: dict[str, Any],
    ) -> None:
        cached_copy = dict(response)
        cached_copy["cache_hit"] = False
        self._entries.append(
            SemanticCacheEntry(
                tenant_id=tenant_id,
                corpus_epoch=corpus_epoch,
                query_vec=query_vec,
                response=cached_copy,
            )
        )


def build_redisvl_filter_expression(
    tenant_id: str,
    corpus_epoch: int,
    *,
    tag_cls: Any | None = None,
    num_cls: Any | None = None,
) -> Any:
    """Build a strict RedisVL `FilterExpression` requiring BOTH `tenant_id` AND `corpus_epoch`."""
    if tag_cls is None or num_cls is None:
        from redisvl.query.filter import Num, Tag

        tag_cls = tag_cls or Tag
        num_cls = num_cls or Num
    return (tag_cls("tenant_id") == tenant_id) & (num_cls("corpus_epoch") == int(corpus_epoch))


class RedisVLSemanticCache:
    """Production RedisVL `SemanticCache` strictly filtered by `tenant_id` AND `corpus_epoch`."""

    def __init__(
        self,
        *,
        redis_url: str = "redis://localhost:6379/0",
        similarity_threshold: float = 0.92,
        cache_name: str = "corbel_semantic_cache",
        ttl_seconds: int = 3600,
        embed_fn: Any | None = None,
        cache_client: Any | None = None,
        tag_cls: Any | None = None,
        num_cls: Any | None = None,
    ) -> None:
        self.redis_url = redis_url
        self.similarity_threshold = similarity_threshold
        self.cache_name = cache_name
        self.ttl_seconds = ttl_seconds
        self._embed_fn = embed_fn
        self._cache = cache_client
        self._tag_cls = tag_cls
        self._num_cls = num_cls

    def _get_cache(self) -> Any:
        if self._cache is None:
            from redisvl.extensions.cache.llm import SemanticCache

            vectorizer = None
            if self._embed_fn is not None:
                try:
                    from redisvl.utils.vectorize import CustomVectorizer as _CustomVec
                except ImportError:
                    from redisvl.utils.vectorize import CustomTextVectorizer as _CustomVec
                vectorizer = _CustomVec(embed=self._embed_fn)

            distance_threshold = max(0.0, min(1.0, round(1.0 - self.similarity_threshold, 4)))
            kwargs: dict[str, Any] = {
                "name": self.cache_name,
                "redis_url": self.redis_url,
                "distance_threshold": distance_threshold,
                "ttl": self.ttl_seconds,
                "filterable_fields": [
                    {"name": "tenant_id", "type": "tag"},
                    {"name": "corpus_epoch", "type": "numeric"},
                ],
            }
            if vectorizer is not None:
                kwargs["vectorizer"] = vectorizer
            self._cache = SemanticCache(**kwargs)
        return self._cache

    def _build_filter(self, tenant_id: str, corpus_epoch: int) -> Any:
        return build_redisvl_filter_expression(
            tenant_id,
            corpus_epoch,
            tag_cls=self._tag_cls,
            num_cls=self._num_cls,
        )

    def lookup(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
    ) -> dict[str, Any] | None:
        filter_expr = self._build_filter(tenant_id, corpus_epoch)
        matches = self._get_cache().check(
            prompt=query,
            vector=query_vec,
            filter_expression=filter_expr,
            num_results=1,
        )
        if not matches:
            return None
        raw_resp = matches[0].get("response")
        if raw_resp is None:
            return None
        parsed = json.loads(raw_resp) if isinstance(raw_resp, str) else dict(raw_resp)
        parsed["cache_hit"] = True
        return parsed

    def store(
        self,
        *,
        tenant_id: str,
        corpus_epoch: int,
        query: str,
        query_vec: list[float],
        response: dict[str, Any],
    ) -> None:
        cached_copy = dict(response)
        cached_copy["cache_hit"] = False
        self._get_cache().store(
            prompt=query,
            response=json.dumps(cached_copy),
            vector=query_vec,
            filters={"tenant_id": tenant_id, "corpus_epoch": int(corpus_epoch)},
        )


# --- Vector Index Backends (InMemory / Production Qdrant) ---


def build_qdrant_collection_spec(collection_name: str, dense_dim: int) -> dict[str, Any]:
    """Return the canonical 1M-doc (~20M chunk) Qdrant collection schema specification."""
    return {
        "collection_name": collection_name,
        "vectors_config": {
            DENSE_VECTOR_NAME: {
                "size": dense_dim,
                "distance": "Cosine",
            }
        },
        "sparse_vectors_config": {
            SPARSE_VECTOR_NAME: {
                "modifier": "idf",
            }
        },
        "quantization_config": {
            "scalar": {
                "type": "int8",
                "quantile": 0.99,
                "always_ram": True,
            }
        },
        "payload_indexes": [
            {"field_name": "tenant_id", "type": "keyword", "is_tenant": True},
            {"field_name": "doc_id", "type": "keyword", "is_tenant": False},
        ],
    }


@runtime_checkable
class VectorIndexBackend(Protocol):
    def upsert_chunks(self, *, tenant_id: str, chunks: list[DocumentChunk]) -> None: ...
    def delete_document(self, *, tenant_id: str, doc_id: str) -> None: ...
    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_dense: list[float],
        query_sparse: SparseVector,
        top_k: int = 5,
    ) -> list[dict[str, Any]]: ...


class InMemoryVectorIndex:
    """In-memory hybrid Dense + BM25 + RRF vector store for `dummy` mode."""

    def __init__(self) -> None:
        self._chunks_by_tenant: dict[str, dict[str, DocumentChunk]] = {}

    def upsert_chunks(self, *, tenant_id: str, chunks: list[DocumentChunk]) -> None:
        store = self._chunks_by_tenant.setdefault(tenant_id, {})
        for c in chunks:
            if c.tenant_id != tenant_id:
                raise PermissionError("Cross-tenant chunk upsert rejected.")
            store[c.point_id] = c

    def delete_document(self, *, tenant_id: str, doc_id: str) -> None:
        store = self._chunks_by_tenant.get(tenant_id, {})
        to_remove = [pid for pid, c in store.items() if c.doc_id == doc_id]
        for pid in to_remove:
            store.pop(pid, None)

    def list_documents(self, *, tenant_id: str) -> list[dict[str, Any]]:
        store = self._chunks_by_tenant.get(tenant_id, {})
        docs: dict[str, dict[str, Any]] = {}
        for c in store.values():
            entry = docs.setdefault(
                c.doc_id,
                {"doc_id": c.doc_id, "filename": c.filename or c.section or c.doc_id, "chunks": 0},
            )
            entry["chunks"] += 1
            if c.filename and entry["filename"] == c.doc_id:
                entry["filename"] = c.filename
        return sorted(docs.values(), key=lambda d: d["doc_id"])

    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_dense: list[float],
        query_sparse: SparseVector,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        tenant_chunks = self._chunks_by_tenant.get(tenant_id, {})
        if not tenant_chunks:
            return []

        dense_scores = [
            (pid, _cosine_sim(query_dense, chunk.dense_vector))
            for pid, chunk in tenant_chunks.items()
        ]
        dense_ranked = [
            pid for pid, score in sorted(dense_scores, key=lambda x: x[1], reverse=True) if score > 0.0
        ][:50]

        sparse_scores = [
            (pid, _sparse_dot(query_sparse, chunk.sparse_bm25))
            for pid, chunk in tenant_chunks.items()
        ]
        sparse_ranked = [
            pid for pid, score in sorted(sparse_scores, key=lambda x: x[1], reverse=True) if score > 0.0
        ][:50]

        fused = reciprocal_rank_fusion(dense_ranked, sparse_ranked)[:top_k]
        results: list[dict[str, Any]] = []
        for pid, rrf_score in fused:
            c = tenant_chunks[pid]
            results.append(
                {
                    "point_id": c.point_id,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "section": c.section,
                    "bbox": list(c.bbox) if c.bbox is not None else None,
                    "text": c.text,
                    "rrf_score": round(rrf_score, 6),
                    "source": "corpus",
                }
            )
        return results


class QdrantHybridStore:
    """Production Qdrant hybrid store for 1M docs (~20M chunks) with lazy `qdrant_client` imports.

    Collection layout:
      - Named dense vector `"dense"` (Cosine)
      - Named sparse vector `"bm25"` (`models.Modifier.IDF`)
      - 8-bit scalar quantization (`ScalarType.INT8`, `quantile=0.99`, `always_ram=True`)
      - `is_tenant=True` keyword payload index on `tenant_id`

    Retrieval:
      - Single `query_points()` call with `prefetch` (dense + `models.Document(text=query, model="Qdrant/bm25")`)
        merged via `models.FusionQuery(fusion=models.Fusion.RRF)`, strictly filtered by `tenant_id`.
    """

    def __init__(
        self,
        *,
        url: str = "http://localhost:6333",
        api_key: str = "",
        collection_name: str = "corbel_chunks",
        dense_dim: int = 64,
        prefetch_limit: int = 50,
        client: Any | None = None,
        models_module: Any | None = None,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.prefetch_limit = prefetch_limit
        self._client = client
        self._models = models_module
        self._bootstrapped = False
        self._use_client_sparse = os.getenv("CORBEL_QDRANT_SPARSE_MODE", "").strip().lower() == "client"

    def _get_qdrant(self) -> tuple[Any, Any]:
        if self._models is None:
            from qdrant_client import models as qmodels

            self._models = qmodels
        if self._client is None:
            from qdrant_client import QdrantClient

            kwargs: dict[str, Any] = {"url": self.url}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            self._client = QdrantClient(**kwargs)
        return self._client, self._models

    def ensure_collection(self) -> None:
        """Bootstrap the 1M-doc Qdrant collection with named dense+sparse IDF, INT8 SQ, and is_tenant index."""
        if self._bootstrapped:
            return
        client, models = self._get_qdrant()
        exists = bool(client.collection_exists(self.collection_name))
        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    )
                ),
            )
            client.create_payload_index(
                collection_name=self.collection_name,
                field_name="tenant_id",
                field_schema=models.KeywordIndexParams(
                    type="keyword",
                    is_tenant=True,
                ),
            )
            client.create_payload_index(
                collection_name=self.collection_name,
                field_name="doc_id",
                field_schema=models.KeywordIndexParams(
                    type="keyword",
                    is_tenant=False,
                ),
            )
        self._bootstrapped = True

    def _tenant_filter(self, models: Any, tenant_id: str) -> Any:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                )
            ]
        )

    def _build_sparse_value(self, models: Any, text: str, sparse_vec: SparseVector | None) -> Any:
        if self._use_client_sparse and sparse_vec is not None and hasattr(models, "SparseVector"):
            return models.SparseVector(indices=list(sparse_vec.indices), values=list(sparse_vec.values))
        return models.Document(text=text, model=BM25_MODEL_NAME)

    def _build_points(self, models: Any, tenant_id: str, chunks: list[DocumentChunk]) -> list[Any]:
        points: list[Any] = []
        for c in chunks:
            if c.tenant_id != tenant_id:
                raise PermissionError("Cross-tenant chunk upsert rejected.")
            points.append(
                models.PointStruct(
                    id=c.point_id,
                    vector={
                        DENSE_VECTOR_NAME: c.dense_vector,
                        SPARSE_VECTOR_NAME: self._build_sparse_value(models, c.text, c.sparse_bm25),
                    },
                    payload={
                        "tenant_id": c.tenant_id,
                        "doc_id": c.doc_id,
                        "filename": c.filename,
                        "chunk_index": c.chunk_index,
                        "page": c.page,
                        "section": c.section,
                        "bbox": list(c.bbox) if c.bbox is not None else None,
                        "text": c.text,
                    },
                )
            )
        return points

    def upsert_chunks(self, *, tenant_id: str, chunks: list[DocumentChunk]) -> None:
        self.ensure_collection()
        client, models = self._get_qdrant()
        points = self._build_points(models, tenant_id, chunks)
        if not points:
            return
        try:
            client.upsert(collection_name=self.collection_name, points=points, wait=True)
        except Exception as exc:
            if not self._use_client_sparse and "InferenceService is not initialized" in str(exc):
                self._use_client_sparse = True
                points = self._build_points(models, tenant_id, chunks)
                client.upsert(collection_name=self.collection_name, points=points, wait=True)
            else:
                raise

    def delete_document(self, *, tenant_id: str, doc_id: str) -> None:
        self.ensure_collection()
        client, models = self._get_qdrant()
        selector = models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            ]
        )
        client.delete(collection_name=self.collection_name, points_selector=selector, wait=True)

    def list_documents(self, *, tenant_id: str) -> list[dict[str, Any]]:
        self.ensure_collection()
        client, models = self._get_qdrant()
        t_filter = self._tenant_filter(models, tenant_id)
        docs: dict[str, dict[str, Any]] = {}
        offset: Any = None
        scanned = 0
        while scanned < 20_000:
            points, next_offset = client.scroll(
                collection_name=self.collection_name,
                scroll_filter=t_filter,
                limit=256,
                offset=offset,
                with_payload=["doc_id", "filename", "section"],
                with_vectors=False,
            )
            if not points:
                break
            for pt in points:
                payload = pt.payload or {}
                doc_id = str(payload.get("doc_id") or "")
                if not doc_id:
                    continue
                fname = str(payload.get("filename") or "").strip()
                section = str(payload.get("section") or "").strip()
                entry = docs.setdefault(
                    doc_id,
                    {"doc_id": doc_id, "filename": fname or section or doc_id, "chunks": 0},
                )
                entry["chunks"] += 1
                if fname and (entry["filename"] == doc_id or entry["filename"] == section):
                    entry["filename"] = fname
            scanned += len(points)
            if next_offset is None:
                break
            offset = next_offset
        return sorted(docs.values(), key=lambda d: d["doc_id"])

    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_dense: list[float],
        query_sparse: SparseVector,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        self.ensure_collection()
        client, models = self._get_qdrant()
        t_filter = self._tenant_filter(models, tenant_id)

        def _exec_query() -> Any:
            return client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=query_dense,
                        using=DENSE_VECTOR_NAME,
                        filter=t_filter,
                        limit=self.prefetch_limit,
                    ),
                    models.Prefetch(
                        query=self._build_sparse_value(models, query, query_sparse),
                        using=SPARSE_VECTOR_NAME,
                        filter=t_filter,
                        limit=self.prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=t_filter,
                limit=top_k,
            )

        try:
            response = _exec_query()
        except Exception as exc:
            if not self._use_client_sparse and "InferenceService is not initialized" in str(exc):
                self._use_client_sparse = True
                response = _exec_query()
            else:
                raise
        pts = getattr(response, "points", response) or []
        results: list[dict[str, Any]] = []
        for pt in pts:
            payload = getattr(pt, "payload", None) or {}
            if payload.get("tenant_id") and payload.get("tenant_id") != tenant_id:
                continue
            results.append(
                {
                    "point_id": str(getattr(pt, "id", "")),
                    "doc_id": str(payload.get("doc_id", "")),
                    "page": int(payload.get("page", 1)),
                    "section": str(payload.get("section", "")),
                    "bbox": payload.get("bbox"),
                    "text": str(payload.get("text", "")),
                    "rrf_score": round(float(getattr(pt, "score", 0.0) or 0.0), 6),
                    "source": "corpus",
                }
            )
        return results


# --- LangGraph CRAG State Machine ---


class _CragState(TypedDict):
    tenant_id: str
    original_query: str
    effective_query: str
    top_k: int
    attempts: int
    hits: list[dict[str, Any]]
    grounded: bool
    web_fallback_used: bool


def _build_crag_graph(engine: "HybridAgenticRagEngine") -> Any:
    """Compile the LangGraph CRAG retrieve -> grade -> rewrite (capped at max_retries) -> web_fallback loop."""

    def retrieve_node(state: _CragState) -> dict[str, Any]:
        hits = engine._hybrid_search_once(
            state["tenant_id"],
            state["effective_query"],
            top_k=state["top_k"],
        )
        return {
            "attempts": state["attempts"] + 1,
            "hits": hits,
        }

    def grade_node(state: _CragState) -> dict[str, Any]:
        is_relevant = engine.grader.grade_relevance(
            state["effective_query"],
            [h["text"] for h in state["hits"]],
        )
        return {"grounded": bool(is_relevant)}

    def rewrite_node(state: _CragState) -> dict[str, Any]:
        rewritten = engine.grader.rewrite_query(state["original_query"], state["attempts"])
        return {"effective_query": rewritten}

    def web_fallback_node(state: _CragState) -> dict[str, Any]:
        if not engine._tenant_web_policy.get(state["tenant_id"], False):
            return {"hits": [], "web_fallback_used": False}
        web_hits = engine.web_search.search(state["original_query"], limit=3)
        formatted = [
            {
                "point_id": f"web-{i}",
                "doc_id": item.get("url", "web"),
                "page": 0,
                "section": item.get("title", "Web Result"),
                "text": item.get("snippet", ""),
                "rrf_score": 0.0,
                "source": "web",
            }
            for i, item in enumerate(web_hits)
        ]
        return {"hits": formatted, "web_fallback_used": bool(formatted)}

    def route_after_grade(state: _CragState) -> str:
        if state["grounded"]:
            return END
        if state["attempts"] <= engine.max_retries:
            return "rewrite"
        return "web_fallback"

    graph = StateGraph(_CragState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("web_fallback", web_fallback_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            END: END,
            "rewrite": "rewrite",
            "web_fallback": "web_fallback",
        },
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_fallback", END)
    return graph.compile()


class HybridAgenticRagEngine:
    """In-memory / Qdrant + Redis Stack Hybrid Agentic RAG engine with strict tenant isolation."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        grader: GraderLLMProvider | None = None,
        reranker: RerankerProvider | None = None,
        web_search: WebSearchProvider | None = None,
        vector_index: VectorIndexBackend | None = None,
        epoch_store: CorpusEpochStore | None = None,
        semantic_cache: SemanticCacheBackend | None = None,
        settings: AdapterSettings | None = None,
        cache_similarity_threshold: float | None = None,
        max_retries: int = 2,
    ) -> None:
        self.settings = settings or AdapterSettings.from_env()
        self.embedder = embedder or build_embedding_provider(self.settings)
        self.grader = grader or build_grader_provider(self.settings)
        self.reranker = reranker or build_reranker_provider(self.settings)
        self.web_search = web_search or build_web_search_provider(self.settings)
        self.cache_similarity_threshold = (
            cache_similarity_threshold
            if cache_similarity_threshold is not None
            else self.settings.cache_similarity_threshold
        )
        self.max_retries = min(max(0, max_retries), 2)

        if vector_index is not None:
            self.vector_index: VectorIndexBackend = vector_index
        elif self.settings.mode == "production":
            self.vector_index = QdrantHybridStore(
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                collection_name=self.settings.qdrant_collection,
                dense_dim=self.settings.dense_dim,
            )
        else:
            self.vector_index = InMemoryVectorIndex()

        if epoch_store is not None:
            self.epoch_store: CorpusEpochStore = epoch_store
        elif self.settings.mode == "production":
            self.epoch_store = RedisCorpusEpochStore(redis_url=self.settings.redis_url)
        else:
            self.epoch_store = InMemoryCorpusEpochStore()

        if semantic_cache is not None:
            self.semantic_cache: SemanticCacheBackend = semantic_cache
        elif self.settings.mode == "production":
            self.semantic_cache = RedisVLSemanticCache(
                redis_url=self.settings.redis_url,
                similarity_threshold=self.cache_similarity_threshold,
                embed_fn=lambda text: self.embedder.embed_dense([text])[0],
            )
        else:
            self.semantic_cache = InMemorySemanticCache(
                similarity_threshold=self.cache_similarity_threshold
            )

        self._tenant_web_policy: dict[str, bool] = {}
        self._crag_graph = _build_crag_graph(self)

    def set_tenant_web_fallback(self, tenant_id: str, allowed: bool) -> None:
        self._tenant_web_policy[tenant_id] = bool(allowed)

    def get_corpus_epoch(self, tenant_id: str) -> int:
        return self.epoch_store.get_epoch(tenant_id)

    def upsert_chunks(self, *, tenant_id: str, chunks: list[DocumentChunk]) -> int:
        self.vector_index.upsert_chunks(tenant_id=tenant_id, chunks=chunks)
        return self.epoch_store.bump_epoch(tenant_id)

    def delete_document(self, *, tenant_id: str, doc_id: str) -> int:
        self.vector_index.delete_document(tenant_id=tenant_id, doc_id=doc_id)
        return self.epoch_store.bump_epoch(tenant_id)

    def list_documents(self, *, tenant_id: str) -> list[dict[str, Any]]:
        if hasattr(self.vector_index, "list_documents"):
            return self.vector_index.list_documents(tenant_id=tenant_id)
        return []

    def _hybrid_search_once(self, tenant_id: str, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        q_dense = self.embedder.embed_dense([query])[0]
        q_sparse = self.embedder.embed_sparse_bm25([query])[0]
        candidate_k = max(top_k * 2, top_k)
        raw_hits = self.vector_index.hybrid_search(
            tenant_id=tenant_id,
            query=query,
            query_dense=q_dense,
            query_sparse=q_sparse,
            top_k=candidate_k,
        )
        if not raw_hits:
            return []
        return self.reranker.rerank(query, raw_hits, top_k=top_k)

    def query(self, *, tenant_id: str, query: str, top_k: int = 5) -> dict[str, Any]:
        q_vec = self.embedder.embed_dense([query])[0]
        current_epoch = self.get_corpus_epoch(tenant_id)
        cached = self.semantic_cache.lookup(
            tenant_id=tenant_id,
            corpus_epoch=current_epoch,
            query=query,
            query_vec=q_vec,
        )
        if cached is not None:
            return cached

        final_state = self._crag_graph.invoke(
            {
                "tenant_id": tenant_id,
                "original_query": query,
                "effective_query": query,
                "top_k": top_k,
                "attempts": 0,
                "hits": [],
                "grounded": False,
                "web_fallback_used": False,
            }
        )

        result = {
            "tenant_id": tenant_id,
            "query": query,
            "effective_query": final_state["effective_query"],
            "attempts": final_state["attempts"],
            "grounded": final_state["grounded"],
            "web_fallback_used": final_state["web_fallback_used"],
            "cache_hit": False,
            "corpus_epoch": current_epoch,
            "results": final_state["hits"],
        }
        self.semantic_cache.store(
            tenant_id=tenant_id,
            corpus_epoch=current_epoch,
            query=query,
            query_vec=q_vec,
            response=result,
        )
        return result


def main() -> None:
    """Stdio MCP entrypoint exposing tenant-isolated `rag_search` to Corbel."""
    from mcp.server.fastmcp import FastMCP

    tenant_id = os.environ.get("CORBEL_TENANT_ID", "").strip()
    if not tenant_id:
        raise RuntimeError("CORBEL_TENANT_ID must be injected by Corbel MCP policy.")

    settings = AdapterSettings.from_env()
    engine = HybridAgenticRagEngine(settings=settings)
    mcp = FastMCP("corbel-rag")

    @mcp.tool()
    def rag_search(query: str, top_k: int = 5) -> dict[str, Any]:
        """Search the tenant's Hybrid RAG corpus (Dense + BM25 + RRF + CRAG + policy-gated web fallback)."""
        return engine.query(tenant_id=tenant_id, query=query, top_k=max(1, min(top_k, 10)))

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
