"""Focused unit & contract tests for Corbel v17 Stage 1 production backend wiring.

Covers:
(a) Production adapter factory selection, PostgreSQL persistence/skills wiring, & lazy imports
(b) Qdrant 1M-doc collection schema bootstrap & single query_points() RRF payload construction
(c) Redis corpus_epoch atomic INCR key + RedisVL FilterExpression cache isolation
(d) Docling Serve v2 parser + S3/MinIO + Redis Streams async ingestion enqueue/worker flow (202 Accepted)
(e) Progressive-disclosure skill + redacted long-term memory + context trimming + RAG MCP harness wiring
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import api.app as app_module
from core.adapters import (
    AdapterSettings,
    BraveWebSearchProvider,
    DisabledWebSearchProvider,
    DummyEmbeddingProvider,
    DummyGraderLLM,
    DummyWebSearchProvider,
    HttpRerankerProvider,
    LLMGraderProvider,
    NoOpReranker,
    OpenAIEmbeddingProvider,
    TavilyWebSearchProvider,
    build_embedding_provider,
    build_grader_provider,
    build_reranker_provider,
    build_web_search_provider,
)
from core.auth import JWTAuthenticator
from core.engine import ShortTermContextTrimMiddleware
from core.mcp_policy import default_mcp_allowlist
from core.memory import (
    PostgresLongTermMemoryStore,
    create_postgres_persistence,
)
from core.skills import PostgresSkillRegistry
from ingestion.docling_parser import (
    DoclingServeV2Parser,
    DocumentChunk,
    IngestionPipeline,
    StubDoclingV2Parser,
    build_docling_parser,
    deterministic_chunk_id,
)
from ingestion.worker import (
    InMemoryIngestionQueue,
    InMemoryObjectStore,
    IngestionWorker,
    RedisStreamsIngestionQueue,
    S3ObjectStore,
    build_ingestion_worker,
    build_s3_uri,
)
from mcp_servers.rag_server import (
    BM25_MODEL_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    HybridAgenticRagEngine,
    QdrantHybridStore,
    RedisCorpusEpochStore,
    RedisVLSemanticCache,
    build_qdrant_collection_spec,
    build_redisvl_filter_expression,
    corpus_epoch_redis_key,
)


# --- (a) Production Adapter Factory Selection, Postgres Wiring & Lazy Imports ---


def test_adapter_factories_select_dummy_vs_production_with_lazy_imports():
    dummy_cfg = AdapterSettings(mode="dummy")
    assert isinstance(build_embedding_provider(dummy_cfg), DummyEmbeddingProvider)
    assert isinstance(build_grader_provider(dummy_cfg), DummyGraderLLM)
    assert isinstance(build_reranker_provider(dummy_cfg), NoOpReranker)
    assert isinstance(build_web_search_provider(dummy_cfg), DummyWebSearchProvider)
    assert isinstance(build_docling_parser(dummy_cfg), StubDoclingV2Parser)

    prod_cfg = AdapterSettings(
        mode="production",
        postgres_dsn="postgresql://corbel:secret@localhost:5432/corbel",
        qdrant_url="http://qdrant:6333",
        redis_url="redis://redis:6379/0",
        reranker_url="http://reranker:8080/rerank",
        web_search_provider="tavily",
        dense_dim=1536,
    )
    assert isinstance(build_embedding_provider(prod_cfg), OpenAIEmbeddingProvider)
    assert isinstance(build_grader_provider(prod_cfg), LLMGraderProvider)
    assert isinstance(build_reranker_provider(prod_cfg), HttpRerankerProvider)
    assert isinstance(build_web_search_provider(prod_cfg), TavilyWebSearchProvider)
    assert isinstance(build_docling_parser(prod_cfg), DoclingServeV2Parser)

    brave_cfg = AdapterSettings(mode="production", web_search_provider="brave")
    assert isinstance(build_web_search_provider(brave_cfg), BraveWebSearchProvider)

    disabled_cfg = AdapterSettings(mode="production", web_search_provider="disabled")
    assert isinstance(build_web_search_provider(disabled_cfg), DisabledWebSearchProvider)

    # Constructing production engine/worker must NOT eagerly import optional heavy packages
    rag = HybridAgenticRagEngine(settings=prod_cfg)
    assert isinstance(rag.vector_index, QdrantHybridStore)
    assert isinstance(rag.epoch_store, RedisCorpusEpochStore)
    assert isinstance(rag.semantic_cache, RedisVLSemanticCache)

    worker = build_ingestion_worker(settings=prod_cfg, pipeline=IngestionPipeline(rag_engine=rag, settings=prod_cfg))
    assert isinstance(worker.object_store, S3ObjectStore)
    assert isinstance(worker.queue, RedisStreamsIngestionQueue)

    # Verify dummy mode does not force optional prod client libraries into sys.modules
    for mod_name in ("qdrant_client", "redisvl", "psycopg_pool"):
        assert mod_name not in sys.modules


@pytest.mark.asyncio
async def test_postgres_persistence_pool_setup_redaction_and_skill_registry():
    class _FakePool:
        def __init__(self) -> None:
            self.closed = False
            self.executed: list[tuple[str, Any]] = []
            self.rows: dict[tuple[str, str], tuple[Any, ...]] = {}

        def connection(self):
            pool = self

            class _ConnCtx:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def execute(self, sql: str, params: Any = None):
                    pool.executed.append((sql.strip(), params))
                    if "INSERT INTO corbel_skills" in sql and params:
                        pool.rows[(params[0], params[1])] = params[:10]
                        return None

                    class _Cur:
                        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
                            self._rows = rows

                        async def fetchall(self):
                            return self._rows

                        async def fetchone(self):
                            return self._rows[0] if self._rows else None

                    if "FROM corbel_skills" in sql and params:
                        if len(params) == 2:
                            tid, uid = params
                            matched = [
                                r for r in pool.rows.values()
                                if r[0] == tid and r[8] == "active" and (r[7] == "tenant" or r[3] == uid)
                            ]
                            return _Cur(matched)
                        if len(params) == 3:
                            tid, name, uid = params
                            r = pool.rows.get((tid, name))
                            if r and r[8] == "active" and (r[7] == "tenant" or r[3] == uid):
                                return _Cur([r])
                            return _Cur([])
                    return _Cur([])

            return _ConnCtx()

        async def close(self):
            self.closed = True

    class _FakeSaver:
        def __init__(self, pool: Any) -> None:
            self.pool = pool
            self.setup_called = False

        async def setup(self) -> None:
            self.setup_called = True

    class _FakeStore:
        def __init__(self, pool: Any, *, index: dict[str, Any]) -> None:
            self.pool = pool
            self.index = index
            self.setup_called = False
            self.data: dict[tuple[tuple[str, str, str], str], dict[str, Any]] = {}

        async def setup(self) -> None:
            self.setup_called = True

        async def aput(self, namespace: tuple[str, str, str], key: str, value: dict[str, Any]) -> None:
            self.data[(namespace, key)] = value

        async def asearch(self, namespace: tuple[str, str, str], *, query: str | None = None, limit: int = 5):
            out = []
            for (ns, k), val in self.data.items():
                if ns == namespace:
                    out.append(types.SimpleNamespace(key=k, value=val, score=1.0))
            return out[:limit]

    fake_pool = _FakePool()
    settings = AdapterSettings(mode="production", postgres_dsn="postgresql://fake/db", dense_dim=128)
    bundle = await create_postgres_persistence(
        settings,
        pool=fake_pool,
        saver_cls=_FakeSaver,
        store_cls=_FakeStore,
    )
    assert bundle.checkpointer.setup_called is True
    assert bundle.pg_store.setup_called is True
    assert bundle.checkpointer.pool is fake_pool
    assert bundle.pg_store.pool is fake_pool
    assert bundle.pg_store.index["dims"] == 128
    assert bundle.pg_store.index["fields"] == ["text"]

    # Verify PII redaction + strict tenant/user/org_rules namespacing
    assert isinstance(bundle.memory_store, PostgresLongTermMemoryStore)
    saved = await bundle.memory_store.aput_memory(
        tenant_id="tenant-a",
        user_id="alice",
        namespace="profile",
        content="Email me at alice@example.com for invoice updates.",
    )
    assert "alice@example.com" not in saved.content
    await bundle.memory_store.aput_memory(
        tenant_id="tenant-a",
        user_id="alice",
        namespace="org_rules",
        content="Always cite page numbers.",
    )

    alice_mems = await bundle.memory_store.asearch_memories(tenant_id="tenant-a", user_id="alice", query="invoice")
    assert len(alice_mems) == 2
    bob_mems = await bundle.memory_store.asearch_memories(tenant_id="tenant-a", user_id="bob", query="invoice")
    assert len(bob_mems) == 1
    assert bob_mems[0].namespace == "org_rules"
    assert await bundle.memory_store.asearch_memories(tenant_id="tenant-b", user_id="alice") == []

    # Verify PostgresSkillRegistry persists & enforces visibility
    pg_skills = PostgresSkillRegistry(fake_pool)
    await pg_skills.setup()
    await pg_skills.aregister_skill(
        tenant_id="tenant-a",
        owner_user_id="alice",
        name="audit-playbook",
        description="Audit financial statements.",
        instructions="Verify all subtotals.",
        visibility="personal",
    )
    assert len(await pg_skills.alist_visible("tenant-a", "alice")) == 1
    assert len(await pg_skills.alist_visible("tenant-a", "bob")) == 0
    assert len(await pg_skills.alist_visible("tenant-b", "alice")) == 0

    await bundle.close()
    assert fake_pool.closed is True


# --- (b) Qdrant Collection Schema & Single query_points() RRF Payload Construction ---


def test_qdrant_collection_bootstrap_and_single_rrf_query_points_payload():
    spec = build_qdrant_collection_spec("corbel_chunks", 1536)
    assert spec["vectors_config"][DENSE_VECTOR_NAME] == {"size": 1536, "distance": "Cosine"}
    assert spec["sparse_vectors_config"][SPARSE_VECTOR_NAME] == {"modifier": "idf"}
    assert spec["quantization_config"]["scalar"]["type"] == "int8"
    assert {"field_name": "tenant_id", "type": "keyword", "is_tenant": True} in spec["payload_indexes"]

    # Fake qdrant_client.models capturing exact constructor arguments
    def _rec(kind: str):
        def _ctor(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"_kind": kind, "_args": args, **kwargs}
        return _ctor

    fake_models = types.SimpleNamespace(
        Distance=types.SimpleNamespace(COSINE="Cosine"),
        Modifier=types.SimpleNamespace(IDF="idf"),
        ScalarType=types.SimpleNamespace(INT8="int8"),
        Fusion=types.SimpleNamespace(RRF="rrf"),
        VectorParams=_rec("VectorParams"),
        SparseVectorParams=_rec("SparseVectorParams"),
        ScalarQuantization=_rec("ScalarQuantization"),
        ScalarQuantizationConfig=_rec("ScalarQuantizationConfig"),
        KeywordIndexParams=_rec("KeywordIndexParams"),
        Filter=_rec("Filter"),
        FieldCondition=_rec("FieldCondition"),
        MatchValue=_rec("MatchValue"),
        PointStruct=_rec("PointStruct"),
        Document=_rec("Document"),
        Prefetch=_rec("Prefetch"),
        FusionQuery=_rec("FusionQuery"),
    )

    class _FakeQdrantClient:
        def __init__(self) -> None:
            self.created_collections: list[dict[str, Any]] = []
            self.payload_indexes: list[dict[str, Any]] = []
            self.upserts: list[dict[str, Any]] = []
            self.query_calls: list[dict[str, Any]] = []

        def collection_exists(self, name: str) -> bool:
            return False

        def create_collection(self, **kwargs: Any) -> None:
            self.created_collections.append(kwargs)

        def create_payload_index(self, **kwargs: Any) -> None:
            self.payload_indexes.append(kwargs)

        def upsert(self, **kwargs: Any) -> None:
            self.upserts.append(kwargs)

        def query_points(self, **kwargs: Any) -> Any:
            self.query_calls.append(kwargs)
            return types.SimpleNamespace(
                points=[
                    types.SimpleNamespace(
                        id="pt-1",
                        score=0.876543,
                        payload={
                            "tenant_id": "tenant-a",
                            "doc_id": "doc-1",
                            "page": 2,
                            "section": "Table 1",
                            "bbox": [1.0, 2.0, 3.0, 4.0],
                            "text": "ZATCA clearance requires XML stamping.",
                        },
                    )
                ]
            )

    fake_client = _FakeQdrantClient()
    store = QdrantHybridStore(
        collection_name="corbel_chunks",
        dense_dim=64,
        client=fake_client,
        models_module=fake_models,
    )

    chunk = DocumentChunk(
        point_id=deterministic_chunk_id("tenant-a", "doc-1", 0, "ZATCA clearance"),
        tenant_id="tenant-a",
        doc_id="doc-1",
        chunk_index=0,
        text="ZATCA clearance",
        page=2,
        section="Table 1",
        bbox=(1.0, 2.0, 3.0, 4.0),
        dense_vector=[0.1] * 64,
    )
    store.upsert_chunks(tenant_id="tenant-a", chunks=[chunk])

    # Verify collection schema bootstrap
    assert len(fake_client.created_collections) == 1
    cc = fake_client.created_collections[0]
    assert cc["collection_name"] == "corbel_chunks"
    assert cc["vectors_config"][DENSE_VECTOR_NAME]["size"] == 64
    assert cc["vectors_config"][DENSE_VECTOR_NAME]["distance"] == "Cosine"
    assert cc["sparse_vectors_config"][SPARSE_VECTOR_NAME]["modifier"] == "idf"
    assert cc["quantization_config"]["scalar"]["type"] == "int8"

    tenant_idx = [p for p in fake_client.payload_indexes if p["field_name"] == "tenant_id"]
    assert len(tenant_idx) == 1
    assert tenant_idx[0]["field_schema"]["is_tenant"] is True

    # Verify single query_points() call with dense + Qdrant/bm25 prefetch + RRF + tenant filter
    hits = store.hybrid_search(
        tenant_id="tenant-a",
        query="ZATCA XML stamping",
        query_dense=[0.2] * 64,
        query_sparse=DummyEmbeddingProvider().embed_sparse_bm25(["ZATCA XML stamping"])[0],
        top_k=5,
    )
    assert len(fake_client.query_calls) == 1
    qcall = fake_client.query_calls[0]
    assert qcall["collection_name"] == "corbel_chunks"
    assert qcall["query"] == {"_kind": "FusionQuery", "_args": (), "fusion": "rrf"}
    assert len(qcall["prefetch"]) == 2
    assert qcall["prefetch"][0]["using"] == DENSE_VECTOR_NAME
    assert qcall["prefetch"][1]["using"] == SPARSE_VECTOR_NAME
    assert qcall["prefetch"][1]["query"] == {
        "_kind": "Document",
        "_args": (),
        "text": "ZATCA XML stamping",
        "model": BM25_MODEL_NAME,
    }
    assert qcall["query_filter"]["must"][0]["key"] == "tenant_id"
    assert qcall["query_filter"]["must"][0]["match"]["value"] == "tenant-a"
    assert hits[0]["doc_id"] == "doc-1"
    assert hits[0]["bbox"] == [1.0, 2.0, 3.0, 4.0]


# --- (c) Redis corpus_epoch Atomic Key & RedisVL FilterExpression Cache Isolation ---


def test_redis_corpus_epoch_and_redisvl_filter_expression_isolation():
    class _FakeRedis:
        def __init__(self) -> None:
            self.kv: dict[str, int] = {}

        def get(self, key: str) -> str | None:
            return str(self.kv[key]) if key in self.kv else None

        def incr(self, key: str) -> int:
            self.kv[key] = self.kv.get(key, 0) + 1
            return self.kv[key]

    fake_redis = _FakeRedis()
    epoch_store = RedisCorpusEpochStore(redis_client=fake_redis)
    assert corpus_epoch_redis_key("tenant-a") == "corbel:epoch:tenant-a"
    assert epoch_store.get_epoch("tenant-a") == 0
    assert epoch_store.bump_epoch("tenant-a") == 1
    assert epoch_store.bump_epoch("tenant-a") == 2
    assert epoch_store.get_epoch("tenant-b") == 0
    assert fake_redis.kv["corbel:epoch:tenant-a"] == 2

    # Fake RedisVL FilterExpression DSL (Tag & Num)
    class _Expr:
        def __init__(self, desc: str) -> None:
            self.desc = desc

        def __and__(self, other: "_Expr") -> "_Expr":
            return _Expr(f"({self.desc} AND {other.desc})")

    class _Tag:
        def __init__(self, field: str) -> None:
            self.field = field

        def __eq__(self, value: Any) -> _Expr:
            return _Expr(f"TAG:{self.field}=={value}")

    class _Num:
        def __init__(self, field: str) -> None:
            self.field = field

        def __eq__(self, value: Any) -> _Expr:
            return _Expr(f"NUM:{self.field}=={value}")

    expr = build_redisvl_filter_expression("tenant-a", 2, tag_cls=_Tag, num_cls=_Num)
    assert expr.desc == "(TAG:tenant_id==tenant-a AND NUM:corpus_epoch==2)"

    class _FakeRedisVLCache:
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []
            self.last_filter_expr: Any = None

        def store(self, *, prompt: str, response: str, vector: list[float], filters: dict[str, Any]) -> None:
            self.records.append({"prompt": prompt, "response": response, "filters": filters})

        def check(self, *, prompt: str, vector: list[float], filter_expression: Any, num_results: int = 1):
            self.last_filter_expr = filter_expression
            for rec in self.records:
                expected = f"(TAG:tenant_id=={rec['filters']['tenant_id']} AND NUM:corpus_epoch=={rec['filters']['corpus_epoch']})"
                if filter_expression.desc == expected:
                    return [{"response": rec["response"]}]
            return []

    fake_vl = _FakeRedisVLCache()
    cache = RedisVLSemanticCache(cache_client=fake_vl, tag_cls=_Tag, num_cls=_Num)

    cache.store(
        tenant_id="tenant-a",
        corpus_epoch=1,
        query="refund policy",
        query_vec=[1.0, 0.0],
        response={"grounded": True, "results": [{"doc_id": "d1"}]},
    )

    # Same tenant + same epoch -> cache hit
    hit = cache.lookup(tenant_id="tenant-a", corpus_epoch=1, query="refund policy", query_vec=[1.0, 0.0])
    assert hit is not None and hit["cache_hit"] is True

    # Cross-tenant -> cache miss
    assert cache.lookup(tenant_id="tenant-b", corpus_epoch=1, query="refund policy", query_vec=[1.0, 0.0]) is None

    # Bumped corpus_epoch -> automatic cache invalidation (miss)
    assert cache.lookup(tenant_id="tenant-a", corpus_epoch=2, query="refund policy", query_vec=[1.0, 0.0]) is None


# --- (d) Docling Serve v2 Parser + Async Ingestion Enqueue / Worker Flow ---


def test_docling_serve_v2_parser_preserves_tables_headings_pages_bboxes_and_uuid5():
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "chunks": [
                    {
                        "text": "| Item | Tax |\n|---|---|\n| Invoice | 15% |",
                        "headings": ["Section 2", "VAT Table"],
                        "prov": [{"page_no": 4, "bbox": {"l": 10.5, "t": 20.0, "r": 300.0, "b": 120.5}}],
                    }
                ]
            }

    class _FakeHttp:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def post(self, url: str, *, data: dict[str, Any], files: dict[str, Any], timeout: float):
            self.calls.append({"url": url, "data": data, "files": files, "timeout": timeout})
            return _FakeResp()

    fake_http = _FakeHttp()
    parser = DoclingServeV2Parser(serve_url="http://docling:5001", http_client=fake_http)
    chunks = parser.parse_and_chunk(
        tenant_id="tenant-a",
        doc_id="doc-vat",
        filename="vat.pdf",
        raw_bytes=b"%PDF-1.7 dummy",
    )
    assert len(chunks) == 1
    c = chunks[0]
    assert fake_http.calls[0]["data"]["convert_pipeline"] == "standard"
    assert fake_http.calls[0]["data"]["convert_do_table_structure"] == "true"
    assert fake_http.calls[0]["data"]["chunking_use_markdown_tables"] == "true"
    assert c.page == 4
    assert c.section == "Section 2 > VAT Table"
    assert c.bbox == (10.5, 20.0, 300.0, 120.5)
    assert c.point_id == deterministic_chunk_id("tenant-a", "doc-vat", 0, c.text)

    vlm_parser = DoclingServeV2Parser(serve_url="http://docling:5001", pipeline="vlm", http_client=fake_http)
    vlm_parser.parse_and_chunk(
        tenant_id="tenant-a",
        doc_id="doc-vat",
        filename="vat.pdf",
        raw_bytes=b"%PDF-1.7 dummy",
    )
    assert fake_http.calls[1]["data"]["convert_pipeline"] == "vlm"
    assert fake_http.calls[1]["data"]["convert_vlm_pipeline_model"] == "granite_docling"


def test_async_ingestion_enqueue_202_and_worker_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    secret = "test-v17-async-ingest-secret-key-987654321"
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_JWT_SECRET", secret)
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / ".runtime"))

    auth = JWTAuthenticator(secret=secret, algorithm="HS256")
    token = auth.issue_token(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=["docs:write", "docs:read"],
    )
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app_module.app) as client:
        # Enqueue asynchronously via async_mode=true -> 202 Accepted
        resp = client.post(
            "/documents/ingest?async_mode=true&doc_id=doc-async-1",
            headers=headers,
            files={"file": ("policy.txt", b"ZATCA clearance SLA is 200ms.", "text/plain")},
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "queued"
        assert body["s3_uri"] == build_s3_uri("corbel-docs", "tenant-a", "doc-async-1", "policy.txt")

        # Corpus is not indexed yet until worker consumes the stream
        assert app_module.app.state.rag_engine.get_corpus_epoch("tenant-a") == 0

        # Worker processes queued batch & acknowledges message
        worker: IngestionWorker = app_module.app.state.ingestion_worker
        processed = worker.run_once(count=5, block_ms=10)
        assert len(processed) == 1
        assert processed[0]["doc_id"] == "doc-async-1"
        assert processed[0]["chunks_indexed"] == 1
        assert processed[0]["corpus_epoch"] == 1

        # Now query finds the indexed document
        q_resp = client.post("/rag/query", headers=headers, json={"query": "ZATCA clearance SLA"})
        assert q_resp.status_code == 200
        assert q_resp.json()["grounded"] is True
        assert q_resp.json()["results"][0]["doc_id"] == "doc-async-1"

        # Delete job bumps epoch atomically and removes document
        worker.enqueue_delete(tenant_id="tenant-a", doc_id="doc-async-1", s3_uri=body["s3_uri"])
        del_results = worker.run_once(count=5, block_ms=10)
        assert del_results[0]["deleted"] is True
        assert del_results[0]["corpus_epoch"] == 2


# --- (e) Skill + Memory Injection, Short-Term Trimming & RAG MCP Harness Wiring ---


def test_skill_and_memory_injection_into_harness_turn_and_rag_mcp_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    secret = "test-v17-harness-turn-secret-key-55555555"
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_JWT_SECRET", secret)
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / ".runtime"))

    captured_kwargs: list[dict[str, Any]] = []

    class _FakeAgent:
        async def aget_state(self, config: dict[str, Any]):
            return types.SimpleNamespace(next=())

        async def ainvoke(self, payload: dict[str, Any], config: dict[str, Any]):
            return {"messages": [AIMessage(content="Harness turn completed.")]}

    def _capture_create_deep_agent(**kwargs: Any):
        captured_kwargs.append(kwargs)
        return _FakeAgent()

    monkeypatch.setattr("core.engine.create_deep_agent", _capture_create_deep_agent)

    auth = JWTAuthenticator(secret=secret, algorithm="HS256")
    token = auth.issue_token(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=["chat:run", "docs:read", "skills:write", "skills:admin"],
    )
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app_module.app) as client:
        # Register a skill and a long-term memory with PII
        assert client.post(
            "/skills",
            headers=headers,
            json={
                "name": "zatca-auditor",
                "description": "Audit ZATCA XML invoices.",
                "instructions": "SECRET_SKILL_STEP: Always verify cryptographic stamp.",
                "visibility": "tenant",
            },
        ).status_code == 200

        assert client.post(
            "/memory",
            headers=headers,
            json={
                "namespace": "profile",
                "content": "Prefer executive bullet tables; contact alice@corp.example.",
            },
        ).status_code == 200

        assert client.post("/threads", headers=headers, json={"thread_id": "t-turn-1"}).status_code == 200

        # Turn 1 (unpinned): catalog description + redacted memory injected, full skill instructions NOT injected
        r1 = client.post(
            "/threads/t-turn-1/chat",
            headers=headers,
            json={"message": "Prepare executive bullet tables for ZATCA"},
        )
        assert r1.status_code == 200, r1.text
        prompt_unpinned = captured_kwargs[-1]["system_prompt"]
        assert "zatca-auditor: Audit ZATCA XML invoices." in prompt_unpinned
        assert "SECRET_SKILL_STEP" not in prompt_unpinned
        assert "Prefer executive bullet tables" in prompt_unpinned
        assert "alice@corp.example" not in prompt_unpinned

        # Verify ShortTermContextTrimMiddleware is wired in agent middleware
        mws = captured_kwargs[-1]["middleware"]
        assert any(isinstance(m, ShortTermContextTrimMiddleware) for m in mws)

        # Turn 2 (pinned): full skill instructions ARE injected
        r2 = client.post(
            "/threads/t-turn-1/chat",
            headers=headers,
            json={"message": "Audit invoice #42", "pinned_skill": "zatca-auditor"},
        )
        assert r2.status_code == 200, r2.text
        prompt_pinned = captured_kwargs[-1]["system_prompt"]
        assert "[ACTIVE SKILL: zatca-auditor]" in prompt_pinned
        assert "SECRET_SKILL_STEP: Always verify cryptographic stamp." in prompt_pinned

    # Verify "rag" MCP server policy injects CORBEL_TENANT_ID and marks rag_search read-only
    allowlist = default_mcp_allowlist()
    assert "rag" in allowlist
    rag_spec = allowlist["rag"]
    conn = rag_spec.connection_for_tenant("tenant-a")
    assert conn["env"]["CORBEL_TENANT_ID"] == "tenant-a"
    assert rag_spec.classify_tool("rag_rag_search") == ("mcp:read", False)


def test_frontend_ui_served_cleanly_with_v17_endpoints_and_no_xss_sinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_JWT_SECRET", "test-v17-ui-contract-secret-key-11111111")
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / ".runtime"))

    with TestClient(app_module.app) as client:
        res = client.get("/")
        assert res.status_code == 200
        html = res.text

    assert "innerHTML" not in html
    for expected in (
        "/documents/ingest",
        "/rag/query",
        "/skills/import",
        "/skills",
        "/memory",
        "/approvals/pending",
        "/audit",
        "/resume",
        "/abort",
        "/pending",
        "pinned_skill",
        "chain_valid",
    ):
        assert expected in html, f"Expected UI wiring reference {expected!r} in web/index.html"


def test_openai_adapters_auto_switch_by_api_key(monkeypatch: pytest.MonkeyPatch):
    # Blank or placeholder key -> falls back cleanly to local 1536-dim embeddings & local grader
    monkeypatch.setenv("OPENAI_API_KEY", "")
    prod_cfg = AdapterSettings(
        mode="production",
        embedding_model="text-embedding-3-small",
        grader_model="gpt-6-luna",
        dense_dim=1536,
    )
    emb = build_embedding_provider(prod_cfg)
    grader = build_grader_provider(prod_cfg)
    assert isinstance(emb, OpenAIEmbeddingProvider)
    assert isinstance(grader, LLMGraderProvider)
    assert grader.model_name == "openai:gpt-6-luna"

    vecs = emb.embed_dense(["ZATCA clearance"])
    assert len(vecs) == 1 and len(vecs[0]) == 1536
    assert grader.grade_relevance("ZATCA clearance", ["ZATCA clearance is mandatory"]) is True

    # Placeholder key also falls back cleanly
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-docker-placeholder")
    assert len(emb.embed_dense(["test"])[0]) == 1536

    # Real key -> invokes OpenAI client / chat model
    called: list[str] = []

    class _FakeEmbedClient:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            called.append("openai_embed")
            return [[0.5] * 1536 for _ in texts]

    class _FakeChatModel:
        def invoke(self, prompt: str) -> Any:
            called.append("openai_grader")
            return types.SimpleNamespace(content="YES")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-real-key-value")
    real_emb = OpenAIEmbeddingProvider(
        model="text-embedding-3-small",
        dimensions=1536,
        client=_FakeEmbedClient(),
    )
    real_grader = LLMGraderProvider(model_name="gpt-6-luna", model=_FakeChatModel())
    assert real_emb.embed_dense(["hello"])[0][0] == 0.5
    assert real_grader.grade_relevance("hello", ["hello world"]) is True
    assert called == ["openai_embed", "openai_grader"]
