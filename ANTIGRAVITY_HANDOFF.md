# Corbel v17 Starter — Antigravity Implementation & Deployment Guide

## What Is Already Wired in `corbel-v17-starter`
- **Hardened Core (`v16.9`):** JWT auth, tenant-scoped threads, separation-of-duties HITL approvals, tamper-evident audit chains, and all 112 existing governance tests preserved.
- **Modular Adapters (`core/adapters.py`):** Defaults to `CORBEL_ADAPTER_MODE=dummy` (deterministic hash dense+BM25 embeddings, scripted CRAG grader/rewriter, offline web fallback) so local dev and `pytest` run with zero GPU/API cost.
- **Docling v2 2B Ingestion (`ingestion/docling_parser.py`):** Deterministic UUIDv5 chunk IDs, provenance metadata, dual dense + BM25 indexing, and atomic tenant `corpus_epoch` cache invalidation.
- **Agentic Hybrid RAG (`mcp_servers/rag_server.py`):** Tenant + `corpus_epoch` semantic cache -> Dense + BM25 + RRF -> 2-retry CRAG rewrite loop -> tenant policy-gated web fallback, registered as read-only `"rag"` MCP server in `core/mcp_policy.py`.
- **Short- & Long-Term Memory (`core/memory.py`):** Bounded context window trimming + PII-redacted `(tenant_id, user_id, namespace)` long-term memory store.
- **Frontend Skill Builder & Upload Separation (`core/skills.py` & `api/app.py`):** `POST /skills` and `POST /skills/import` (with zip traversal/symlink protection) strictly separated from `POST /documents/ingest`.

## Remaining Production Wiring Tasks for Antigravity
1. Swap `DummyEmbeddingProvider`, `DummyGraderLLM`, `StubDoclingV2Parser`, and in-memory Qdrant/Redis/Postgres adapters when `CORBEL_ADAPTER_MODE=production` using `docker-compose.yml` (`pgvector/pgvector:pg17`, `qdrant/qdrant`, `redis/redis-stack-server`).
2. Connect `Docling Serve` (`ibm-granite/granite-docling-2b-v2`) + `HybridChunker` to an async Redis Streams worker for 1M-document ingestion throughput.
3. Run the production smoke test suite (`pytest -v`) and deploy via `docker compose up -d --build`.
