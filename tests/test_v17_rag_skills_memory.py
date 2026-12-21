"""Production-essential smoke tests for Corbel v17 (Hybrid RAG, CRAG, Memory, and Skill vs. Document separation)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app
from core.auth import JWTAuthenticator
from core.memory import TenantLongTermMemoryStore, trim_short_term_messages
from core.skills import extract_skill_from_zip
from ingestion.docling_parser import IngestionPipeline
from mcp_servers.rag_server import HybridAgenticRagEngine


def test_hybrid_rag_tenant_isolation_epoch_cache_and_web_fallback():
    rag = HybridAgenticRagEngine()
    ingestor = IngestionPipeline(rag_engine=rag)

    ingestor.ingest_bytes(
        tenant_id="tenant-a",
        doc_id="doc-1",
        filename="zatca.txt",
        raw_bytes=b"ZATCA Phase 2 requires cryptographic XML invoice stamping and clearance.",
    )

    res1 = rag.query(tenant_id="tenant-a", query="ZATCA cryptographic XML stamping")
    assert res1["grounded"] is True
    assert res1["cache_hit"] is False
    assert res1["results"][0]["doc_id"] == "doc-1"

    res2 = rag.query(tenant_id="tenant-a", query="ZATCA cryptographic XML stamping")
    assert res2["cache_hit"] is True

    res_b = rag.query(tenant_id="tenant-b", query="ZATCA cryptographic XML stamping")
    assert res_b["grounded"] is False
    assert res_b["cache_hit"] is False
    assert res_b["results"] == []

    ingestor.ingest_bytes(
        tenant_id="tenant-a",
        doc_id="doc-2",
        filename="zatca_v2.txt",
        raw_bytes=b"ZATCA Phase 2 clearance API v2 update.",
    )
    res3 = rag.query(tenant_id="tenant-a", query="ZATCA cryptographic XML stamping")
    assert res3["cache_hit"] is False
    assert res3["corpus_epoch"] == 2

    rag.set_tenant_web_fallback("tenant-b", True)
    res_b_web = rag.query(tenant_id="tenant-b", query="unindexed external market regulation")
    assert res_b_web["web_fallback_used"] is True
    assert res_b_web["results"][0]["source"] == "web"


def test_long_term_memory_tenant_isolation_and_short_term_trimming():
    store = TenantLongTermMemoryStore()
    store.put_memory(
        tenant_id="tenant-a",
        user_id="alice",
        namespace="profile",
        content="Prefer concise bullet summaries.",
    )
    store.put_memory(
        tenant_id="tenant-a",
        user_id="alice",
        namespace="org_rules",
        content="Always cite document page numbers.",
    )

    alice_mems = store.search_memories(tenant_id="tenant-a", user_id="alice", query="summaries")
    assert len(alice_mems) == 2

    bob_mems = store.search_memories(tenant_id="tenant-a", user_id="bob", query="summaries")
    assert len(bob_mems) == 1
    assert bob_mems[0].namespace == "org_rules"

    assert store.search_memories(tenant_id="tenant-b", user_id="alice") == []

    trimmed = trim_short_term_messages(
        [{"role": "system", "content": "sys"}]
        + [{"role": "user", "content": f"turn-{i} " + ("x" * 200)} for i in range(10)],
        max_messages=3,
        max_chars=700,
    )
    assert trimmed[0]["role"] == "system"
    assert len(trimmed) <= 4


def test_api_separates_skills_from_documents_and_blocks_zip_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    secret = "test-v17-secret-key-with-high-entropy-123456"
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_JWT_SECRET", secret)
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / ".runtime"))

    auth = JWTAuthenticator(secret=secret, algorithm="HS256")
    token_a = auth.issue_token(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=["chat:run", "docs:read", "docs:write", "skills:write", "skills:admin"],
    )
    headers_a = {"Authorization": f"Bearer {token_a}"}

    with TestClient(app) as client:
        r_skill = client.post(
            "/skills",
            headers=headers_a,
            json={
                "name": "financial-audit",
                "description": "Audit financial tables with page citations.",
                "instructions": "Always verify totals before answering.",
                "visibility": "tenant",
            },
        )
        assert r_skill.status_code == 200, r_skill.text

        skill_md = b"---\nname: rogue-skill\ndescription: test\n---\nPlaybook body"
        r_wrong = client.post(
            "/documents/ingest",
            headers=headers_a,
            files={"file": ("SKILL.md", skill_md, "text/markdown")},
        )
        assert r_wrong.status_code == 422

        r_doc = client.post(
            "/documents/ingest",
            headers=headers_a,
            files={"file": ("policy.txt", b"Refunds require manager approval within 14 days.", "text/plain")},
        )
        assert r_doc.status_code == 200
        assert r_doc.json()["chunks_indexed"] == 1

        r_q = client.post("/rag/query", headers=headers_a, json={"query": "Refunds manager approval"})
        assert r_q.status_code == 200
        assert r_q.json()["grounded"] is True

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../SKILL.md", "---\nname: bad\ndescription: bad\n---\nbody")
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_skill_from_zip(buf.getvalue())
