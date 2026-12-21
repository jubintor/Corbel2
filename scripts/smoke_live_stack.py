"""Standalone live end-to-end smoke test against Docker Compose stack (http://127.0.0.1:8000).

Verifies:
1. GET / serves the Corbel v17 web UI (200 OK).
2. POST /documents/ingest indexes a document for tenant-a and increments Redis corpus_epoch.
3. POST /rag/query returns grounded results on call 1 (cache_hit=false) and hits RedisVL
   semantic cache on call 2 (cache_hit=true).
4. tenant-b gets zero leaked chunks, zero cache hits, and zero skills from tenant-a.
5. Uploading a SKILL.md to POST /documents/ingest returns 422, while POST /skills and
   GET /skills succeed for tenant-a (persisted in PostgreSQL).
6. POST /memory and GET /memory persist and isolate (tenant_id, user_id) entries in PostgreSQL.
7. GET /audit returns chain_valid=true with recorded events.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.auth import JWTAuthenticator

BASE_URL = os.getenv("CORBEL_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
JWT_SECRET = os.getenv(
    "CORBEL_JWT_SECRET",
    "c0rb3l-l0c4l-d0ck3r-v17-k9XmP2vL8qR5nW3zT7yF6B4",
)


def main() -> None:
    auth = JWTAuthenticator(secret=JWT_SECRET, algorithm="HS256")
    run_id = uuid.uuid4().hex[:8]
    tenant_a = f"tenant-a-{run_id}"
    tenant_b = f"tenant-b-{run_id}"

    tok_a = auth.issue_token(
        tenant_id=tenant_a,
        user_id="alice",
        scopes=["chat:run", "docs:read", "docs:write", "skills:write", "skills:admin", "audit:read"],
    )
    tok_b = auth.issue_token(
        tenant_id=tenant_b,
        user_id="bob",
        scopes=["chat:run", "docs:read", "docs:write", "skills:write", "audit:read"],
    )
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # Bypass any system HTTP proxy for local 127.0.0.1
    with httpx.Client(base_url=BASE_URL, timeout=60.0, trust_env=False) as client:
        # 0. Health check
        r_health = client.get("/health")
        assert r_health.status_code == 200, f"/health failed: {r_health.status_code} {r_health.text}"
        print(f"[PASS] GET /health -> {r_health.json()}")

        # 1. GET / serves Corbel v17 web UI
        r_ui = client.get("/")
        assert r_ui.status_code == 200, f"GET / failed: {r_ui.status_code}"
        assert "Corbel v17" in r_ui.text, "GET / did not serve Corbel v17 web UI"
        print("[PASS] GET / serves Corbel v17 web UI (200 OK)")

        # 2. POST /documents/ingest for tenant-a -> indexes into Qdrant & bumps Redis corpus_epoch
        doc_id = f"doc-{run_id}"
        doc_bytes = (
            f"ZATCA Phase 2 clearance requires cryptographic XML stamping and QR validation ({run_id})."
        ).encode("utf-8")
        r_ing = client.post(
            f"/documents/ingest?doc_id={doc_id}",
            headers=hdr_a,
            files={"file": ("zatca_guide.txt", doc_bytes, "text/plain")},
        )
        assert r_ing.status_code == 200, f"Ingest failed: {r_ing.status_code} {r_ing.text}"
        ing_data = r_ing.json()
        assert ing_data["chunks_indexed"] >= 1, f"Expected chunks_indexed >= 1: {ing_data}"
        assert ing_data["corpus_epoch"] >= 1, f"Expected corpus_epoch >= 1: {ing_data}"
        print(
            f"[PASS] POST /documents/ingest ({tenant_a}) -> "
            f"chunks_indexed={ing_data['chunks_indexed']}, corpus_epoch={ing_data['corpus_epoch']}"
        )

        # 3. POST /rag/query call 1 (cache_hit=false) and call 2 (cache_hit=true)
        query_text = f"ZATCA cryptographic XML stamping {run_id}"
        r_q1 = client.post("/rag/query", headers=hdr_a, json={"query": query_text, "top_k": 5})
        assert r_q1.status_code == 200, f"RAG query 1 failed: {r_q1.status_code} {r_q1.text}"
        q1 = r_q1.json()
        assert q1["grounded"] is True, f"Expected grounded=True on call 1: {q1}"
        assert q1["cache_hit"] is False, f"Expected cache_hit=False on call 1: {q1}"
        assert any(hit["doc_id"] == doc_id for hit in q1["results"]), f"Missing {doc_id} in hits: {q1}"
        print(
            f"[PASS] POST /rag/query #1 ({tenant_a}) -> grounded=True, cache_hit=False, "
            f"corpus_epoch={q1['corpus_epoch']}, hits={len(q1['results'])}"
        )

        r_q2 = client.post("/rag/query", headers=hdr_a, json={"query": query_text, "top_k": 5})
        assert r_q2.status_code == 200, f"RAG query 2 failed: {r_q2.status_code} {r_q2.text}"
        q2 = r_q2.json()
        assert q2["cache_hit"] is True, f"Expected cache_hit=True on call 2: {q2}"
        print(f"[PASS] POST /rag/query #2 ({tenant_a}) -> cache_hit=True (RedisVL SemanticCache)")

        # 4. tenant-b gets zero leaked chunks and zero cache hits
        r_qb = client.post("/rag/query", headers=hdr_b, json={"query": query_text, "top_k": 5})
        assert r_qb.status_code == 200, f"RAG query tenant-b failed: {r_qb.status_code} {r_qb.text}"
        qb = r_qb.json()
        assert qb["cache_hit"] is False, f"Cross-tenant cache leak for tenant-b: {qb}"
        assert qb["grounded"] is False and qb["results"] == [], f"Cross-tenant chunk leak: {qb}"
        print(f"[PASS] Tenant isolation ({tenant_b}) -> 0 leaked chunks, cache_hit=False")

        # 5. SKILL.md rejected (422) on /documents/ingest; POST /skills & GET /skills succeed & isolate
        skill_md = b"---\nname: rogue-skill\ndescription: should fail on docs ingest\n---\nBody"
        r_bad = client.post(
            "/documents/ingest",
            headers=hdr_a,
            files={"file": ("SKILL.md", skill_md, "text/markdown")},
        )
        assert r_bad.status_code == 422, f"Expected 422 for SKILL.md on /documents/ingest: {r_bad.status_code}"

        skill_name = f"zatca-audit-{run_id}"
        r_sk = client.post(
            "/skills",
            headers=hdr_a,
            json={
                "name": skill_name,
                "description": "Audit ZATCA XML invoices with page citations.",
                "instructions": "Always verify XML cryptographic signature and totals.",
                "allowed_tools": ["rag_rag_search"],
                "visibility": "tenant",
            },
        )
        assert r_sk.status_code == 200, f"POST /skills failed: {r_sk.status_code} {r_sk.text}"

        r_ska = client.get("/skills", headers=hdr_a)
        assert r_ska.status_code == 200
        assert any(s["name"] == skill_name for s in r_ska.json()["skills"]), "Skill missing for tenant-a"

        r_skb = client.get("/skills", headers=hdr_b)
        assert r_skb.status_code == 200
        assert r_skb.json()["skills"] == [], f"Cross-tenant skill leak to tenant-b: {r_skb.json()}"
        print(
            f"[PASS] Skills separation & Postgres persistence -> SKILL.md 422 on /documents/ingest, "
            f"'{skill_name}' visible to {tenant_a}, 0 visible to {tenant_b}"
        )

        # 6. POST /memory & GET /memory persist and isolate in PostgreSQL + redact PII
        r_mem_put = client.post(
            "/memory",
            headers=hdr_a,
            json={
                "namespace": "profile",
                "content": f"Prefer concise ZATCA tables ({run_id}); email alice@example.com",
            },
        )
        assert r_mem_put.status_code == 200, f"POST /memory failed: {r_mem_put.status_code} {r_mem_put.text}"
        saved_mem = r_mem_put.json()
        assert "alice@example.com" not in saved_mem["content"], f"PII not redacted: {saved_mem}"

        r_mem_a = client.get(f"/memory?q=ZATCA+{run_id}&limit=5", headers=hdr_a)
        assert r_mem_a.status_code == 200, f"GET /memory (tenant-a) failed: {r_mem_a.status_code} {r_mem_a.text}"
        assert any(run_id in m["content"] for m in r_mem_a.json()["memories"]), (
            f"Saved memory not returned for tenant-a: {r_mem_a.json()}"
        )

        r_mem_b = client.get(f"/memory?q=ZATCA+{run_id}&limit=5", headers=hdr_b)
        assert r_mem_b.status_code == 200
        assert r_mem_b.json()["memories"] == [], f"Cross-tenant memory leak: {r_mem_b.json()}"
        print(f"[PASS] PostgreSQL Long-Term Memory -> persisted, PII-redacted, isolated from {tenant_b}")

        # 7. GET /audit returns chain_valid=true with recorded events
        r_aud = client.get("/audit?limit=20", headers=hdr_a)
        assert r_aud.status_code == 200, f"GET /audit failed: {r_aud.status_code} {r_aud.text}"
        aud = r_aud.json()
        assert aud["chain_valid"] is True, f"Audit chain invalid: {aud}"
        assert len(aud["events"]) >= 2, f"Expected recorded audit events for tenant-a: {aud}"
        print(f"[PASS] GET /audit -> chain_valid=True, events={len(aud['events'])}")

    print("\nALL LIVE STACK SMOKE CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
