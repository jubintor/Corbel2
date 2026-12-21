"""FastAPI HTTP security contract tests (auth, RBAC, path traversal, allowlist, thread ownership, audit, v15.3 engine hardening)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from api import app as app_module
from core import engine as engine_module
from core.auth import Principal
from core.engine import (
    EngineConfig,
    SubAgentSpec,
    ToolRegistryProtocol,
    _build_interrupt_map,
    validate_engine_config,
)


class _DummyModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "test-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        yield c


def _auth_header(
    client: TestClient, tenant_id: str, user_id: str, scopes: list[str]
) -> dict[str, str]:
    token = app_module.app.state.auth.issue_token(
        tenant_id=tenant_id, user_id=user_id, scopes=scopes
    )
    return {"Authorization": f"Bearer {token}"}


def _locate_uploaded_docs_dir(runtime_root: Path, filename: str) -> Path:
    matches = list(runtime_root.rglob(filename))
    assert matches, f"Expected uploaded file {filename!r} under {runtime_root}"
    return matches[0].parent


def test_unauthenticated_and_forged_header_rejected_401(client: TestClient):
    assert client.post("/threads", json={}).status_code == 401
    # Forged legacy headers without a valid JWT are rejected
    res = client.post(
        "/threads",
        json={},
        headers={"X-Tenant-Id": "acme", "X-Scopes": "mcp:admin,hitl:approve"},
    )
    assert res.status_code == 401


def test_dev_token_disabled_by_default(client: TestClient):
    res = client.post("/auth/dev-token", json={"tenant_id": "acme", "user_id": "u1", "scopes": ["docs:read"]})
    assert res.status_code == 404


def test_path_traversal_thread_id_rejected_400(client: TestClient):
    headers = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write"])
    assert client.post("/threads", json={"thread_id": "../escape"}, headers=headers).status_code == 400
    assert client.get("/threads/..evil/files", headers=headers).status_code == 400


def test_mcp_connect_requires_admin_and_allowlist(client: TestClient):
    user_headers = _auth_header(client, "tenant-a", "alice", ["mcp:read", "mcp:write"])
    admin_headers = _auth_header(client, "tenant-a", "admin-1", ["mcp:admin"])

    # Non-admin denied
    assert client.post("/mcp/connect", json={"server_id": "comms"}, headers=user_headers).status_code == 403
    # Admin attempting non-allowlisted server denied
    assert client.post("/mcp/connect", json={"server_id": "evil-shell"}, headers=admin_headers).status_code == 403


def test_upload_requires_docs_write_and_enforces_thread_ownership(client: TestClient):
    alice_headers = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write"])
    bob_headers = _auth_header(client, "tenant-a", "bob", ["docs:read", "docs:write"])
    readonly_headers = _auth_header(client, "tenant-a", "viewer", ["docs:read"])

    t_res = client.post("/threads", json={"thread_id": "t-own-1"}, headers=alice_headers)
    assert t_res.status_code == 200

    # Read-only caller cannot upload
    res_ro = client.post(
        "/threads/t-own-1/upload",
        files={"file": ("notes.txt", b"hello")},
        headers=readonly_headers,
    )
    assert res_ro.status_code == 403

    # Alice (owner) can upload
    res_ok = client.post(
        "/threads/t-own-1/upload",
        files={"file": ("notes.txt", b"hello")},
        headers=alice_headers,
    )
    assert res_ok.status_code == 200

    # Bob (different user in SAME tenant) cannot read or upload to Alice's thread
    assert client.get("/threads/t-own-1/files", headers=bob_headers).status_code == 403
    assert (
        client.post(
            "/threads/t-own-1/upload",
            files={"file": ("hijack.txt", b"x")},
            headers=bob_headers,
        ).status_code
        == 403
    )


def test_resume_requires_hitl_approve_and_audit_is_tenant_isolated(client: TestClient):
    alice_a = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write", "audit:read"])
    bob_b = _auth_header(client, "tenant-b", "bob", ["audit:read"])

    # Trigger an audited action for tenant-a
    client.post("/threads", json={"thread_id": "t-aud-1"}, headers=alice_a)
    client.post(
        "/threads/t-aud-1/upload",
        files={"file": ("a.txt", b"data")},
        headers=alice_a,
    )

    # Resume without hitl:approve -> 403
    res_resume = client.post(
        "/threads/t-aud-1/resume",
        json={"decisions": {"intr-1:0": "approve"}},
        headers=alice_a,
    )
    assert res_resume.status_code == 403

    # Tenant A sees its events; Tenant B sees 0 events
    audit_a = client.get("/audit", headers=alice_a).json()
    audit_b = client.get("/audit", headers=bob_b).json()
    assert audit_a["chain_valid"] is True
    assert len(audit_a["events"]) >= 1
    assert audit_b["events"] == []


def test_dev_token_rejects_reverse_proxy_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_dev"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "test-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("CORBEL_DEV_MODE", "true")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        res_proxied = c.post(
            "/auth/dev-token",
            json={"tenant_id": "acme", "user_id": "u1", "scopes": ["docs:read"]},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert res_proxied.status_code == 403


def test_default_settings_startup_initializes_real_model_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify the app boots with default DEEPAGENTS_MODEL (openai:gpt-4.1-mini) without ImportError."""
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_default_boot"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "test-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-for-startup-check")
    monkeypatch.setenv("DEEPAGENTS_MODEL", "openai:gpt-4.1-mini")

    # Clear any injected fake model so lifespan runs real init_chat_model(DEFAULT_MODEL)
    app_module.app.state.model = None
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        res = c.get("/health")
        assert res.status_code == 200
        assert res.json()["version"] == app_module.API_VERSION
        assert app_module.app.state.model is not None


def test_dev_token_rejects_forwarded_and_x_real_ip_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_dev_proxy"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "test-secret-key-at-least-32-chars!!")
    monkeypatch.setenv("CORBEL_DEV_MODE", "true")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        for hdr in (
            {"Forwarded": "for=203.0.113.10;proto=https"},
            {"X-Real-IP": "203.0.113.10"},
        ):
            res = c.post(
                "/auth/dev-token",
                json={"tenant_id": "acme", "user_id": "u1", "scopes": ["docs:read"]},
                headers=hdr,
            )
            assert res.status_code == 403


def test_chat_requires_chat_run_scope_and_401_is_generic(client: TestClient):
    res_401 = client.post("/threads", json={}, headers={"Authorization": "Bearer not.a.jwt"})
    assert res_401.status_code == 401
    assert res_401.json()["detail"] == "Invalid or missing authentication credentials."

    no_chat_headers = _auth_header(client, "tenant-a", "alice", ["docs:read"])
    res_403 = client.post(
        "/threads/t-chat-1/chat",
        json={"message": "hello"},
        headers=no_chat_headers,
    )
    assert res_403.status_code == 403


def test_upload_rejects_dot_and_dotdot_filenames(client: TestClient):
    headers = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write"])
    client.post("/threads", json={"thread_id": "t-up-1"}, headers=headers)
    for bad_name in (".", ".."):
        res = client.post(
            "/threads/t-up-1/upload",
            files={"file": (bad_name, b"hello")},
            headers=headers,
        )
        assert res.status_code == 400


def test_cors_wildcard_raises_value_error():
    with pytest.raises(ValueError, match="Wildcard"):
        app_module.parse_cors_origins("http://localhost:8000, *")


def test_asgi_upload_middleware_blocks_oversized_body_before_spooling():
    import asyncio

    async def dummy_app(scope, receive, send):
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break

    mw = app_module.UploadSizeLimitMiddleware(dummy_app, max_bytes=16)
    sent = []

    async def fake_receive():
        return {"type": "http.request", "body": b"x" * 32, "more_body": False}

    async def fake_send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": "POST", "path": "/threads/t1/upload", "headers": []}
    asyncio.run(mw(scope, fake_receive, fake_send))
    assert sent[0]["status"] == 413


def test_health_is_minimal_and_upload_records_sha256_and_pending_endpoint(client: TestClient):
    h = client.get("/health").json()
    assert h == {"status": "ok", "version": app_module.API_VERSION}
    assert "dev_mode" not in h
    assert "allowlisted_mcp_servers" not in h

    alice = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write", "audit:read"])
    approver = _auth_header(client, "tenant-a", "manager-bob", ["hitl:approve"])
    outsider = _auth_header(client, "tenant-a", "charlie", ["docs:read"])

    client.post("/threads", json={"thread_id": "t-v8-1"}, headers=alice)
    up = client.post(
        "/threads/t-v8-1/upload",
        files={"file": ("doc.txt", b"contract-content")},
        headers=alice,
    )
    assert up.status_code == 200
    expected_sha = hashlib.sha256(b"contract-content").hexdigest()
    assert up.json()["sha256"] == expected_sha

    # Approver and owner can query /pending; unrelated user without hitl:approve gets 403
    assert client.get("/threads/t-v8-1/pending", headers=alice).status_code == 200
    assert client.get("/threads/t-v8-1/pending", headers=approver).status_code == 200
    assert client.get("/threads/t-v8-1/pending", headers=outsider).status_code == 403


def test_upload_overwrite_protection_and_tenant_approvals_inbox_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_v9"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("CORBEL_TENANT_MAX_RPM", "1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok"), AIMessage(content="ok2")]))

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
        approver = _auth_header(c, "tenant-a", "manager-bob", ["hitl:approve"])

        c.post("/threads", json={"thread_id": "t-ov-1"}, headers=alice)
        r1 = c.post("/threads/t-ov-1/upload", files={"file": ("doc.txt", b"v1")}, headers=alice)
        assert r1.status_code == 200
        r2 = c.post("/threads/t-ov-1/upload", files={"file": ("doc.txt", b"v2")}, headers=alice)
        assert r2.status_code == 409
        r3 = c.post("/threads/t-ov-1/upload?overwrite=true", files={"file": ("doc.txt", b"v2")}, headers=alice)
        assert r3.status_code == 200

        assert c.get("/approvals/pending", headers=alice).status_code == 403
        assert c.get("/approvals/pending", headers=approver).status_code == 200

        c1 = c.post("/threads/t-ov-1/chat", json={"message": "hi"}, headers=alice)
        assert c1.status_code == 200
        c2 = c.post("/threads/t-ov-1/chat", json={"message": "hi again"}, headers=alice)
        assert c2.status_code == 429


def test_chat_does_not_mislabel_unrelated_runtime_error_as_pending_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_err"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")

    class _ExplodingModel(_DummyModel):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("Upstream LLM exploded")

    app_module.app.state.model = _ExplodingModel(messages=iter([]))
    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    ) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run"])
        c.post("/threads", json={"thread_id": "t-err-1"}, headers=alice)
        res = c.post("/threads/t-err-1/chat", json={"message": "hi"}, headers=alice)
        # Must NOT be 409 "Thread has pending actions..."
        assert res.status_code == 500


def test_revocations_file_denylist_and_corrupt_json_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rev_file = tmp_path / "revocations.json"
    rev_file.write_text(json.dumps({"tenant-a": {"bob": ["mcp:write"]}}), encoding="utf-8")

    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_rev"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("CORBEL_SCOPE_REVOCATIONS_FILE", str(rev_file))
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        # User NOT in revocations file has empty revoked set (NOT treated as revoked!)
        assert app_module.app.state.revoked_scopes_resolver("tenant-a", "alice") == frozenset()
        assert app_module.app.state.revoked_scopes_resolver("tenant-a", "bob") == frozenset({"mcp:write"})

        # Corrupting the file at runtime raises ScopeRevocationError -> 503 (never 400)
        rev_file.write_text("{bad-json", encoding="utf-8")
        app_module.app.state.state_store.set_pending_approval(
            "tenant-a", "t-rev-503", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}]
        )
        approver = _auth_header(c, "tenant-a", "manager-bob", ["hitl:approve"])
        res = c.post(
            "/threads/t-rev-503/resume",
            json={"decisions": {"i:0": "approve"}},
            headers=approver,
        )
        assert res.status_code == 503


def test_audit_full_query_param_detects_historical_row_tampering(client: TestClient):
    import sqlite3

    alice = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write", "audit:read", "audit:verify"])
    client.post("/threads", json={"thread_id": "t-tamp-1"}, headers=alice)
    client.post("/threads/t-tamp-1/upload", files={"file": ("a.txt", b"data")}, headers=alice)

    # First call primes incremental watermark
    r1 = client.get("/audit", headers=alice).json()
    assert r1["chain_valid"] is True
    assert r1["verification_mode"] == "full"

    # Tamper with row 1's reason without touching hash columns
    db_path = app_module.app.state.audit_store._db_path
    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TRIGGER trg_audit_logs_no_update")
    conn.execute("UPDATE audit_logs SET reason = 'TAMPERED' WHERE seq = 1")
    conn.commit()
    conn.close()

    # Full verification via ?full=true catches the historical tamper
    r_full = client.get("/audit?full=true", headers=alice).json()
    assert r_full["chain_valid"] is False
    assert r_full["verification_mode"] == "full"


def test_default_audit_endpoint_auto_detects_out_of_band_row_1_tamper(client: TestClient):
    import sqlite3

    alice = _auth_header(client, "tenant-a", "alice", ["docs:read", "docs:write", "audit:read"])
    client.post("/threads", json={"thread_id": "t-oob-1"}, headers=alice)
    client.post("/threads/t-oob-1/upload", files={"file": ("a.txt", b"data")}, headers=alice)

    # Prime watermark
    r1 = client.get("/audit", headers=alice).json()
    assert r1["chain_valid"] is True

    # External connection tampers with row 1 without touching hashes
    db_path = app_module.app.state.audit_store._db_path
    conn = sqlite3.connect(str(db_path))
    conn.execute("DROP TRIGGER trg_audit_logs_no_update")
    conn.execute("UPDATE audit_logs SET reason = 'OOB_TAMPERED' WHERE seq = 1")
    conn.commit()
    conn.close()

    # Even default GET /audit (WITHOUT ?full=true) detects external write via PRAGMA data_version
    r2 = client.get("/audit", headers=alice).json()
    assert r2["chain_valid"] is False
    assert r2["verification_mode"] == "full"


def test_audit_full_param_requires_audit_verify_scope(client: TestClient):
    read_only = _auth_header(client, "tenant-a", "alice", ["audit:read"])
    verifier = _auth_header(client, "tenant-a", "auditor", ["audit:read", "audit:verify"])

    assert client.get("/audit", headers=read_only).status_code == 200
    assert client.get("/audit?full=true", headers=read_only).status_code == 403
    assert client.get("/audit?full=true", headers=verifier).status_code == 200


def test_audit_strict_mode_blocks_startup_and_fails_health_and_chat_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sqlite3
    from core.audit import AuditStore

    rt = tmp_path / "runtime_strict"
    audit_db = rt / "corbel_audit.sqlite"
    anchor_file = rt / "anchors" / "audit_anchor.json"
    st = AuditStore(audit_db, anchor_path=anchor_file)
    st.record(event_type="e", decision="OK", reason="valid", tenant_id="tenant-a")
    st.close()

    # Tamper with the DB before startup
    conn = sqlite3.connect(str(audit_db))
    conn.execute("DROP TRIGGER trg_audit_logs_no_update")
    conn.execute("UPDATE audit_logs SET reason = 'TAMPERED' WHERE seq = 1")
    conn.commit()
    conn.close()

    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("CORBEL_AUDIT_STRICT", "true")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with pytest.raises(RuntimeError, match="CORBEL_AUDIT_STRICT"):
        with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)):
            pass

    # Now boot clean in strict mode, then flip audit_healthy=False -> /health and /chat return 503
    rt2 = tmp_path / "runtime_strict_clean"
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt2))
    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        assert c.get("/health").status_code == 200
        app_module.app.state.audit_healthy = False
        assert c.get("/health").status_code == 503
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run"])
        assert c.post("/threads/t1/chat", json={"message": "hi"}, headers=alice).status_code == 503


def test_mcp_disconnect_and_rehydrate_failure_isolation(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    admin = _auth_header(client, "tenant-a", "admin-1", ["mcp:admin", "chat:run", "audit:read"])
    user = _auth_header(client, "tenant-a", "alice", ["chat:run"])

    # Persist a server that fails to launch on rehydration
    app_module.app.state.state_store.register_tenant_mcp("tenant-a", "comms")

    async def _broken_connect(tenant_id: str, spec: Any):
        raise RuntimeError("MCP subprocess crashed")

    monkeypatch.setattr(app_module, "_connect_and_register_mcp_server", _broken_connect)

    # /chat still succeeds despite broken MCP server, and REHYDRATE_FAILED is audited
    client.post("/threads", json={"thread_id": "t-mcp-res"}, headers=user)
    res = client.post("/threads/t-mcp-res/chat", json={"message": "hello"}, headers=user)
    assert res.status_code == 200
    events = client.get("/audit", headers=admin).json()["events"]
    assert any(ev["decision"] == "REHYDRATE_FAILED" for ev in events)

    # Non-admin cannot disconnect; admin can disconnect and remove persisted registration
    assert client.post("/mcp/disconnect", json={"server_id": "comms"}, headers=user).status_code == 403
    disc = client.post("/mcp/disconnect", json={"server_id": "comms"}, headers=admin)
    assert disc.status_code == 200
    assert disc.json()["disconnected"] is True
    assert app_module.app.state.state_store.list_tenant_mcp_servers("tenant-a") == []


# ===========================================================================
# Post-v15.2 (v15.3-r4) Engine Hardening HTTP Contract Tests
# ===========================================================================


def test_chat_wires_typed_checkpointer_tool_call_limits_and_readonly_docs_permissions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end /chat must pass BaseCheckpointSaver, ToolCallLimitMiddleware, and /docs deny-write."""
    captured: dict[str, Any] = {}
    real_create = engine_module.create_deep_agent

    def _spy_create_deep_agent(*args: Any, **kwargs: Any):
        captured.update(kwargs)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(engine_module, "create_deep_agent", _spy_create_deep_agent)

    alice = _auth_header(client, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
    assert client.post("/threads", json={"thread_id": "t-v153-wire"}, headers=alice).status_code == 200
    res = client.post("/threads/t-v153-wire/chat", json={"message": "hello"}, headers=alice)
    assert res.status_code == 200

    assert isinstance(captured.get("checkpointer"), BaseCheckpointSaver)

    mw = captured.get("middleware") or []
    assert any(isinstance(m, ModelCallLimitMiddleware) for m in mw)
    tool_limit_mws = [m for m in mw if isinstance(m, ToolCallLimitMiddleware)]
    assert len(tool_limit_mws) == 1
    assert tool_limit_mws[0].exit_behavior == "end"

    perms = captured.get("permissions") or []
    assert any(p.paths == ["/docs/**"] and p.mode == "deny" and "write" in p.operations for p in perms)
    assert perms[-1].paths == ["/**"] and perms[-1].mode == "deny"

    # Every permitted tool must have an explicit boolean interrupt_on classification
    interrupt_on = captured.get("interrupt_on") or {}
    permitted_names = {t.name for t in (captured.get("tools") or [])}
    assert set(interrupt_on.keys()) == permitted_names
    assert all(isinstance(v, bool) for v in interrupt_on.values())


def test_chat_blocks_hardlinked_file_planted_in_workspace_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pre-flight workspace validation must block /chat if a hard-linked file is planted in /docs."""
    rt = tmp_path / "runtime_hl"
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    ) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
        assert c.post("/threads", json={"thread_id": "t-hl-1"}, headers=alice).status_code == 200
        assert (
            c.post(
                "/threads/t-hl-1/upload",
                files={"file": ("legit.txt", b"safe")},
                headers=alice,
            ).status_code
            == 200
        )

        docs_dir = _locate_uploaded_docs_dir(rt, "legit.txt")
        outside = tmp_path / "outside_secret.txt"
        outside.write_text("top-secret", encoding="utf-8")
        try:
            os.link(outside, docs_dir / "hardlink.txt")
        except (OSError, NotImplementedError):
            pytest.skip("Hard link creation not supported on this host")

        res = c.post("/threads/t-hl-1/chat", json={"message": "read hardlink"}, headers=alice)
        assert res.status_code == 500


def test_chat_blocks_nested_symlink_planted_in_workspace_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pre-flight workspace validation must block /chat if a nested symlink exists under /docs."""
    rt = tmp_path / "runtime_sym"
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    ) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
        assert c.post("/threads", json={"thread_id": "t-sym-1"}, headers=alice).status_code == 200
        assert (
            c.post(
                "/threads/t-sym-1/upload",
                files={"file": ("legit.txt", b"safe")},
                headers=alice,
            ).status_code
            == 200
        )

        docs_dir = _locate_uploaded_docs_dir(rt, "legit.txt")
        nested = docs_dir / "nested"
        nested.mkdir(exist_ok=True)
        outside = tmp_path / "outside_secret.txt"
        outside.write_text("top-secret", encoding="utf-8")
        try:
            os.symlink(outside, nested / "escape.txt")
        except (OSError, NotImplementedError):
            pytest.skip("Symlink creation requires elevated privileges on this Windows host")

        res = c.post("/threads/t-sym-1/chat", json={"message": "read nested"}, headers=alice)
        assert res.status_code == 500


def test_chat_fails_closed_when_workspace_work_dir_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Corrupted/uninitialized workspace missing /work must fail closed on /chat (never 200 or 409)."""
    rt = tmp_path / "runtime_missing_work"
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    ) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
        assert c.post("/threads", json={"thread_id": "t-nowork-1"}, headers=alice).status_code == 200
        assert (
            c.post(
                "/threads/t-nowork-1/upload",
                files={"file": ("legit.txt", b"safe")},
                headers=alice,
            ).status_code
            == 200
        )

        docs_dir = _locate_uploaded_docs_dir(rt, "legit.txt")
        work_dir = docs_dir.parent / "work"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        # Prevent _build_thread_agent() from re-seeding /work so engine._validate_workspace() is exercised
        monkeypatch.setattr(app_module, "seed_workspace", lambda *a, **kw: None)

        res = c.post("/threads/t-nowork-1/chat", json={"message": "draft report"}, headers=alice)
        assert res.status_code == 500


def test_chat_required_subagent_tool_permission_error_not_mislabeled_as_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """PermissionError from SubAgentSpec.required_tools must fail closed (not 200 or 409)."""
    rt = tmp_path / "runtime_req_tool"
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    def _deny_required_tools(*args: Any, **kwargs: Any):
        raise PermissionError(
            "Sub-agent 'reviewer' cannot run: required tools not permitted for caller: ('admin_tool',)"
        )

    monkeypatch.setattr(engine_module, "build_agent", _deny_required_tools)
    if hasattr(app_module, "build_agent"):
        monkeypatch.setattr(app_module, "build_agent", _deny_required_tools)

    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    ) as c:
        alice = _auth_header(c, "tenant-a", "alice", ["chat:run"])
        assert c.post("/threads", json={"thread_id": "t-req-1"}, headers=alice).status_code == 200
        res = c.post("/threads/t-req-1/chat", json={"message": "hi"}, headers=alice)
        assert res.status_code in (403, 500)
        assert res.status_code != 409


def test_startup_validate_engine_config_against_live_workspace_and_registry(
    client: TestClient, tmp_path: Path
):
    """Startup validation pass verifies workspace confinement, limits, blank tools, and protocol."""
    alice = _auth_header(client, "tenant-a", "alice", ["chat:run", "docs:read", "docs:write"])
    assert client.post("/threads", json={"thread_id": "t-val-1"}, headers=alice).status_code == 200
    assert (
        client.post(
            "/threads/t-val-1/upload",
            files={"file": ("seed.txt", b"ok")},
            headers=alice,
        ).status_code
        == 200
    )

    ws_root = _locate_uploaded_docs_dir(tmp_path / "runtime", "seed.txt").parent

    # Locate live registry if exposed on app.state; otherwise validate against a compliant registry
    live_registry = getattr(app_module.app.state, "tool_registry", None) or getattr(
        app_module.app.state, "registry", None
    )
    if live_registry is not None:
        assert isinstance(live_registry, ToolRegistryProtocol)
        probe_a = Principal(tenant_id="tenant-a", user_id="probe-a", scopes=frozenset({"chat:run"}))
        probe_b = Principal(tenant_id="tenant-b", user_id="probe-b", scopes=frozenset({"chat:run"}))
        cfg = EngineConfig(
            workspace_dir=ws_root,
            max_model_calls=8,
            max_tool_calls=12,
            max_thread_tool_calls=24,
            require_workspace_subdirs=True,
        )
        validate_engine_config(
            cfg,
            live_registry,
            startup_principals=[probe_a, probe_b],
            startup_workspace_dir=ws_root,
        )
        permitted = list(live_registry.tools_for(probe_a))
        imap = _build_interrupt_map(live_registry, probe_a, [t.name for t in permitted])
        assert set(imap.keys()) == {t.name for t in permitted}
        assert all(isinstance(v, bool) for v in imap.values())
    else:
        # Still validate workspace confinement & sub-agent limit bounds against EngineConfig
        ok_cfg = EngineConfig(
            workspace_dir=ws_root,
            max_model_calls=8,
            max_tool_calls=12,
            max_thread_tool_calls=24,
            require_workspace_subdirs=True,
            subagents=(
                SubAgentSpec(
                    name="reviewer",
                    description="Reviews docs",
                    system_prompt="Review /docs",
                    run_limit=4,
                    tool_call_limit=6,
                    thread_tool_call_limit=12,
                ),
            ),
        )
        validate_engine_config(ok_cfg, None, startup_workspace_dir=ws_root)

    # Sub-agent exceeding main-agent limits must fail fast
    bad_limits_cfg = EngineConfig(
        workspace_dir=ws_root,
        max_model_calls=4,
        max_tool_calls=6,
        require_workspace_subdirs=True,
        subagents=(
            SubAgentSpec(
                name="overflow",
                description="Too large",
                system_prompt="p",
                run_limit=5,
                tool_call_limit=6,
            ),
        ),
    )
    with pytest.raises(ValueError, match="exceeds main agent max_model_calls"):
        validate_engine_config(bad_limits_cfg, None, startup_workspace_dir=ws_root)

    # Blank tool names in allowed_tools must fail fast
    blank_tool_cfg = EngineConfig(
        workspace_dir=ws_root,
        require_workspace_subdirs=True,
        subagents=(
            SubAgentSpec(
                name="blanker",
                description="Bad tools",
                system_prompt="p",
                allowed_tools=("   ",),
            ),
        ),
    )
    with pytest.raises(ValueError, match="blank or invalid tool name"):
        validate_engine_config(blank_tool_cfg, None, startup_workspace_dir=ws_root)
# ===========================================================================
# v16.3 API Hardening Tests (6 Highest-Priority Fixes)
# ===========================================================================


def test_startup_fails_when_jwt_secret_missing_outside_dev_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_no_jwt"))
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.delenv("CORBEL_JWT_SECRET", raising=False)
    monkeypatch.setenv("CORBEL_JWT_ALGORITHM", "HS256")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with pytest.raises(RuntimeError, match="CORBEL_JWT_SECRET is required"):
        with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)):
            pass


def test_strict_audit_suspends_all_mutating_endpoints_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_strict_mut"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("CORBEL_AUDIT_STRICT", "true")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        admin = _auth_header(
            c, "tenant-a", "alice", ["chat:run", "docs:write", "mcp:admin", "hitl:approve"]
        )
        assert c.post("/threads", json={"thread_id": "t-mut-1"}, headers=admin).status_code == 200

        app_module.app.state.audit_healthy = False
        assert c.post("/threads", json={"thread_id": "t-mut-2"}, headers=admin).status_code == 503
        assert (
            c.post(
                "/threads/t-mut-1/upload",
                files={"file": ("a.txt", b"x")},
                headers=admin,
            ).status_code
            == 503
        )
        assert c.post("/mcp/connect", json={"server_id": "comms"}, headers=admin).status_code == 503
        assert c.post("/mcp/disconnect", json={"server_id": "comms"}, headers=admin).status_code == 503
        assert c.post("/threads/t-mut-1/chat", json={"message": "hi"}, headers=admin).status_code == 503
        assert (
            c.post(
                "/threads/t-mut-1/resume",
                json={"decisions": {"i:0": "approve"}},
                headers=admin,
            ).status_code
            == 503
        )
        assert c.post("/threads/t-mut-1/abort", json={"reason": "cancel"}, headers=admin).status_code == 503


def test_scope_revocations_enforced_consistently_across_chat_and_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rev_file = tmp_path / "revocations_global.json"
    rev_file.write_text(
        json.dumps({"tenant-a": {"bob": ["chat:run", "docs:write"]}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_rev_global"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "false")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    monkeypatch.setenv("CORBEL_SCOPE_REVOCATIONS_FILE", str(rev_file))
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(app_module.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) as c:
        # Bob's JWT still claims chat:run & docs:write, but both are revoked in the denylist
        bob = _auth_header(c, "tenant-a", "bob", ["chat:run", "docs:read", "docs:write"])
        assert c.post("/threads", json={"thread_id": "t-rev-bob"}, headers=bob).status_code == 200
        assert (
            c.post(
                "/threads/t-rev-bob/upload",
                files={"file": ("a.txt", b"data")},
                headers=bob,
            ).status_code
            == 403
        )
        assert c.post("/threads/t-rev-bob/chat", json={"message": "hi"}, headers=bob).status_code == 403


def test_mcp_connect_and_upload_write_failures_return_typed_http_and_audit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    admin = _auth_header(client, "tenant-a", "admin-1", ["mcp:admin", "docs:write", "audit:read"])

    async def _boom_connect(tenant_id: str, spec: Any):
        raise RuntimeError("subprocess exited unexpectedly")

    monkeypatch.setattr(app_module, "_connect_and_register_mcp_server", _boom_connect)
    res_mcp = client.post("/mcp/connect", json={"server_id": "comms"}, headers=admin)
    assert res_mcp.status_code == 502

    # Upload OSError returns typed 500 + FAILED_IO audit record
    client.post("/threads", json={"thread_id": "t-io-fail"}, headers=admin)
    real_open = open

    def _failing_open(file, mode="r", *args, **kwargs):
        if "xb" in str(mode) and "io_fail.txt" in str(file):
            raise OSError("disk full")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _failing_open)
    res_up = client.post(
        "/threads/t-io-fail/upload",
        files={"file": ("io_fail.txt", b"payload")},
        headers=admin,
    )
    assert res_up.status_code == 500

    events = client.get("/audit", headers=admin).json()["events"]
    assert any(ev["event_type"] == "mcp_connect" and ev["decision"] == "FAILED_CONNECT" for ev in events)
    assert any(ev["event_type"] == "doc_upload" and ev["decision"] == "FAILED_IO" for ev in events)
def test_dev_token_accepts_ipv6_mapped_loopback_and_version_is_coherent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("CORBEL_RUNTIME_DIR", str(tmp_path / "runtime_v164_dev"))
    monkeypatch.setenv("CORBEL_JWT_SECRET", "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    monkeypatch.setenv("CORBEL_DEV_MODE", "true")
    monkeypatch.setenv("CORBEL_BIND_HOST", "127.0.0.1")
    app_module.app.state.model = _DummyModel(messages=iter([AIMessage(content="ok")]))

    with TestClient(
        app_module.app,
        base_url="http://127.0.0.1:8000",
        client=("::ffff:127.0.0.1", 50000),
    ) as c:
        h = c.get("/health").json()
        assert h["version"] == app_module.API_VERSION
        assert app_module.app.version == app_module.API_VERSION

        res = c.post(
            "/auth/dev-token",
            json={"tenant_id": "acme", "user_id": "u1", "scopes": ["docs:read"]},
        )
        assert res.status_code == 200
        assert "access_token" in res.json()
def test_launcher_parses_port_and_trims_dev_mode(monkeypatch: pytest.MonkeyPatch):
    from api import __main__ as launcher_module

    assert launcher_module._parse_port(None) == 8000
    assert launcher_module._parse_port("  8080  ") == 8080

    for bad in ("abc", "0", "70000", "-1"):
        with pytest.raises(ValueError, match="Invalid CORBEL_PORT"):
            launcher_module._parse_port(bad)

    called: dict[str, Any] = {}

    def _fake_assert(*, dev_mode: bool, bind_host: str, argv: list[str]):
        called["dev_mode"] = dev_mode
        called["bind_host"] = bind_host

    monkeypatch.setattr(launcher_module, "assert_dev_mode_safe", _fake_assert)
    monkeypatch.setattr(launcher_module.uvicorn, "run", lambda *a, **kw: called.update({"ran": True}))
    monkeypatch.setenv("CORBEL_DEV_MODE", "  TRUE  ")
    monkeypatch.setenv("CORBEL_BIND_HOST", "  127.0.0.1  ")
    monkeypatch.setenv("CORBEL_PORT", " 9001 ")

    launcher_module.main()
    assert called["dev_mode"] is True
    assert called["bind_host"] == "127.0.0.1"
    assert called.get("ran") is True
