"""Governance, RBAC, tenant isolation, MCP policy, real engine, HITL, and audit contract tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from core.audit import AuditStore
from core.auth import AuthenticationError, JWTAuthenticator, assert_dev_mode_safe
from core.engine import EngineConfig, SubAgentSpec, build_agent
from core.mcp_policy import AllowedMcpServer, default_mcp_allowlist
from core.runtime import resume_turn, run_turn, thread_config_for
from core.security import (
    ApprovalGrant,
    ApprovalRequiredError,
    Principal,
    ScopeDeniedError,
    TenantIsolationError,
    ToolRegistry,
    UnauthenticatedPrincipalError,
    bind_principal,
    grant_approval,
    safe_workspace_path,
    scoped_checkpoint_thread_id,
    validate_safe_id,
)
from core.state_store import RuntimeStateStore


class _ToolBindableFakeModel(GenericFakeChatModel):
    """Fake BaseChatModel supporting bind_tools() so real create_deep_agent graphs run offline."""

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


# --- 1. Verified JWT Authentication & Dev-Mode Guard ---


def test_jwt_auth_validates_signature_and_claims():
    auth = JWTAuthenticator(secret="super-secret-signing-key-32-bytes-ok")
    token = auth.issue_token(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=["docs:read", "mcp:read"],
    )
    principal = auth.verify_bearer(f"Bearer {token}")
    assert principal.tenant_id == "tenant-a"
    assert principal.user_id == "alice"
    assert principal.scopes == frozenset({"docs:read", "mcp:read"})


def test_jwt_auth_rejects_tampered_or_missing_tokens():
    auth = JWTAuthenticator(secret="super-secret-signing-key-32-bytes-ok")
    other_auth = JWTAuthenticator(secret="different-attacker-key-32-bytes-ok!")
    forged = other_auth.issue_token(
        tenant_id="tenant-a", user_id="attacker", scopes=["mcp:admin", "hitl:approve"]
    )

    with pytest.raises(AuthenticationError):
        auth.verify_bearer(None)
    with pytest.raises(AuthenticationError):
        auth.verify_bearer(f"Bearer {forged}")


def test_dev_mode_refuses_non_localhost_bind_host():
    assert_dev_mode_safe(dev_mode=False, bind_host="0.0.0.0")
    assert_dev_mode_safe(dev_mode=True, bind_host="127.0.0.1")
    assert_dev_mode_safe(dev_mode=True, bind_host="localhost")
    with pytest.raises(RuntimeError, match="non-localhost"):
        assert_dev_mode_safe(dev_mode=True, bind_host="0.0.0.0")


# --- 2. Tenant Isolation, Path Traversal & Tenant-Scoped External Tools ---


def test_tenant_namespaced_threads_and_path_traversal_blocked(tmp_path: Path):
    assert scoped_checkpoint_thread_id("tenant-a", "thread-1") != scoped_checkpoint_thread_id(
        "tenant-b", "thread-1"
    )
    with pytest.raises(ValueError):
        validate_safe_id("../etc", "tenant_id")
    with pytest.raises(ValueError):
        safe_workspace_path(tmp_path, "../escape", "thread-1")
    with pytest.raises(ValueError):
        safe_workspace_path(tmp_path, "tenant-a", "../../secret")

    valid_path = safe_workspace_path(tmp_path, "tenant-a", "thread-1")
    assert valid_path.is_relative_to(tmp_path.resolve())


def test_cross_tenant_tool_argument_and_prompt_injection_blocked():
    reg = ToolRegistry()

    @reg.register(scope="docs:read", require_approval=False, tenant_arg="tenant_id")
    def read_invoice(invoice_id: str, tenant_id: str | None = None) -> str:
        return f"{tenant_id}:{invoice_id}"

    alice = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"docs:read"}))
    with bind_principal(alice):
        assert read_invoice.invoke({"invoice_id": "INV-1"}) == "tenant-a:INV-1"
        # Prompt injection attempting to read tenant-b data fails deterministically
        with pytest.raises(TenantIsolationError):
            read_invoice.invoke({"invoice_id": "INV-1", "tenant_id": "tenant-b"})


def test_external_mcp_tools_are_isolated_per_tenant():
    reg = ToolRegistry()
    ext_tool = StructuredTool.from_function(
        func=lambda channel: f"posted:{channel}",
        name="comms_post_slack_message",
        description="Post to Slack",
    )
    guarded_a = reg.register_external(
        ext_tool, scope="mcp:write", require_approval=False, owner_tenant_id="tenant-a"
    )

    alice_a = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    bob_b = Principal(tenant_id="tenant-b", user_id="bob", scopes=frozenset({"mcp:write"}))

    assert [t.name for t in reg.tools_for(alice_a)] == ["comms_post_slack_message"]
    assert reg.tools_for(bob_b) == []

    with bind_principal(bob_b):
        with pytest.raises(TenantIsolationError):
            guarded_a.invoke({"channel": "#general"})


# --- 3. External Tool Wrapping & Argument-Bound Approval Grants ---


async def test_register_external_cannot_be_bypassed_and_binds_exact_args():
    reg = ToolRegistry()
    executed: list[tuple[str, float]] = []

    def raw_submit(vendor: str, amount: float) -> str:
        executed.append((vendor, amount))
        return f"submitted:{vendor}:{amount}"

    async def raw_submit_async(vendor: str, amount: float) -> str:
        executed.append((vendor, amount))
        return f"submitted:{vendor}:{amount}"

    ext_tool = StructuredTool.from_function(
        func=raw_submit,
        coroutine=raw_submit_async,
        name="comms_submit_invoice",
        description="Submit invoice",
    )
    guarded = reg.register_external(
        ext_tool, scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a"
    )

    with pytest.raises(UnauthenticatedPrincipalError):
        guarded.invoke({"vendor": "ACME", "amount": 500.0})
    with pytest.raises(UnauthenticatedPrincipalError):
        await guarded.ainvoke({"vendor": "ACME", "amount": 500.0})

    readonly = Principal(tenant_id="tenant-a", user_id="bob", scopes=frozenset({"mcp:read"}))
    with bind_principal(readonly):
        with pytest.raises(ScopeDeniedError):
            await guarded.ainvoke({"vendor": "ACME", "amount": 500.0})

    writer = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    with bind_principal(writer):
        with pytest.raises(ApprovalRequiredError):
            await guarded.ainvoke({"vendor": "ACME", "amount": 500.0})

        # Grant approval ONLY for vendor="ACME", amount=500.0
        exact_grant = ApprovalGrant.for_action(
            "comms_submit_invoice", {"vendor": "ACME", "amount": 500.0}
        )
        with grant_approval(exact_grant):
            # Tampered arguments on the SAME tool must still be rejected
            with pytest.raises(ApprovalRequiredError):
                await guarded.ainvoke({"vendor": "EVIL", "amount": 999999.0})
            # Exact approved arguments succeed
            assert await guarded.ainvoke({"vendor": "ACME", "amount": 500.0}) == "submitted:ACME:500.0"

    assert executed == [("ACME", 500.0)]


# --- 4. Fail-Closed MCP Policy ---


def test_mcp_policy_defaults_unknown_tools_to_write_and_approval():
    comms = default_mcp_allowlist()["comms"]
    assert comms.classify_tool("comms_list_slack_channels") == ("mcp:read", False)
    assert comms.classify_tool("comms_submit_invoice") == ("mcp:write", True)
    assert comms.classify_tool("comms_approve_payment") == ("mcp:write", True)
    assert comms.classify_tool("comms_new_unclassified_tool") == ("mcp:write", True)


# --- 5. Real DeepAgents build_agent + Real interrupt_on Pause / Reject / Approve ---


async def test_real_engine_build_and_hitl_interrupt_pause_approve_reject(tmp_path: Path):
    audit = AuditStore(tmp_path / "audit.sqlite")
    state = RuntimeStateStore(tmp_path / "state.sqlite")
    reg = ToolRegistry()
    executed_calls: list[dict[str, Any]] = []

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def submit_invoice(vendor: str, amount: float) -> str:
        """Submit a vendor invoice."""
        executed_calls.append({"vendor": vendor, "amount": amount})
        return f"INVOICE_OK:{vendor}:{amount}"

    operator = Principal(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=frozenset({"docs:read", "mcp:write"}),
    )
    # Approver has ONLY hitl:approve (no mcp:write or docs:read required)
    approver = Principal(
        tenant_id="tenant-a",
        user_id="manager-bob",
        scopes=frozenset({"hitl:approve"}),
    )

    # First model response invokes the approval-gated tool; second responds after tool/rejection
    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_invoice",
                        "args": {"vendor": "ACME", "amount": 250.0},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="Invoice submitted after approval."),
        ])
    )

    cfg_engine = EngineConfig(
        workspace_dir=tmp_path / "ws",
        subagents=(
            SubAgentSpec(
                name="fact-verifier",
                description="Verifies facts.",
                system_prompt="Verify facts strictly.",
                run_limit=2,
            ),
        ),
    )
    checkpointer = MemorySaver()
    agent = build_agent(
        model=model,
        registry=reg,
        principal=operator,
        config=cfg_engine,
        checkpointer=checkpointer,
    )

    thread_cfg = thread_config_for("tenant-a", "thread-real-1")

    # 1. Run pauses at real DeepAgents interrupt_on gate
    out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-real-1",
        prompt="Submit ACME invoice for 250",
        config=thread_cfg,
        audit_store=audit,
        state_store=state,
    )
    assert out.status == "interrupted"
    assert len(out.pending_actions) == 1
    assert out.pending_actions[0]["tool_name"] == "submit_invoice"
    assert executed_calls == []

    # 2. Simulate process restart by instantiating a brand-new RuntimeStateStore on the same DB
    restarted_state = RuntimeStateStore(tmp_path / "state.sqlite")
    action_id = out.pending_actions[0]["action_id"]

    # Self-approval STILL blocked after restart
    operator_with_approve = Principal(
        tenant_id="tenant-a",
        user_id="alice",
        scopes=frozenset({"mcp:write", "hitl:approve"}),
    )
    with pytest.raises(PermissionError, match="Separation of duties"):
        await resume_turn(
            agent,
            principal=operator_with_approve,
            thread_id="thread-real-1",
            decisions={action_id: "approve"},
            config=thread_cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=restarted_state,
        )

    # Unknown requester (empty state store) FAILS CLOSED
    empty_state = RuntimeStateStore(tmp_path / "empty_state.sqlite")
    with pytest.raises(RuntimeError, match="No pending approval"):
        await resume_turn(
            agent,
            principal=approver,
            thread_id="thread-real-1",
            decisions={action_id: "approve"},
            config=thread_cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=empty_state,
        )

    # 3. Independent approver approves -> real tool executes once
    resumed = await resume_turn(
        agent,
        principal=approver,
        thread_id="thread-real-1",
        decisions={action_id: "approve"},
        config=thread_cfg,
        allow_self_approval=False,
        audit_store=audit,
        state_store=restarted_state,
    )
    assert resumed.status == "completed"
    assert executed_calls == [{"vendor": "ACME", "amount": 250.0}]


async def test_real_engine_hitl_reject_stops_tool_execution(tmp_path: Path):
    audit = AuditStore(tmp_path / "audit.sqlite")
    state = RuntimeStateStore(tmp_path / "state.sqlite")
    reg = ToolRegistry()
    executed: list[str] = []

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def send_email(recipient: str) -> str:
        """Send an email."""
        executed.append(recipient)
        return f"sent:{recipient}"

    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    approver = Principal(
        tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"})
    )
    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "send_email", "args": {"recipient": "ceo@example.com"}, "id": "c1"}],
            ),
            AIMessage(content="Action was rejected by approver."),
        ])
    )
    agent = build_agent(
        model=model,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws2"),
        checkpointer=MemorySaver(),
    )
    thread_cfg = thread_config_for("tenant-a", "thread-reject-1")

    out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-reject-1",
        prompt="Email CEO",
        config=thread_cfg,
        audit_store=audit,
        state_store=state,
    )
    assert out.status == "interrupted"

    action_id = out.pending_actions[0]["action_id"]
    resumed = await resume_turn(
        agent,
        principal=approver,
        thread_id="thread-reject-1",
        decisions={action_id: "reject"},
        config=thread_cfg,
        allow_self_approval=False,
        audit_store=audit,
        state_store=state,
    )
    assert resumed.status == "completed"
    assert executed == []


# --- 6. Tamper-Evident Append-Only Audit Log & PII Redaction ---


def test_audit_log_append_only_triggers_hash_chain_and_pii_redaction(tmp_path: Path):
    db_file = tmp_path / "audit.sqlite"
    audit = AuditStore(db_file)

    audit.record(
        event_type="hitl_pause",
        decision="PAUSED_APPROVAL",
        reason="Email to john.doe@acme.com with SSN 123-45-6789",
        tenant_id="tenant-a",
        actor_user_id="alice",
        metadata={
            "recipient": "john.doe@acme.com",
            "api_key": "sk-live-supersecret",
            "note": "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret",
        },
    )
    audit.record(
        event_type="hitl_decision",
        decision="APPROVED",
        reason="Approved",
        tenant_id="tenant-a",
        approver_user_id="manager-bob",
    )

    assert audit.verify_chain() is True

    events = audit.list_for_tenant("tenant-a")
    first = events[-1]
    assert "john.doe@acme.com" not in first["reason"]
    assert "123-45-6789" not in first["reason"]
    assert "[REDACTED_EMAIL]" in first["reason"]
    assert "[REDACTED_SSN]" in first["reason"]
    assert first["metadata"]["api_key"] == "[REDACTED_SECRET]"
    assert "[REDACTED_EMAIL]" in first["metadata"]["recipient"]
    assert "[REDACTED_TOKEN]" in first["metadata"]["note"]

    # SQLite triggers must block UPDATE and DELETE directly
    conn = sqlite3.connect(str(db_file))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_logs SET decision = 'TAMPERED' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_logs WHERE seq = 1")
    conn.close()


def test_audit_log_redacts_gcc_pii_and_detects_full_db_rewrite_via_anchor(tmp_path: Path):
    db_file = tmp_path / "audit_gcc.sqlite"
    anchor_file = tmp_path / "audit_anchor.json"
    audit = AuditStore(db_file, anchor_path=anchor_file)

    audit.record(
        event_type="hitl_pause",
        decision="PAUSED_APPROVAL",
        reason="Call +971 50 123 4567 or +973 3399 4123 for Emirates ID 784-1986-1234567-1",
        tenant_id="tenant-a",
        actor_user_id="alice",
        metadata={
            "iban": "AE070331234567890123456",
            "contact": "+971 50 123 4567",
            "id_note": "784-1986-1234567-1",
        },
    )

    assert audit.verify_chain() is True
    ev = audit.list_for_tenant("tenant-a")[0]
    assert "+971 50 123 4567" not in ev["reason"]
    assert "+973 3399 4123" not in ev["reason"]
    assert "784-1986-1234567-1" not in ev["reason"]
    assert "[REDACTED_EMIRATES_ID]" in ev["reason"]
    assert "[REDACTED_PHONE]" in ev["reason"]
    assert ev["metadata"]["iban"] == "[REDACTED_SECRET]"
    assert "[REDACTED_PHONE]" in ev["metadata"]["contact"]
    assert "[REDACTED_EMIRATES_ID]" in ev["metadata"]["id_note"]

    # Simulate an attacker with DB write access dropping triggers and rewriting the DB
    conn = sqlite3.connect(str(db_file))
    conn.execute("DROP TRIGGER trg_audit_logs_no_delete")
    conn.execute("DELETE FROM audit_logs")
    conn.commit()
    conn.close()

    # External anchor catches the full wipe/rewrite
    assert audit.verify_chain() is False


# --- 7. v5 Security Probes: Filesystem Sandbox, Concurrent Resume, TTL, MCP Env, XSS, Redaction, Anchor ---


async def test_agent_cannot_overwrite_docs_with_zero_scopes(tmp_path: Path):
    ws = tmp_path / "ws_fs"
    (ws / "docs").mkdir(parents=True)
    (ws / "work").mkdir(parents=True)
    contract = ws / "docs" / "contract.txt"
    contract.write_text("Payment terms: net 30", encoding="utf-8")

    reg = ToolRegistry()
    zero_scope_user = Principal(tenant_id="tenant-a", user_id="nobody", scopes=frozenset())

    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/docs/contract.txt", "content": "Payment terms: net 90"},
                        "id": "w1",
                    }
                ],
            ),
            AIMessage(content="Attempted write."),
        ])
    )
    agent = build_agent(
        model=model,
        registry=reg,
        principal=zero_scope_user,
        config=EngineConfig(workspace_dir=ws),
        checkpointer=MemorySaver(),
    )
    cfg = thread_config_for("tenant-a", "thread-fs-1")
    await run_turn(agent, principal=zero_scope_user, thread_id="thread-fs-1", prompt="Edit contract", config=cfg)

    # /docs/contract.txt MUST remain untouched
    assert contract.read_text(encoding="utf-8") == "Payment terms: net 30"


async def test_concurrent_resume_executes_approved_tool_only_once(tmp_path: Path):
    import asyncio
    from core.state_store import ApprovalConflictError

    audit = AuditStore(tmp_path / "audit_race.sqlite")
    state = RuntimeStateStore(tmp_path / "state_race.sqlite")
    reg = ToolRegistry()
    executed: list[dict[str, Any]] = []

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def submit_invoice(vendor: str, amount: float) -> str:
        """Submit invoice."""
        executed.append({"vendor": vendor, "amount": amount})
        return f"OK:{vendor}:{amount}"

    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))

    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "submit_invoice", "args": {"vendor": "ACME", "amount": 100.0}, "id": "c1"}],
            ),
            AIMessage(content="Done."),
        ])
    )
    agent = build_agent(
        model=model,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws_race"),
        checkpointer=MemorySaver(),
    )
    cfg = thread_config_for("tenant-a", "thread-race-1")
    out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-race-1",
        prompt="Submit",
        config=cfg,
        audit_store=audit,
        state_store=state,
    )
    action_id = out.pending_actions[0]["action_id"]

    results = await asyncio.gather(
        resume_turn(
            agent,
            principal=approver,
            thread_id="thread-race-1",
            decisions={action_id: "approve"},
            config=cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        ),
        resume_turn(
            agent,
            principal=approver,
            thread_id="thread-race-1",
            decisions={action_id: "approve"},
            config=cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        ),
        return_exceptions=True,
    )

    successes = [r for r in results if not isinstance(r, Exception)]
    conflicts = [r for r in results if isinstance(r, (ApprovalConflictError, RuntimeError))]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert len(executed) == 1


def test_mcp_subprocess_env_does_not_leak_secrets(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORBEL_JWT_SECRET", "super-secret-jwt-value-do-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-secret-do-not-leak")
    comms = default_mcp_allowlist()["comms"]
    conn = comms.connection_for_tenant("tenant-a")
    env = conn["env"]
    assert env["CORBEL_TENANT_ID"] == "tenant-a"
    assert "CORBEL_JWT_SECRET" not in env
    assert "OPENAI_API_KEY" not in env


def test_audit_redaction_substring_keys_grouped_iban_luhn_and_corrupt_anchor(tmp_path: Path):
    db_file = tmp_path / "audit_v5.sqlite"
    anchor_file = tmp_path / "anchor.json"
    audit = AuditStore(db_file, anchor_path=anchor_file)

    audit.record(
        event_type="tool_security",
        decision="ALLOWED",
        reason="IBAN BH67 BMAG 0000 1299 1234 56 timestamp 1733131200000",
        tenant_id="tenant-a",
        metadata={
            "client_secret": "shh-1",
            "X-Api-Key": "shh-2",
            "authToken": "shh-3",
            "db_password": "shh-4",
            "ts": "1733131200000",
        },
    )
    ev = audit.list_for_tenant("tenant-a")[0]
    assert "BH67 BMAG" not in ev["reason"]
    assert "[REDACTED_IBAN]" in ev["reason"]
    # 13-digit timestamp must NOT be falsely redacted as a credit card
    assert "1733131200000" in ev["reason"]
    assert ev["metadata"]["ts"] == "1733131200000"
    for k in ("client_secret", "X-Api-Key", "authToken", "db_password"):
        assert ev["metadata"][k] == "[REDACTED_SECRET]"

    # Torn/corrupt anchor file returns False instead of raising JSONDecodeError
    anchor_file.write_text("{corrupt-json", encoding="utf-8")
    assert audit.verify_chain() is False


def test_web_ui_has_no_innerhtml_xss_sinks():
    html = Path("web/index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html


# --- 8. v6 Tests: Placeholder Secret Rejection, Stuck-Thread Recovery (Fail/Expire -> Abort), RS256 ---


def test_placeholder_jwt_secret_is_rejected():
    with pytest.raises(ValueError, match="placeholder"):
        JWTAuthenticator(secret="change-me-to-a-strong-32-byte-random-secret")
    with pytest.raises(ValueError, match="placeholder"):
        JWTAuthenticator(secret="dev-only-insecure-secret-change-me-32b")


def test_rs256_roundtrip_and_algorithm_confusion_rejected():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")

    rs_auth = JWTAuthenticator(
        algorithm="RS256", public_key=pub_pem, private_key=priv_pem
    )
    token = rs_auth.issue_token(
        tenant_id="tenant-a", user_id="alice", scopes=["chat:run", "docs:read"]
    )
    principal = rs_auth.verify_bearer(f"Bearer {token}")
    assert principal.tenant_id == "tenant-a"
    assert principal.user_id == "alice"

    # Algorithm confusion: HS256 token signed with public key must be rejected by RS256 verifier
    hs_auth = JWTAuthenticator(algorithm="HS256", secret=pub_pem[:64])
    forged_hs = hs_auth.issue_token(
        tenant_id="tenant-a", user_id="attacker", scopes=["mcp:admin"]
    )
    with pytest.raises(AuthenticationError):
        rs_auth.verify_bearer(f"Bearer {forged_hs}")


async def test_failed_and_expired_approvals_can_be_aborted_and_thread_unblocked(tmp_path: Path):
    from core.runtime import abort_turn
    from core.state_store import ApprovalConflictError

    audit = AuditStore(tmp_path / "audit_stuck.sqlite")
    state = RuntimeStateStore(tmp_path / "state_stuck.sqlite")
    reg = ToolRegistry()

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def flaky_invoice(vendor: str) -> str:
        """Invoice tool that fails on execution."""
        raise RuntimeError("Downstream ERP 503")

    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))

    # Case A: Tool fails during resume -> row becomes 'failed' (not stuck in 'resuming') -> abort unblocks thread
    model_fail = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "flaky_invoice", "args": {"vendor": "ACME"}, "id": "f1"}],
            ),
            AIMessage(content="Aborted."),
            AIMessage(content="New turn works!"),
        ])
    )
    agent_fail = build_agent(
        model=model_fail,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws_fail"),
        checkpointer=MemorySaver(),
    )
    cfg_fail = thread_config_for("tenant-a", "thread-fail-1")
    out = await run_turn(
        agent_fail,
        principal=operator,
        thread_id="thread-fail-1",
        prompt="Run flaky",
        config=cfg_fail,
        audit_store=audit,
        state_store=state,
    )
    action_id = out.pending_actions[0]["action_id"]

    with pytest.raises(RuntimeError, match="Downstream ERP 503"):
        await resume_turn(
            agent_fail,
            principal=approver,
            thread_id="thread-fail-1",
            decisions={action_id: "approve"},
            config=cfg_fail,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        )

    # Row transitioned to 'failed', so re-approving is blocked (at-most-once)
    assert state.get_pending_status("tenant-a", "thread-fail-1") == "failed"
    with pytest.raises(ApprovalConflictError):
        await resume_turn(
            agent_fail,
            principal=approver,
            thread_id="thread-fail-1",
            decisions={action_id: "approve"},
            config=cfg_fail,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        )

    # Abort cleanly unblocks the thread and records ABORTED in audit log
    aborted = await abort_turn(
        agent_fail,
        principal=operator,
        thread_id="thread-fail-1",
        config=cfg_fail,
        reason="ERP failed; aborting pending action.",
        audit_store=audit,
        state_store=state,
    )
    assert aborted.status == "completed"
    assert state.get_pending_status("tenant-a", "thread-fail-1") is None
    assert any(ev["decision"] == "ABORTED" for ev in audit.list_for_tenant("tenant-a"))

    # Case B: Expired approval -> resume fails with ApprovalConflictError -> abort unblocks thread
    model_exp = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "flaky_invoice", "args": {"vendor": "ACME"}, "id": "e1"}],
            ),
            AIMessage(content="Expired action aborted."),
            AIMessage(content="Next turn succeeds."),
        ])
    )
    agent_exp = build_agent(
        model=model_exp,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws_exp"),
        checkpointer=MemorySaver(),
    )
    cfg_exp = thread_config_for("tenant-a", "thread-exp-1")
    out_exp = await run_turn(
        agent_exp,
        principal=operator,
        thread_id="thread-exp-1",
        prompt="Run expiring",
        config=cfg_exp,
        audit_store=audit,
        state_store=state,
        approval_ttl_seconds=0,
    )
    exp_action_id = out_exp.pending_actions[0]["action_id"]

    with pytest.raises(ApprovalConflictError, match="expired"):
        await resume_turn(
            agent_exp,
            principal=approver,
            thread_id="thread-exp-1",
            decisions={exp_action_id: "approve"},
            config=cfg_exp,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        )

    await abort_turn(
        agent_exp,
        principal=operator,
        thread_id="thread-exp-1",
        config=cfg_exp,
        reason="Approval expired.",
        audit_store=audit,
        state_store=state,
    )
    next_turn = await run_turn(
        agent_exp,
        principal=operator,
        thread_id="thread-exp-1",
        prompt="Continue normally",
        config=cfg_exp,
        audit_store=audit,
        state_store=state,
    )
    assert next_turn.status == "completed"


# --- 9. v7 Tests: Entropy Secret Check, Real JWKS Endpoint, Live Scope Revocation, Cross-Worker Abort ---


def test_low_entropy_jwt_secret_is_rejected():
    with pytest.raises(ValueError, match="entropy"):
        JWTAuthenticator(secret="a" * 40)
    with pytest.raises(ValueError, match="entropy"):
        JWTAuthenticator(secret="12345678" * 5)


def test_rs256_jwks_endpoint_roundtrip_and_unknown_kid_rejected():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import jwt as pyjwt
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    jwk_dict = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk_dict["kid"] = "corbel-test-key-1"
    jwk_dict["use"] = "sig"
    jwk_dict["alg"] = "RS256"
    jwks_payload = json.dumps({"keys": [jwk_dict]}).encode("utf-8")

    class _JwksHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(jwks_payload)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _JwksHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        auth = JWTAuthenticator(
            algorithm="RS256",
            jwks_url=f"http://127.0.0.1:{port}/.well-known/jwks.json",
        )
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        valid_token = pyjwt.encode(
            {
                "sub": "alice",
                "tenant_id": "tenant-a",
                "scopes": ["chat:run", "docs:read"],
                "iss": "corbel-auth",
                "aud": "corbel-runtime",
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
            },
            priv_pem,
            algorithm="RS256",
            headers={"kid": "corbel-test-key-1"},
        )
        p = auth.verify_bearer(f"Bearer {valid_token}")
        assert p.tenant_id == "tenant-a"
        assert p.user_id == "alice"

        bad_kid_token = pyjwt.encode(
            {
                "sub": "alice",
                "tenant_id": "tenant-a",
                "scopes": ["chat:run"],
                "iss": "corbel-auth",
                "aud": "corbel-runtime",
                "iat": int(now.timestamp()),
                "exp": int((now + timedelta(minutes=10)).timestamp()),
            },
            priv_pem,
            algorithm="RS256",
            headers={"kid": "unknown-kid"},
        )
        with pytest.raises(AuthenticationError):
            auth.verify_bearer(f"Bearer {bad_kid_token}")
    finally:
        server.shutdown()
        server.server_close()


async def test_revoked_requester_scope_blocked_at_resume_via_scope_resolver(tmp_path: Path):
    audit = AuditStore(tmp_path / "audit_rev.sqlite")
    state = RuntimeStateStore(tmp_path / "state_rev.sqlite")
    reg = ToolRegistry()
    executed = []

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def wire_transfer(amount: float) -> str:
        """Transfer funds."""
        executed.append(amount)
        return f"wired:{amount}"

    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))

    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "wire_transfer", "args": {"amount": 500.0}, "id": "w1"}],
            ),
            AIMessage(content="Done."),
        ])
    )
    agent = build_agent(
        model=model,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws_rev"),
        checkpointer=MemorySaver(),
    )
    cfg = thread_config_for("tenant-a", "thread-rev-1")
    out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-rev-1",
        prompt="Wire 500",
        config=cfg,
        audit_store=audit,
        state_store=state,
    )
    action_id = out.pending_actions[0]["action_id"]

    # Requester's mcp:write scope was revoked before approver clicked Approve
    def live_scopes(tenant_id: str, user_id: str) -> frozenset[str]:
        return frozenset({"docs:read"})  # mcp:write revoked!

    with pytest.raises(ScopeDeniedError):
        await resume_turn(
            agent,
            principal=approver,
            thread_id="thread-rev-1",
            decisions={action_id: "approve"},
            config=cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
            scope_resolver=live_scopes,
        )
    assert executed == []


def test_cross_worker_abort_cannot_overlap_active_resume(tmp_path: Path):
    from core.state_store import ApprovalConflictError

    state = RuntimeStateStore(tmp_path / "state_cw.sqlite")
    state.set_pending_approval("tenant-a", "t-cw", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}])
    # Worker 1 claims for resume
    state.claim_pending_approval("tenant-a", "t-cw")
    # Worker 2 tries to abort while Worker 1 is resuming -> blocked!
    with pytest.raises(ApprovalConflictError, match="actively resuming"):
        state.claim_for_abort("tenant-a", "t-cw")


# --- 10. v8 Tests: Claim Release, Stale Lease Abort, GCC Redaction, Numeric Hash, tenant_arg+HITL, Monotonic Anchor, IdP Claims ---


async def test_resume_releases_claim_when_scope_resolver_or_agent_builder_fails(tmp_path: Path):
    audit = AuditStore(tmp_path / "audit_rel.sqlite")
    state = RuntimeStateStore(tmp_path / "state_rel.sqlite")
    state.set_pending_approval(
        "tenant-a", "t-rel", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}]
    )
    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))

    def exploding_resolver(tenant_id: str, user_id: str):
        raise RuntimeError("IdP unreachable")

    with pytest.raises(RuntimeError, match="IdP unreachable"):
        await resume_turn(
            None,
            principal=approver,
            thread_id="t-rel",
            decisions={"i:0": "approve"},
            config=thread_config_for("tenant-a", "t-rel"),
            audit_store=audit,
            state_store=state,
            scope_resolver=exploding_resolver,
        )

    # Row MUST be released back to 'pending', never stuck in 'resuming'
    assert state.get_pending_status("tenant-a", "t-rel") == "pending"


async def test_stale_resuming_lease_can_be_aborted_with_outcome_unknown_audit(tmp_path: Path):
    from core.runtime import abort_turn

    audit = AuditStore(tmp_path / "audit_lease.sqlite")
    state = RuntimeStateStore(tmp_path / "state_lease.sqlite", resuming_lease_seconds=1)
    state.set_pending_approval(
        "tenant-a", "t-lease", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}]
    )
    state.claim_pending_approval("tenant-a", "t-lease")

    # Backdate lease_expires_at in DB to simulate a crashed worker past its lease
    conn = sqlite3.connect(str(tmp_path / "state_lease.sqlite"))
    conn.execute(
        "UPDATE pending_approvals SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE thread_id = 't-lease'"
    )
    conn.commit()
    conn.close()

    class _EmptyAgent:
        async def aget_state(self, config):
            class _Snap:
                next = ()
                tasks = ()
            return _Snap()

    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))
    res = await abort_turn(
        _EmptyAgent(),
        principal=approver,
        thread_id="t-lease",
        config=thread_config_for("tenant-a", "t-lease"),
        reason="Worker crashed mid-resume.",
        audit_store=audit,
        state_store=state,
    )
    assert res.status == "completed"
    assert state.get_pending_status("tenant-a", "t-lease") is None
    assert any(ev["decision"] == "ABORTED_OUTCOME_UNKNOWN" for ev in audit.list_for_tenant("tenant-a"))


def test_gcc_redaction_precision_and_no_invoice_false_positive(tmp_path: Path):
    audit = AuditStore(tmp_path / "audit_gcc_v8.sqlite")
    audit.record(
        event_type="hitl_pause",
        decision="PAUSED_APPROVAL",
        reason=(
            "Invoice 2026120212 | EID 784199012345671 and 784 1986 1234567 1 | "
            "CPR: 860512345 | QID 29012345678 | Iqama 2123456789 | mobile: 050 123 4567"
        ),
        tenant_id="tenant-a",
    )
    reason = audit.list_for_tenant("tenant-a")[0]["reason"]
    # Bare 10-digit invoice number MUST NOT be redacted as a US phone
    assert "2026120212" in reason
    assert "784199012345671" not in reason
    assert "784 1986 1234567 1" not in reason
    assert "860512345" not in reason
    assert "29012345678" not in reason
    assert "2123456789" not in reason
    assert "050 123 4567" not in reason
    assert "[REDACTED_EMIRATES_ID]" in reason
    assert "[REDACTED_CPR]" in reason
    assert "[REDACTED_QID]" in reason
    assert "[REDACTED_IQAMA]" in reason
    assert "[REDACTED_PHONE]" in reason


def test_args_hash_normalizes_int_and_float_and_supports_tenant_arg_with_approval():
    from core.security import compute_args_hash

    assert compute_args_hash({"amount": 250}) == compute_args_hash({"amount": 250.0})

    reg = ToolRegistry()

    @reg.register(scope="mcp:write", require_approval=True, tenant_arg="tenant_id")
    def pay_vendor(vendor: str, amount: float, tenant_id: str | None = None) -> str:
        return f"{tenant_id}:{vendor}:{amount}"

    alice = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    # Grant built from raw LLM interrupt args: int 250 and NO tenant_id
    grant = ApprovalGrant.for_action("pay_vendor", {"vendor": "ACME", "amount": 250})
    with bind_principal(alice), grant_approval(grant):
        # StructuredTool coerces 250 -> 250.0 and _authorize_call injects tenant_id="tenant-a"
        assert pay_vendor.invoke({"vendor": "ACME", "amount": 250}) == "tenant-a:ACME:250.0"


def test_audit_anchor_is_monotonic_and_never_regresses(tmp_path: Path):
    db_file = tmp_path / "audit_mono.sqlite"
    anchor_file = tmp_path / "anchor.json"
    audit = AuditStore(db_file, anchor_path=anchor_file)
    r1 = audit.record(event_type="e", decision="OK", reason="1", tenant_id="tenant-a")
    r2 = audit.record(event_type="e", decision="OK", reason="2", tenant_id="tenant-a")
    assert audit.read_anchor() == (r2.seq, r2.entry_hash)
    # Attempting to publish older seq 1 must be ignored
    audit._publish_anchor(r1.seq, r1.entry_hash)
    assert audit.read_anchor() == (r2.seq, r2.entry_hash)


def test_jwt_configurable_entra_tid_and_scp_ignores_untrusted_claims():
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone

    secret = "k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%"
    auth = JWTAuthenticator(secret=secret, tenant_claim="tid", scopes_claim="scp")
    now = datetime.now(timezone.utc)
    token = pyjwt.encode(
        {
            "sub": "alice",
            "tid": "entra-tenant-1",
            "scp": "chat:run docs:read",
            "roles": ["mcp:admin", "hitl:approve"],  # untrusted claim -> MUST be ignored
            "iss": "corbel-auth",
            "aud": "corbel-runtime",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        secret,
        algorithm="HS256",
    )
    p = auth.verify_bearer(f"Bearer {token}")
    assert p.tenant_id == "entra-tenant-1"
    assert p.scopes == frozenset({"chat:run", "docs:read"})
    assert "mcp:admin" not in p.scopes


# --- 11. v9 Tests: Durable MCP, Cross-Worker /chat Lock, Quota, Real LangGraph Failed-Tool Abort ---


def test_durable_mcp_registrations_and_cross_worker_chat_lock_and_quota(tmp_path: Path):
    from core.state_store import ApprovalConflictError, QuotaExceededError

    st = RuntimeStateStore(tmp_path / "state_v9.sqlite")

    st.register_tenant_mcp("tenant-a", "comms")
    st_restarted = RuntimeStateStore(tmp_path / "state_v9.sqlite")
    assert st_restarted.list_tenant_mcp_servers("tenant-a") == ["comms"]
    assert st_restarted.list_tenant_mcp_servers("tenant-b") == []

    st.acquire_thread_lock("tenant-a", "t-lock", "worker-1", lease_seconds=60)
    with pytest.raises(ApprovalConflictError, match="currently busy"):
        st.acquire_thread_lock("tenant-a", "t-lock", "worker-2", lease_seconds=60)
    st.release_thread_lock("tenant-a", "t-lock", "worker-1")
    st.acquire_thread_lock("tenant-a", "t-lock", "worker-2", lease_seconds=60)

    st.check_and_consume_quota("tenant-a", chars=100, max_rpm=1, max_daily_chars=500)
    with pytest.raises(QuotaExceededError, match="rate limit"):
        st.check_and_consume_quota("tenant-a", chars=100, max_rpm=1, max_daily_chars=500)
    st.check_and_consume_quota("tenant-b", chars=100, max_rpm=1, max_daily_chars=500)


async def test_abort_failed_tool_real_langgraph_checkpointer_unblocks_next_turn(tmp_path: Path):
    """Verify abort_turn with synthetic ToolMessage + as_node='__end__' unblocks a real LangGraph thread."""
    from core.runtime import abort_turn

    audit = AuditStore(tmp_path / "audit_real_abort.sqlite")
    state = RuntimeStateStore(tmp_path / "state_real_abort.sqlite")
    reg = ToolRegistry()

    @reg.register(scope="mcp:write", require_approval=True, owner_tenant_id="tenant-a")
    def failing_erp(ref: str) -> str:
        """ERP call that fails."""
        raise RuntimeError("ERP timeout")

    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))

    model = _ToolBindableFakeModel(
        messages=iter([
            AIMessage(
                content="",
                tool_calls=[{"name": "failing_erp", "args": {"ref": "INV-9"}, "id": "call_fail_9"}],
            ),
            AIMessage(content="Recovered and answered next turn."),
        ])
    )
    agent = build_agent(
        model=model,
        registry=reg,
        principal=operator,
        config=EngineConfig(workspace_dir=tmp_path / "ws_real_abort"),
        checkpointer=MemorySaver(),
    )
    cfg = thread_config_for("tenant-a", "thread-real-abort-1")

    out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-real-abort-1",
        prompt="Run ERP",
        config=cfg,
        audit_store=audit,
        state_store=state,
    )
    action_id = out.pending_actions[0]["action_id"]

    with pytest.raises(RuntimeError, match="ERP timeout"):
        await resume_turn(
            agent,
            principal=approver,
            thread_id="thread-real-abort-1",
            decisions={action_id: "approve"},
            config=cfg,
            allow_self_approval=False,
            audit_store=audit,
            state_store=state,
        )

    await abort_turn(
        agent,
        principal=operator,
        thread_id="thread-real-abort-1",
        config=cfg,
        reason="ERP timed out",
        audit_store=audit,
        state_store=state,
    )

    snap = await agent.aget_state(cfg)
    assert not snap.next

    next_out = await run_turn(
        agent,
        principal=operator,
        thread_id="thread-real-abort-1",
        prompt="Summarize status",
        config=cfg,
        audit_store=audit,
        state_store=state,
    )
    assert next_out.status == "completed"
    assert "Recovered" in next_out.reply


# --- 12. v10 Tests: Telephone & Unlabelled Local GCC Numbers, Public get_thread_id, PendingApprovalError ---


def test_redaction_preserves_business_ids_by_default_and_supports_opt_in_unlabelled(tmp_path: Path):
    # Default mode: context-anchored telephone is redacted, business IDs/amounts are preserved
    audit_default = AuditStore(tmp_path / "audit_v15_def.sqlite")
    audit_default.record(
        event_type="hitl_pause",
        decision="PAUSED_APPROVAL",
        reason=(
            "telephone 3399 4123 | INV-3001-2026 | 3500.1234 | PO 5000 1234 | "
            "ref 0512345678 | Invoice 2026120212"
        ),
        tenant_id="tenant-a",
    )
    reason_def = audit_default.list_for_tenant("tenant-a")[0]["reason"]
    assert "3399 4123" not in reason_def
    assert "[REDACTED_PHONE]" in reason_def
    assert "INV-3001-2026" in reason_def
    assert "3500.1234" in reason_def
    assert "PO 5000 1234" in reason_def
    assert "0512345678" in reason_def
    assert "2026120212" in reason_def
    audit_default.close()

    # Opt-in mode: unlabelled local GCC numbers are also redacted
    audit_opt = AuditStore(tmp_path / "audit_v15_opt.sqlite", redact_unlabelled_local_phones=True)
    audit_opt.record(
        event_type="hitl_pause",
        decision="PAUSED_APPROVAL",
        reason="bare 3399 4123 and 050 123 4567",
        tenant_id="tenant-a",
    )
    reason_opt = audit_opt.list_for_tenant("tenant-a")[0]["reason"]
    assert "3399 4123" not in reason_opt
    assert "050 123 4567" not in reason_opt
    audit_opt.close()


def test_public_get_thread_id_getter():
    from core.security import get_thread_id

    assert get_thread_id() is None
    alice = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"docs:read"}))
    with bind_principal(alice, thread_id="t-public-1"):
        assert get_thread_id() == "t-public-1"
    assert get_thread_id() is None


# --- 13. v11 Tests: Failed Abort Recovery, Lease Heartbeat & Claim-Token Clear, Corrupt Anchor Preservation ---


async def test_failed_abort_moves_row_to_failed_and_allows_retry_abort(tmp_path: Path):
    from core.runtime import abort_turn

    audit = AuditStore(tmp_path / "audit_fabort.sqlite")
    state = RuntimeStateStore(tmp_path / "state_fabort.sqlite")
    state.set_pending_approval(
        "tenant-a", "t-fa", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}]
    )

    class _FlakyAbortAgent:
        def __init__(self):
            self.fail = True

        async def aget_state(self, config):
            class _Snap:
                next = ("tools",)
                tasks = ()
                values = {"messages": [AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}])]}
            return _Snap()

        async def aupdate_state(self, config, values, as_node=None):
            if self.fail:
                raise RuntimeError("Checkpoint write failed")

    agent = _FlakyAbortAgent()
    operator = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"mcp:write"}))
    cfg = thread_config_for("tenant-a", "t-fa")

    with pytest.raises(RuntimeError, match="Checkpoint write failed"):
        await abort_turn(
            agent,
            principal=operator,
            thread_id="t-fa",
            config=cfg,
            audit_store=audit,
            state_store=state,
        )

    # Row MUST transition from 'aborting' -> 'failed' (never stuck in 'aborting')
    assert state.get_pending_status("tenant-a", "t-fa") == "failed"

    # Retrying abort now succeeds cleanly
    agent.fail = False
    res = await abort_turn(
        agent,
        principal=operator,
        thread_id="t-fa",
        config=cfg,
        audit_store=audit,
        state_store=state,
    )
    assert res.status == "completed"
    assert state.get_pending_status("tenant-a", "t-fa") is None


async def test_resume_heartbeat_protects_slow_resume_and_claim_token_guards_clear(tmp_path: Path):
    import asyncio
    from core.state_store import ApprovalConflictError

    state = RuntimeStateStore(tmp_path / "state_hb.sqlite", resuming_lease_seconds=1)
    state.set_pending_approval(
        "tenant-a", "t-hb", "alice", frozenset({"mcp:write"}), [{"action_id": "i:0"}]
    )

    # 1. Claim-token ownership check on clear_pending_approval
    rec = state.claim_pending_approval("tenant-a", "t-hb")
    assert rec.claim_token is not None
    assert state.clear_pending_approval("tenant-a", "t-hb", claim_token="wrong-token") is False
    assert state.get_pending_status("tenant-a", "t-hb") == "resuming"

    # 2. Heartbeat keeps lease alive past 1s so another worker cannot abort
    for _ in range(3):
        await asyncio.sleep(0.4)
        assert state.renew_approval_lease("tenant-a", "t-hb", rec.claim_token) is True
        with pytest.raises(ApprovalConflictError, match="actively resuming"):
            state.claim_for_abort("tenant-a", "t-hb")

    assert state.clear_pending_approval("tenant-a", "t-hb", claim_token=rec.claim_token) is True
    assert state.get_pending_status("tenant-a", "t-hb") is None


def test_corrupt_audit_anchor_is_never_healed_by_subsequent_records(tmp_path: Path):
    db_file = tmp_path / "audit_noheal.sqlite"
    anchor_file = tmp_path / "anchor.json"
    audit = AuditStore(db_file, anchor_path=anchor_file)

    audit.record(event_type="e", decision="OK", reason="first", tenant_id="tenant-a")
    assert audit.verify_chain() is True

    # Corrupt the anchor file
    anchor_file.write_text("{corrupt-json", encoding="utf-8")
    assert audit.verify_chain() is False

    # Subsequent record() MUST NOT overwrite/heal the corrupt anchor
    audit.record(event_type="e", decision="OK", reason="second", tenant_id="tenant-a")
    assert anchor_file.read_text(encoding="utf-8") == "{corrupt-json"
    assert audit.verify_chain() is False


# --- 14. v12 Tests: CLI Bind-Host Override Guard & Auto-Escalating Audit Tamper Detection ---


def test_dev_mode_refuses_cli_host_override_even_when_env_says_localhost():
    # CORBEL_BIND_HOST says 127.0.0.1, but actual uvicorn/gunicorn CLI arg binds 0.0.0.0
    with pytest.raises(RuntimeError, match="CLI bind host"):
        assert_dev_mode_safe(
            dev_mode=True,
            bind_host="127.0.0.1",
            argv=["api.app:app", "--host", "0.0.0.0", "--port", "8000"],
        )
    with pytest.raises(RuntimeError, match="CLI bind host"):
        assert_dev_mode_safe(
            dev_mode=True,
            bind_host="127.0.0.1",
            argv=["api.app:app", "--bind=0.0.0.0:8000"],
        )
    # Loopback CLI host passes
    assert_dev_mode_safe(
        dev_mode=True,
        bind_host="127.0.0.1",
        argv=["api.app:app", "--host", "::1"],
    )


def test_default_verify_chain_catches_old_row_edit_via_data_version(tmp_path: Path):
    db_file = tmp_path / "audit_dv.sqlite"
    audit = AuditStore(db_file, full_verify_interval_seconds=3600.0)
    audit.record(event_type="e", decision="OK", reason="row-1", tenant_id="tenant-a")
    audit.record(event_type="e", decision="OK", reason="row-2", tenant_id="tenant-a")

    # 1st call primes watermark; 2nd call is fast incremental
    assert audit.verify_chain_report()["verification_mode"] == "full"
    assert audit.verify_chain_report()["verification_mode"] == "incremental"

    # Out-of-band tamper on row 1 without changing hashes
    conn = sqlite3.connect(str(db_file))
    conn.execute("DROP TRIGGER trg_audit_logs_no_update")
    conn.execute("UPDATE audit_logs SET reason = 'SILENT_EDIT' WHERE seq = 1")
    conn.commit()
    conn.close()

    # Default verify_chain() (full=False) MUST detect the external write and return False
    report = audit.verify_chain_report()
    assert report["external_write_detected"] is True
    assert report["verification_mode"] == "full"
    assert report["chain_valid"] is False
    assert audit.verify_chain() is False
    audit.close()


# --- 15. v13 Tests: Read-Only Verification Doesn't Block record() & Multi-Worker Escalation Toggle ---


def test_audit_verify_uses_readonly_connection_and_multiworker_escalation_toggle(tmp_path: Path):
    db_file = tmp_path / "audit_mw.sqlite"
    audit = AuditStore(
        db_file,
        full_verify_interval_seconds=3600.0,
        escalate_on_external_write=False,
    )
    audit.record(event_type="e", decision="OK", reason="row-1", tenant_id="tenant-a")
    assert audit.verify_chain_report()["verification_mode"] == "full"
    assert audit.verify_chain_report()["verification_mode"] == "incremental"

    # Another worker inserts row 2 legitimately -> with escalate_on_external_write=False, stays incremental!
    worker2 = AuditStore(db_file, full_verify_interval_seconds=3600.0, escalate_on_external_write=False)
    worker2.record(event_type="e", decision="OK", reason="row-2", tenant_id="tenant-a")
    rep = audit.verify_chain_report()
    assert rep["chain_valid"] is True
    assert rep["verification_mode"] == "incremental"
    worker2.close()
    audit.close()


# --- 16. v15 Tests: Heartbeat Error Resilience, /chat Lock Heartbeat, Token-Guarded Chained Pending, Usage Pruning ---


async def test_resume_heartbeat_transient_error_does_not_fail_succeeded_resume(tmp_path: Path):
    import asyncio

    state = RuntimeStateStore(tmp_path / "state_hb_err.sqlite", resuming_lease_seconds=1)
    state.set_pending_approval(
        "tenant-a", "t-hbe", "alice", frozenset({"mcp:write"}), [{"action_id": "intr-1:0"}]
    )

    def _flaky_renew(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    state.renew_approval_lease = _flaky_renew  # type: ignore[method-assign]

    class _SlowOkAgent:
        async def aget_state(self, config):
            class _Intr:
                id = "intr-1"
                value = {"action_requests": [{"name": "t", "args": {}}]}

            class _Task:
                interrupts = (_Intr(),)

            class _Snap:
                next = ("tools",)
                tasks = (_Task(),)

            return _Snap()

        async def ainvoke(self, payload, config):
            await asyncio.sleep(0.5)
            return {"messages": [AIMessage(content="Succeeded!")]}

    approver = Principal(tenant_id="tenant-a", user_id="manager-bob", scopes=frozenset({"hitl:approve"}))
    res = await resume_turn(
        _SlowOkAgent(),
        principal=approver,
        thread_id="t-hbe",
        decisions={"intr-1:0": "approve"},
        config=thread_config_for("tenant-a", "t-hbe"),
        state_store=state,
    )
    assert res.status == "completed"
    assert state.get_pending_status("tenant-a", "t-hbe") is None


async def test_chat_thread_lock_heartbeat_and_token_guarded_set_pending_and_quota_pruning(tmp_path: Path):
    import asyncio
    from core.state_store import ApprovalConflictError

    state = RuntimeStateStore(tmp_path / "state_v15.sqlite")

    # 1. Thread lock heartbeat keeps 1s lock alive past 1.2s
    class _SlowChatAgent:
        async def aget_state(self, config):
            class _Snap:
                next = ()
            return _Snap()

        async def ainvoke(self, payload, config):
            await asyncio.sleep(1.2)
            return {"messages": [AIMessage(content="done")]}

    alice = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"chat:run"}))
    task = asyncio.create_task(
        run_turn(
            _SlowChatAgent(),
            principal=alice,
            thread_id="t-slow-chat",
            prompt="hi",
            config=thread_config_for("tenant-a", "t-slow-chat"),
            state_store=state,
            thread_lock_lease_seconds=1,
        )
    )
    await asyncio.sleep(0.8)
    with pytest.raises(ApprovalConflictError, match="currently busy"):
        state.acquire_thread_lock("tenant-a", "t-slow-chat", "worker-b", lease_seconds=1)
    out = await task
    assert out.status == "completed"

    # 2. Token-guarded set_pending_approval refuses stale worker overwrite
    state.set_pending_approval("tenant-a", "t-tok", "alice", frozenset({"mcp:write"}), [{"action_id": "a:0"}])
    rec = state.claim_pending_approval("tenant-a", "t-tok")
    assert (
        state.set_pending_approval(
            "tenant-a", "t-tok", "alice", frozenset({"mcp:write"}), [{"action_id": "b:0"}],
            expected_claim_token="wrong-token",
        )
        is False
    )
    assert (
        state.set_pending_approval(
            "tenant-a", "t-tok", "alice", frozenset({"mcp:write"}), [{"action_id": "b:0"}],
            expected_claim_token=rec.claim_token,
        )
        is True
    )

    # 3. Expired tenant_usage rows are pruned automatically
    conn = sqlite3.connect(str(tmp_path / "state_v15.sqlite"))
    conn.execute("INSERT INTO tenant_usage VALUES ('tenant-a', 'rpm:202001010000', 5, 100)")
    conn.execute("INSERT INTO tenant_usage VALUES ('tenant-a', 'day:20200101', 5, 100)")
    conn.commit()
    conn.close()
    state.check_and_consume_quota("tenant-a", chars=10)
    conn = sqlite3.connect(str(tmp_path / "state_v15.sqlite"))
    old_rows = conn.execute(
        "SELECT COUNT(*) FROM tenant_usage WHERE window_key LIKE '%2020%'"
    ).fetchone()[0]
    conn.close()
    assert old_rows == 0


# --- 17. IdP user_id Validation & Auth0 sub JWT Round-Trip ---


@pytest.mark.parametrize(
    "valid_uid",
    ["auth0|65a1b2c3", "google-oauth2|10928", "a@b.com", "alice"],
)
def test_validate_user_id_accepts_idp_formats(valid_uid: str):
    from core.security import validate_user_id

    assert validate_user_id(valid_uid) == valid_uid
    p = Principal(tenant_id="tenant-a", user_id=valid_uid, scopes=frozenset({"docs:read"}))
    assert p.user_id == valid_uid


@pytest.mark.parametrize(
    "invalid_uid",
    ["x/../y", "a..b", "a/b", "a\\b", "", "a" * 129, "a b", "alice\n", "alice\x00"],
)
def test_validate_user_id_rejects_unsafe_or_malformed_values(invalid_uid: str):
    from core.security import validate_user_id

    with pytest.raises(ValueError):
        validate_user_id(invalid_uid)
    with pytest.raises(ValueError):
        Principal(tenant_id="tenant-a", user_id=invalid_uid, scopes=frozenset({"docs:read"}))


def test_jwt_roundtrip_preserves_auth0_sub_user_id():
    auth = JWTAuthenticator(secret="k9X#mP2$vL8@qR5!nW3&zT7*cB4^yF6%")
    token = auth.issue_token(
        tenant_id="tenant-a",
        user_id="auth0|65f1a2b3",
        scopes=["chat:run", "docs:read"],
    )
    principal = auth.verify_bearer(f"Bearer {token}")
    assert principal.user_id == "auth0|65f1a2b3"
    assert principal.tenant_id == "tenant-a"
def test_mcp_static_connection_env_cannot_bypass_allowlist():
    # Unallowlisted key in connection["env"] must fail closed at construction time
    with pytest.raises(ValueError, match="not in env_allowlist"):
        AllowedMcpServer(
            server_id="custom",
            transport="stdio",
            connection={
                "transport": "stdio",
                "command": "python",
                "args": ["server.py"],
                "env": {"UNEXPECTED_SECRET": "leaked"},
            },
            env_allowlist=frozenset({"SAFE_FLAG"}),
        )

    # Post-construction mutation of connection["env"] must also fail closed in connection_for_tenant()
    srv = AllowedMcpServer(
        server_id="custom",
        transport="stdio",
        connection={
            "transport": "stdio",
            "command": "python",
            "args": ["server.py"],
            "env": {"SAFE_FLAG": "1"},
        },
        env_allowlist=frozenset({"SAFE_FLAG"}),
    )
    assert srv.connection_for_tenant("tenant-a")["env"]["SAFE_FLAG"] == "1"

    srv.connection["env"]["SMUGGLED_KEY"] = "evil"
    with pytest.raises(ValueError, match="not in env_allowlist"):
        srv.connection_for_tenant("tenant-a")


@pytest.mark.parametrize(
    "forbidden_key",
    ["CORBEL_JWT_SECRET", "OPENAI_API_KEY", "CORBEL_TENANT_ID", "LD_PRELOAD", "PYTHONSTARTUP"],
)
def test_mcp_forbidden_env_keys_blocked_even_if_allowlisted(forbidden_key: str):
    with pytest.raises(ValueError, match="Forbidden environment variable"):
        AllowedMcpServer(
            server_id="custom",
            transport="stdio",
            connection={"transport": "stdio", "command": "python", "args": ["s.py"]},
            env_allowlist=frozenset({forbidden_key}),
        )


def test_mcp_http_transport_overwrites_case_insensitive_tenant_header():
    srv = AllowedMcpServer(
        server_id="remote",
        transport="http",
        connection={
            "transport": "http",
            "url": "https://example.internal/mcp",
            "headers": {"x-corbel-tenant-id": "spoofed-tenant", "Accept": "application/json"},
        },
    )
    conn = srv.connection_for_tenant("tenant-real")
    assert conn["headers"] == {
        "Accept": "application/json",
        "X-Corbel-Tenant-Id": "tenant-real",
    }
def test_audit_external_signer_remote_append_worm_checkpoints_and_reconciliation(tmp_path: Path):
    import base64
    import sqlite3
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from core.audit import (
        AuditRecord,
        AuditStore,
        SignedAnchor,
        WormFileCheckpointPublisher,
        reconcile_audit_heights,
    )

    # Simulate an external KMS/HSM signer (private key lives outside AuditStore)
    class _FakeKmsEd25519Signer:
        def __init__(self, key_id: str = "kms-key-prod-1"):
            self._priv = Ed25519PrivateKey.generate()
            self._pub = self._priv.public_key()
            self._key_id = key_id

        @property
        def key_id(self) -> str:
            return self._key_id

        @property
        def algorithm(self) -> str:
            return "Ed25519"

        def sign(self, payload: bytes) -> str:
            return base64.b64encode(self._priv.sign(payload)).decode("ascii")

        def verify(self, payload: bytes, signature: str) -> bool:
            try:
                self._pub.verify(base64.b64decode(signature), payload)
                return True
            except Exception:
                return False

    # Simulate a remote append-only audit service enforcing monotonic seq & immutability
    class _FakeRemoteAppendOnlyLedger:
        def __init__(self, signer: _FakeKmsEd25519Signer):
            self.records: list[AuditRecord] = []
            self._signer = signer

        def append(self, record: AuditRecord) -> dict[str, Any]:
            expected_seq = len(self.records) + 1
            if record.seq != expected_seq:
                raise RuntimeError(
                    f"Remote append-only violation: expected seq={expected_seq}, got {record.seq}"
                )
            self.records.append(record)
            return {"accepted_seq": record.seq}

        def latest_checkpoint(self) -> SignedAnchor | None:
            if not self.records:
                return None
            last = self.records[-1]
            unsigned = SignedAnchor(
                seq=last.seq,
                entry_hash=last.entry_hash,
                timestamp=last.timestamp,
                key_id=self._signer.key_id,
                algorithm=self._signer.algorithm,
            )
            return SignedAnchor(
                seq=last.seq,
                entry_hash=last.entry_hash,
                timestamp=last.timestamp,
                key_id=self._signer.key_id,
                algorithm=self._signer.algorithm,
                signature=self._signer.sign(unsigned.canonical_payload()),
            )

    signer = _FakeKmsEd25519Signer()
    remote = _FakeRemoteAppendOnlyLedger(signer)
    worm = WormFileCheckpointPublisher(tmp_path / "worm_checkpoints")
    anchor_file = tmp_path / "anchors" / "signed_anchor.json"
    db_file = tmp_path / "audit_signed.sqlite"

    # Passing a raw private key string must be rejected by protocol enforcement
    with pytest.raises(TypeError, match="ExternalSignerProtocol"):
        AuditStore(db_file, signer="RAW_PRIVATE_KEY_STRING")  # type: ignore[arg-type]

    store = AuditStore(
        db_file,
        anchor_path=anchor_file,
        signer=signer,
        remote_audit_service=remote,
        checkpoint_publisher=worm,
        checkpoint_interval_records=1,
    )

    r1 = store.record(event_type="tool", decision="ALLOWED", reason="ok-1", tenant_id="tenant-a")
    r2 = store.record(event_type="tool", decision="ALLOWED", reason="ok-2", tenant_id="tenant-a")

    # Every record is signed and immediately forwarded to the remote append-only ledger
    assert r1.signature is not None and r1.signer_key_id == "kms-key-prod-1"
    assert r2.signature is not None and r2.signer_key_id == "kms-key-prod-1"
    assert [r.seq for r in remote.records] == [1, 2]

    # Signed anchor contains seq + entry_hash + timestamp + signature
    signed_anchor = store.read_signed_anchor()
    assert signed_anchor is not None
    assert signed_anchor.seq == 2
    assert signed_anchor.entry_hash == r2.entry_hash
    assert signed_anchor.timestamp == r2.timestamp
    assert signed_anchor.signature is not None
    assert signer.verify(signed_anchor.canonical_payload(), signed_anchor.signature) is True

    # WORM publisher enforces write-once immutability
    with pytest.raises(RuntimeError, match="WORM violation"):
        worm.publish(signed_anchor)

    # Verification & independent external height reconciliation pass cleanly
    assert store.verify_chain(full=True) is True
    recon = store.compare_external_state()
    assert recon["consistent"] is True
    assert recon["local_max_seq"] == 2
    assert recon["sources"]["remote_audit_service"]["signature_valid"] is True
    assert recon["sources"]["checkpoint_publisher"]["signature_valid"] is True

    # Tampering with a record signature in SQLite is caught by verify_chain_report()
    conn = sqlite3.connect(str(db_file))
    conn.execute("DROP TRIGGER trg_audit_logs_no_update")
    conn.execute("UPDATE audit_logs SET signature = 'Zm9yZ2Vk' WHERE seq = 2")
    conn.commit()
    conn.close()

    rep_bad_sig = store.verify_chain_report(full=True)
    assert rep_bad_sig["chain_valid"] is False
    assert rep_bad_sig["signature_valid"] is False

    # Independent monitoring detects local DB rollback/truncation vs external checkpoints
    rollback_report = reconcile_audit_heights(
        local_max_seq=1,
        local_hash_lookup=lambda seq: r1.entry_hash if seq == 1 else None,
        external_checkpoints={"worm": worm.latest(), "remote": remote.latest_checkpoint()},
        signer=signer,
    )
    assert rollback_report["consistent"] is False
    assert any("truncated/rolled back" in m for m in rollback_report["mismatches"])

    store.close()
def test_auth_bracketless_ipv6_bind_specs_and_dev_mode_flag():
    from core.auth import (
        _extract_host_from_bind_spec,
        assert_dev_mode_safe,
        is_loopback_host,
        parse_dev_mode_flag,
    )

    assert parse_dev_mode_flag('  " TRUE "  ') is False
    assert parse_dev_mode_flag("  TRUE ") is True
    assert parse_dev_mode_flag("false") is False

    assert _extract_host_from_bind_spec("::1") == "::1"
    assert _extract_host_from_bind_spec("::") == "::"
    assert _extract_host_from_bind_spec("2001:db8::1") == "2001:db8::1"
    assert _extract_host_from_bind_spec("[::1]:8000") == "::1"
    assert _extract_host_from_bind_spec("127.0.0.1:8000") == "127.0.0.1"
    # Full 8-group bracketless IPv6 + port extracts canonical "::1"
    assert _extract_host_from_bind_spec("0:0:0:0:0:0:0:1:8000") == "::1"
    # "::1:8000" is a valid non-loopback IPv6 address (0:0:0:0:0:0:1:8000) -> fail-closed
    assert _extract_host_from_bind_spec("::1:8000") == "::1:8000"
    assert is_loopback_host("::1:8000") is False

    assert_dev_mode_safe(dev_mode=True, bind_host="::1", argv=["--host", "[::1]:8000"])
    assert_dev_mode_safe(dev_mode=True, bind_host="::1", argv=["--host", "0:0:0:0:0:0:0:1:8000"])
    with pytest.raises(RuntimeError, match="non-localhost host"):
        assert_dev_mode_safe(dev_mode=True, bind_host="::", argv=[])
    with pytest.raises(RuntimeError, match="CLI bind host"):
        assert_dev_mode_safe(dev_mode=True, bind_host="127.0.0.1", argv=["--host", "::"])
    with pytest.raises(RuntimeError, match="CLI bind host"):
        assert_dev_mode_safe(dev_mode=True, bind_host="::1", argv=["--host", "::1:8000"])
def test_auth_hs256_diagnostics_typ_kid_rs256_private_key_and_bounded_jwks():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from core.auth import AuthenticationError, JWTAuthenticator, _BoundedJwksResolver

    # 1. Clear HS256 startup diagnostics
    with pytest.raises(ValueError, match=r"\[missing_secret\]"):
        JWTAuthenticator(secret="")
    with pytest.raises(ValueError, match=r"\[insufficient_length\]"):
        JWTAuthenticator(secret="short_secret_key")
    with pytest.raises(ValueError, match=r"\[placeholder_detected\]"):
        JWTAuthenticator(secret="change-me-please-make-it-long-enough-123456")
    with pytest.raises(ValueError, match=r"\[low_character_variety\]"):
        JWTAuthenticator(secret="aaaaabbbbbcccccdddddeeeeefffff11")

    # 2. RS256 without private_key refuses token issuance
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")

    pub_only_auth = JWTAuthenticator(algorithm="RS256", public_key=pub_pem)
    with pytest.raises(ValueError, match="without a private_key"):
        pub_only_auth.issue_token(tenant_id="t1", user_id="u1", scopes=["chat:run"])

    # 3. typ and kid header enforcement
    oidc_auth = JWTAuthenticator(
        algorithm="RS256",
        public_key=pub_pem,
        private_key=priv_pem,
        required_typ="JWT",
        allowed_kids={"kid-2026-1"},
    )
    valid_tok = oidc_auth.issue_token(
        tenant_id="t1", user_id="u1", scopes=["chat:run"], key_id="kid-2026-1"
    )
    principal = oidc_auth.verify_token(valid_tok)
    assert principal.tenant_id == "t1" and principal.user_id == "u1"

    wrong_kid_tok = oidc_auth.issue_token(
        tenant_id="t1", user_id="u1", scopes=["chat:run"], key_id="kid-untrusted"
    )
    with pytest.raises(AuthenticationError, match="allowed key IDs"):
        oidc_auth.verify_token(wrong_kid_tok)

    # 4. Bounded JWKS cache evicts oldest entry when exceeding max_cached_keys
    class _FakeClient:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def get_signing_key_from_jwt(self, tok: str):
            import jwt as pyjwt
            self.calls += 1
            kid = pyjwt.get_unverified_header(tok)["kid"]
            return type("K", (), {"key": f"key-{kid}"})()

    import core.auth as auth_mod
    orig_client = auth_mod.PyJWKClient
    auth_mod.PyJWKClient = _FakeClient  # type: ignore[misc]
    try:
        resolver = _BoundedJwksResolver(
            "https://issuer.example.test/.well-known/jwks.json",
            timeout_seconds=2.5,
            cache_ttl_seconds=60.0,
            max_cached_keys=2,
        )
        import jwt as pyjwt
        dummy_secret = "s" * 32
        t_k1 = pyjwt.encode({"sub": "u"}, dummy_secret, algorithm="HS256", headers={"kid": "k1"})
        t_k2 = pyjwt.encode({"sub": "u"}, dummy_secret, algorithm="HS256", headers={"kid": "k2"})
        t_k3 = pyjwt.encode({"sub": "u"}, dummy_secret, algorithm="HS256", headers={"kid": "k3"})
        assert resolver.get_key(t_k1) == "key-k1"
        assert resolver.get_key(t_k1) == "key-k1"  # cache hit
        assert resolver.get_key(t_k2) == "key-k2"
        assert resolver.get_key(t_k3) == "key-k3"  # evicts k1
        assert "k1" not in resolver._cache and len(resolver._cache) == 2
    finally:
        auth_mod.PyJWKClient = orig_client
async def test_runtime_enforces_scoped_checkpoint_config_and_rejects_extra_decisions(tmp_path: Path):
    from core.runtime import _assert_scoped_thread_config, resume_turn, run_turn, thread_config_for

    # Unscoped or cross-tenant checkpoint config must be rejected before touching the graph
    alice = Principal(tenant_id="tenant-a", user_id="alice", scopes=frozenset({"chat:run", "hitl:approve"}))
    bad_cfg_raw = {"configurable": {"thread_id": "t-1"}}
    bad_cfg_cross = thread_config_for("tenant-b", "t-1")

    with pytest.raises(ValueError, match="tenant-namespaced"):
        _assert_scoped_thread_config(bad_cfg_raw, "tenant-a", "t-1")
    with pytest.raises(ValueError, match="tenant-namespaced"):
        _assert_scoped_thread_config(bad_cfg_cross, "tenant-a", "t-1")

    with pytest.raises(ValueError, match="tenant-namespaced"):
        await run_turn(None, principal=alice, thread_id="t-1", prompt="hi", config=bad_cfg_cross)

    with pytest.raises(ValueError, match="tenant-namespaced"):
        await resume_turn(
            None,
            principal=alice,
            thread_id="t-1",
            decisions={"i:0": "approve"},
            config=bad_cfg_raw,
            requested_by_user_id="bob",
        )
