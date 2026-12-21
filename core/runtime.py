"""Async execution lifecycle, atomic HITL resume with lease-safe cleanup, TTL, and durable SoD."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import shutil
import uuid
import weakref
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from core.audit import AuditStore
from core.security import (
    ApprovalGrant,
    Principal,
    ScopeDeniedError,
    bind_principal,
    compute_args_hash,
    grant_approval,
    scoped_checkpoint_thread_id,
    validate_safe_id,
)
from core.state_store import ApprovalConflictError, RuntimeStateStore


logger = logging.getLogger("corbel.runtime")


class PendingApprovalError(RuntimeError):
    """Raised when a thread has pending HITL interrupts and cannot accept a new chat turn."""


class TransientLLMError(RuntimeError):
    """Raised when the upstream LLM provider fails with a transient 503/429/network error after retries."""


class ScopeRevocationError(RuntimeError):
    """Raised when the scope revocation store cannot be read or parsed (fail-closed -> 503)."""


_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504, 529}
_TRANSIENT_ERROR_MARKERS = (
    "503",
    "unavailable",
    "high demand",
    "overloaded",
    "rate limit",
    "ratelimit",
    "429",
    "resource_exhausted",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "readtimeout",
    "timed out",
    "connection reset",
)


def _is_transient_llm_error(exc: Exception) -> bool:
    """Provider-agnostic check for transient upstream LLM errors (Gemini, OpenAI, Anthropic, Bedrock)."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in _TRANSIENT_STATUS_CODES:
            return True
    resp = getattr(exc, "response", None)
    if resp is not None:
        resp_code = getattr(resp, "status_code", None)
        if isinstance(resp_code, int) and resp_code in _TRANSIENT_STATUS_CODES:
            return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def _llm_retry_config() -> tuple[int, float]:
    max_attempts = max(1, min(int(os.getenv("CORBEL_LLM_MAX_RETRIES", "3")), 6))
    base_delay = max(0.1, min(float(os.getenv("CORBEL_LLM_RETRY_BASE_SECONDS", "1.0")), 10.0))
    return max_attempts, base_delay


def _has_pending_hitl_interrupt(
    snapshot: Any,
    state_store: RuntimeStateStore | None,
    tenant_id: str,
    thread_id: str,
) -> bool:
    """Return True only when a thread is paused on an actual HITL interrupt (not a crashed LLM node)."""
    if not getattr(snapshot, "next", None):
        return False
    if _extract_pending_from_snapshot(snapshot):
        return True
    if state_store is not None and hasattr(state_store, "get_pending_approval"):
        try:
            if state_store.get_pending_approval(tenant_id, thread_id):
                return True
        except Exception:
            pass
    # If snapshot is a minimal test double without `.tasks`, preserve conservative fail-closed behavior.
    if not hasattr(snapshot, "tasks"):
        return True
    return False

_THREAD_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


def _get_thread_lock(scoped_tid: str) -> asyncio.Lock:
    lock = _THREAD_LOCKS.get(scoped_tid)
    if lock is None:
        lock = asyncio.Lock()
        _THREAD_LOCKS[scoped_tid] = lock
    return lock


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Structured result returned to FastAPI or CLI callers."""

    thread_id: str
    status: str  # "completed" | "interrupted"
    reply: str
    pending_actions: list[dict[str, Any]]


def new_thread_id(thread_id: str | None = None) -> str:
    if thread_id is not None:
        return validate_safe_id(thread_id, "thread_id")
    return f"thread-{uuid.uuid4().hex[:10]}"


def thread_config_for(
    tenant_id: str, thread_id: str, recursion_limit: int = 200
) -> dict[str, Any]:
    """Build LangGraph config with a tenant-namespaced checkpoint thread ID."""
    scoped_tid = scoped_checkpoint_thread_id(tenant_id, thread_id)
    return {"configurable": {"thread_id": scoped_tid}, "recursion_limit": recursion_limit}


def _assert_scoped_thread_config(
    config: dict[str, Any], tenant_id: str, thread_id: str
) -> str:
    """Enforce that LangGraph config uses the exact tenant-namespaced checkpoint thread ID."""
    expected = scoped_checkpoint_thread_id(tenant_id, thread_id)
    configurable = config.get("configurable") if isinstance(config, dict) else None
    actual = configurable.get("thread_id") if isinstance(configurable, dict) else None
    if actual != expected:
        raise ValueError(
            f"Checkpoint config thread_id mismatch: expected tenant-namespaced '{expected}', got {actual!r}."
        )
    return expected


def seed_workspace(workspace_dir: Path, template_dir: Path | None = None) -> None:
    """Ensure workspace directories exist and optionally copy template files."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (workspace_dir / "docs").mkdir(exist_ok=True)
    (workspace_dir / "work").mkdir(exist_ok=True)

    if template_dir and template_dir.exists():
        agents_src = template_dir / "AGENTS.md"
        agents_dst = workspace_dir / "AGENTS.md"
        if agents_src.exists() and not agents_dst.exists():
            shutil.copy2(agents_src, agents_dst)

        skills_src = template_dir / "skills"
        skills_dst = workspace_dir / "skills"
        if skills_src.exists() and not skills_dst.exists():
            shutil.copytree(skills_src, skills_dst)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    return str(content)


def _extract_reply(result: dict[str, Any]) -> str:
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            text = _content_to_text(msg.content).strip()
            if text:
                return text
    return ""


def _extract_pending_actions(result: dict[str, Any]) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for intr in result.get("__interrupt__", []):
        for idx, req in enumerate(intr.value.get("action_requests", [])):
            args = req.get("args", {})
            actions.append({
                "action_id": f"{intr.id}:{idx}",
                "interrupt_id": intr.id,
                "action_index": idx,
                "tool_name": req.get("name"),
                "arguments": args,
                "args_hash": compute_args_hash(args),
            })
    return actions


async def _audit_record(audit_store: AuditStore | None, **kwargs: Any) -> None:
    if audit_store is not None:
        await asyncio.to_thread(audit_store.record, **kwargs)


async def run_turn(
    agent: Any,
    *,
    principal: Principal,
    thread_id: str,
    prompt: str,
    config: dict[str, Any],
    audit_store: AuditStore | None = None,
    state_store: RuntimeStateStore | None = None,
    approval_ttl_seconds: int | None = None,
    thread_lock_lease_seconds: int = 120,
    quota_check: Callable[[], None] | None = None,
) -> RunOutcome:
    """Execute one user message under the caller's verified Principal context."""
    validate_safe_id(thread_id, "thread_id")
    scoped_tid = _assert_scoped_thread_config(config, principal.tenant_id, thread_id)
    lock_token = uuid.uuid4().hex
    async with _get_thread_lock(scoped_tid):
        heartbeat_task: asyncio.Task[None] | None = None
        if state_store is not None:
            await asyncio.to_thread(
                state_store.acquire_thread_lock,
                principal.tenant_id,
                thread_id,
                lock_token,
                lease_seconds=thread_lock_lease_seconds,
            )
            interval = max(0.2, thread_lock_lease_seconds / 3.0)

            async def _thread_lock_heartbeat() -> None:
                while True:
                    await asyncio.sleep(interval)
                    try:
                        still_owned = await asyncio.to_thread(
                            state_store.renew_thread_lock,
                            principal.tenant_id,
                            thread_id,
                            lock_token,
                            lease_seconds=thread_lock_lease_seconds,
                        )
                    except Exception as exc:
                        logger.warning(
                            "runtime.thread_lock_heartbeat_error thread=%s error=%s",
                            thread_id,
                            exc,
                        )
                        continue
                    if not still_owned:
                        logger.warning("runtime.thread_lock_lost thread=%s", thread_id)
                        return

            heartbeat_task = asyncio.create_task(_thread_lock_heartbeat())
        try:
            return await _run_turn_locked(
                agent,
                principal=principal,
                thread_id=thread_id,
                prompt=prompt,
                config=config,
                audit_store=audit_store,
                state_store=state_store,
                approval_ttl_seconds=approval_ttl_seconds,
                quota_check=quota_check,
            )
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat_task
            if state_store is not None:
                await asyncio.to_thread(
                    state_store.release_thread_lock,
                    principal.tenant_id,
                    thread_id,
                    lock_token,
                )


async def _run_turn_locked(
    agent: Any,
    *,
    principal: Principal,
    thread_id: str,
    prompt: str,
    config: dict[str, Any],
    audit_store: AuditStore | None = None,
    state_store: RuntimeStateStore | None = None,
    approval_ttl_seconds: int | None = None,
    quota_check: Callable[[], None] | None = None,
) -> RunOutcome:
    with bind_principal(principal, thread_id=thread_id):
        snapshot = await agent.aget_state(config)
        if _has_pending_hitl_interrupt(snapshot, state_store, principal.tenant_id, thread_id):
            raise PendingApprovalError(
                "Thread has pending human-approval interrupts. Call resume_turn first."
            )
        if getattr(snapshot, "next", None):
            logger.warning(
                "runtime.recovering_crashed_turn thread=%s next=%s",
                thread_id,
                getattr(snapshot, "next", None),
            )
        if quota_check is not None:
            await asyncio.to_thread(quota_check)

        await _audit_record(
            audit_store,
            event_type="chat_turn",
            decision="STARTED",
            reason="User submitted prompt.",
            tenant_id=principal.tenant_id,
            thread_id=thread_id,
            actor_user_id=principal.user_id,
            metadata={"prompt_length": len(prompt)},
        )

        max_attempts, base_delay = _llm_retry_config()
        result: Any = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=config,
                )
                break
            except Exception as exc:
                is_transient = _is_transient_llm_error(exc)
                if is_transient and attempt < max_attempts:
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "runtime.llm_transient_retry thread=%s attempt=%d/%d delay=%.2fs error=%s",
                        thread_id,
                        attempt,
                        max_attempts,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                    continue
                await _audit_record(
                    audit_store,
                    event_type="chat_turn",
                    decision="FAILED_TRANSIENT" if is_transient else "FAILED",
                    reason=f"Chat turn failed with {type(exc).__name__} (attempt {attempt}/{max_attempts}).",
                    tenant_id=principal.tenant_id,
                    thread_id=thread_id,
                    actor_user_id=principal.user_id,
                )
                if is_transient:
                    raise TransientLLMError(
                        "Upstream LLM provider is temporarily overloaded or unavailable. Please retry in a moment."
                    ) from exc
                raise

        pending = _extract_pending_actions(result)

        if pending and state_store is not None:
            await asyncio.to_thread(
                state_store.set_pending_approval,
                principal.tenant_id,
                thread_id,
                principal.user_id,
                principal.scopes,
                pending,
                ttl_seconds=approval_ttl_seconds,
            )

        if pending:
            for act in pending:
                await _audit_record(
                    audit_store,
                    event_type="hitl_pause",
                    decision="PAUSED_APPROVAL",
                    reason="Action paused for human approval.",
                    tenant_id=principal.tenant_id,
                    thread_id=thread_id,
                    actor_user_id=principal.user_id,
                    tool_name=act.get("tool_name"),
                    metadata={
                        "action_id": act["action_id"],
                        "args_hash": act.get("args_hash"),
                        "arguments": act.get("arguments", {}),
                    },
                )
        else:
            await _audit_record(
                audit_store,
                event_type="chat_turn",
                decision="COMPLETED",
                reason="Chat turn completed without pending approvals.",
                tenant_id=principal.tenant_id,
                thread_id=thread_id,
                actor_user_id=principal.user_id,
            )

        return RunOutcome(
            thread_id=thread_id,
            status="interrupted" if pending else "completed",
            reply=_extract_reply(result),
            pending_actions=pending,
        )


def _extract_pending_from_snapshot(snapshot: Any) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            val = getattr(intr, "value", None) or {}
            if not isinstance(val, dict):
                continue
            for idx, req in enumerate(val.get("action_requests", [])):
                args = req.get("args", {})
                actions.append({
                    "action_id": f"{intr.id}:{idx}",
                    "interrupt_id": intr.id,
                    "action_index": idx,
                    "tool_name": req.get("name"),
                    "arguments": args,
                    "args_hash": compute_args_hash(args),
                })
    return actions


async def stream_turn(
    agent: Any,
    *,
    principal: Principal,
    thread_id: str,
    prompt: str,
    config: dict[str, Any],
    audit_store: AuditStore | None = None,
    state_store: RuntimeStateStore | None = None,
    approval_ttl_seconds: int | None = None,
    thread_lock_lease_seconds: int = 120,
    quota_check: Callable[[], None] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Execute one user message and stream LLM text tokens as structured events."""
    validate_safe_id(thread_id, "thread_id")
    scoped_tid = _assert_scoped_thread_config(config, principal.tenant_id, thread_id)
    lock_token = uuid.uuid4().hex
    async with _get_thread_lock(scoped_tid):
        heartbeat_task: asyncio.Task[None] | None = None
        if state_store is not None:
            await asyncio.to_thread(
                state_store.acquire_thread_lock,
                principal.tenant_id,
                thread_id,
                lock_token,
                lease_seconds=thread_lock_lease_seconds,
            )
            interval = max(0.2, thread_lock_lease_seconds / 3.0)

            async def _thread_lock_heartbeat() -> None:
                while True:
                    await asyncio.sleep(interval)
                    try:
                        still_owned = await asyncio.to_thread(
                            state_store.renew_thread_lock,
                            principal.tenant_id,
                            thread_id,
                            lock_token,
                            lease_seconds=thread_lock_lease_seconds,
                        )
                    except Exception as exc:
                        logger.warning(
                            "runtime.thread_lock_heartbeat_error thread=%s error=%s",
                            thread_id,
                            exc,
                        )
                        continue
                    if not still_owned:
                        logger.warning("runtime.thread_lock_lost thread=%s", thread_id)
                        return

            heartbeat_task = asyncio.create_task(_thread_lock_heartbeat())
        try:
            with bind_principal(principal, thread_id=thread_id):
                snapshot = await agent.aget_state(config)
                if _has_pending_hitl_interrupt(snapshot, state_store, principal.tenant_id, thread_id):
                    raise PendingApprovalError(
                        "Thread has pending human-approval interrupts. Call resume_turn first."
                    )
                if getattr(snapshot, "next", None):
                    logger.warning(
                        "runtime.recovering_crashed_stream_turn thread=%s next=%s",
                        thread_id,
                        getattr(snapshot, "next", None),
                    )
                if quota_check is not None:
                    await asyncio.to_thread(quota_check)

                await _audit_record(
                    audit_store,
                    event_type="chat_turn",
                    decision="STARTED",
                    reason="User submitted streaming prompt.",
                    tenant_id=principal.tenant_id,
                    thread_id=thread_id,
                    actor_user_id=principal.user_id,
                    metadata={"prompt_length": len(prompt), "streaming": True},
                )

                max_attempts, base_delay = _llm_retry_config()
                reply_parts: list[str] = []
                for attempt in range(1, max_attempts + 1):
                    try:
                        async for item in agent.astream(
                            {"messages": [HumanMessage(content=prompt)]},
                            config=config,
                            stream_mode="messages",
                        ):
                            msg = item[0] if isinstance(item, tuple) else item
                            if isinstance(msg, (AIMessageChunk, AIMessage)):
                                # Skip intermediate tool-call chunks that carry no displayable text
                                if msg.content:
                                    chunk_text = _content_to_text(msg.content)
                                    if chunk_text:
                                        reply_parts.append(chunk_text)
                                        yield {"event": "delta", "delta": chunk_text}
                        break
                    except Exception as exc:
                        is_transient = _is_transient_llm_error(exc)
                        # Only retry cleanly if no tokens have been sent to the client yet.
                        if is_transient and not reply_parts and attempt < max_attempts:
                            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                            logger.warning(
                                "runtime.stream_llm_transient_retry thread=%s attempt=%d/%d delay=%.2fs error=%s",
                                thread_id,
                                attempt,
                                max_attempts,
                                delay,
                                exc,
                            )
                            await asyncio.sleep(delay)
                            continue
                        await _audit_record(
                            audit_store,
                            event_type="chat_turn",
                            decision="FAILED_TRANSIENT" if is_transient else "FAILED",
                            reason=f"Streaming chat turn failed with {type(exc).__name__} (attempt {attempt}/{max_attempts}).",
                            tenant_id=principal.tenant_id,
                            thread_id=thread_id,
                            actor_user_id=principal.user_id,
                        )
                        if is_transient:
                            raise TransientLLMError(
                                "Upstream LLM provider is temporarily overloaded or unavailable. Please retry in a moment."
                            ) from exc
                        raise

                final_snapshot = await agent.aget_state(config)
                pending = _extract_pending_from_snapshot(final_snapshot)
                final_reply = "".join(reply_parts).strip()
                if not final_reply and isinstance(getattr(final_snapshot, "values", None), dict):
                    final_reply = _extract_reply(final_snapshot.values)

                if pending and state_store is not None:
                    await asyncio.to_thread(
                        state_store.set_pending_approval,
                        principal.tenant_id,
                        thread_id,
                        principal.user_id,
                        principal.scopes,
                        pending,
                        ttl_seconds=approval_ttl_seconds,
                    )

                if pending:
                    for act in pending:
                        await _audit_record(
                            audit_store,
                            event_type="hitl_pause",
                            decision="PAUSED_APPROVAL",
                            reason="Action paused for human approval.",
                            tenant_id=principal.tenant_id,
                            thread_id=thread_id,
                            actor_user_id=principal.user_id,
                            tool_name=act.get("tool_name"),
                            metadata={
                                "action_id": act["action_id"],
                                "args_hash": act.get("args_hash"),
                                "arguments": act.get("arguments", {}),
                            },
                        )
                else:
                    await _audit_record(
                        audit_store,
                        event_type="chat_turn",
                        decision="COMPLETED",
                        reason="Streaming chat turn completed without pending approvals.",
                        tenant_id=principal.tenant_id,
                        thread_id=thread_id,
                        actor_user_id=principal.user_id,
                    )

                yield {
                    "event": "done",
                    "thread_id": thread_id,
                    "status": "interrupted" if pending else "completed",
                    "reply": final_reply,
                    "pending_actions": pending,
                }
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat_task
            if state_store is not None:
                await asyncio.to_thread(
                    state_store.release_thread_lock,
                    principal.tenant_id,
                    thread_id,
                    lock_token,
                )

async def resume_turn(
    agent: Any,
    *,
    principal: Principal,
    thread_id: str,
    decisions: dict[str, str],
    config: dict[str, Any],
    requested_by_user_id: str | None = None,
    allow_self_approval: bool = False,
    audit_store: AuditStore | None = None,
    state_store: RuntimeStateStore | None = None,
    agent_builder: Any | None = None,
    scope_resolver: Callable[[str, str], frozenset[str] | None] | None = None,
    revoked_scopes_resolver: Callable[[str, str], frozenset[str]] | None = None,
    quota_check: Callable[[], None] | None = None,
) -> RunOutcome:
    """Resume a paused graph with atomic claim, lease-safe error cleanup, TTL, and durable SoD.

    Every step after claim_pending_approval is guarded:
    - Any pre-execution failure (SoD, scope_resolver, agent_builder, aget_state, validation)
      releases the claim ('resuming' -> 'pending') so the thread never gets stuck.
    - Any failure during graph/tool execution marks the claim 'failed' (at-most-once).
    """
    validate_safe_id(thread_id, "thread_id")

    if not principal.has_scope("hitl:approve"):
        reason = f"Principal '{principal.user_id}' lacks required scope 'hitl:approve'."
        await _audit_record(
            audit_store,
            event_type="hitl_resume",
            decision="DENIED_SCOPE",
            reason=reason,
            tenant_id=principal.tenant_id,
            thread_id=thread_id,
            actor_user_id=requested_by_user_id,
            approver_user_id=principal.user_id,
        )
        raise ScopeDeniedError(reason)

    for action_id, dec in decisions.items():
        if dec not in {"approve", "reject"}:
            raise ValueError(
                f"Invalid decision '{dec}' for '{action_id}': must be 'approve' or 'reject'."
            )

    scoped_tid = _assert_scoped_thread_config(config, principal.tenant_id, thread_id)
    async with _get_thread_lock(scoped_tid):
        claimed = None
        if state_store is not None:
            claimed = await asyncio.to_thread(
                state_store.claim_pending_approval, principal.tenant_id, thread_id
            )

        invoked_graph = False
        try:
            effective_requester = (
                claimed.requester_user_id if claimed is not None else requested_by_user_id
            )

            # Fail-closed Separation of Duties
            if not allow_self_approval:
                if effective_requester is None:
                    reason = (
                        "Separation of duties violation: original requester is unknown; "
                        "cannot verify independent approval (fail-closed)."
                    )
                    await _audit_record(
                        audit_store,
                        event_type="hitl_resume",
                        decision="DENIED_SOD_UNKNOWN",
                        reason=reason,
                        tenant_id=principal.tenant_id,
                        thread_id=thread_id,
                        approver_user_id=principal.user_id,
                    )
                    raise PermissionError(reason)

                if effective_requester == principal.user_id:
                    reason = (
                        f"Separation of duties violation: '{principal.user_id}' cannot approve "
                        f"their own pending action."
                    )
                    await _audit_record(
                        audit_store,
                        event_type="hitl_resume",
                        decision="DENIED_SOD",
                        reason=reason,
                        tenant_id=principal.tenant_id,
                        thread_id=thread_id,
                        actor_user_id=effective_requester,
                        approver_user_id=principal.user_id,
                    )
                    raise PermissionError(reason)

            if claimed is not None and claimed.tenant_id != principal.tenant_id:
                raise PermissionError(
                    "Cross-tenant approval claim mismatch (fail-closed)."
                )

            # Build execution Principal (intersecting with live scope_resolver & revocations)
            target_tenant = claimed.tenant_id if claimed is not None else principal.tenant_id
            target_user = (
                claimed.requester_user_id
                if claimed is not None
                else (effective_requester or principal.user_id)
            )
            effective_scopes = (
                claimed.requester_scopes if claimed is not None else principal.scopes
            )
            if scope_resolver is not None:
                live_scopes = scope_resolver(target_tenant, target_user)
                if live_scopes is None:
                    raise PermissionError(
                        f"Requester '{target_user}' is no longer active or has been revoked."
                    )
                effective_scopes = effective_scopes & frozenset(live_scopes)
            if revoked_scopes_resolver is not None:
                revoked = frozenset(
                    revoked_scopes_resolver(target_tenant, target_user)
                )
                if "*" in revoked:
                    raise PermissionError(
                        f"Requester '{target_user}' has been revoked."
                    )
                effective_scopes = effective_scopes - revoked
            exec_principal = Principal(
                tenant_id=target_tenant,
                user_id=target_user,
                scopes=effective_scopes,
            )

            active_agent = (
                agent_builder(exec_principal, thread_id)
                if agent_builder is not None
                else agent
            )

            with bind_principal(exec_principal, thread_id=thread_id):
                snapshot = await active_agent.aget_state(config)
                if not snapshot.next:
                    if claimed is not None and state_store is not None:
                        await asyncio.to_thread(
                            state_store.clear_pending_approval,
                            principal.tenant_id,
                            thread_id,
                        )
                        claimed = None
                    raise RuntimeError("No paused interrupts found on this thread.")

                interrupts = [
                    intr for task in snapshot.tasks for intr in getattr(task, "interrupts", ())
                ]
                expected_action_ids = {
                    f"{intr.id}:{idx}"
                    for intr in interrupts
                    for idx, _ in enumerate(intr.value.get("action_requests", []))
                }
                if not expected_action_ids:
                    raise RuntimeError("No pending action requests found in paused interrupts.")
                extra_action_ids = sorted(set(decisions.keys()) - expected_action_ids)
                if extra_action_ids:
                    raise ValueError(
                        f"Unexpected decision action_id(s) not present in pending interrupts: {extra_action_ids}"
                    )
                resume_payload: dict[str, Any] = {}
                approved_grants: list[ApprovalGrant] = []

                for intr in interrupts:
                    action_requests = intr.value.get("action_requests", [])
                    per_interrupt_decisions: list[dict[str, str]] = []

                    for idx, req in enumerate(action_requests):
                        action_id = f"{intr.id}:{idx}"
                        if action_id not in decisions:
                            raise ValueError(
                                f"Missing explicit decision for pending action '{action_id}' ({req.get('name')})."
                            )
                        dec = decisions[action_id]
                        tool_name = req.get("name")
                        tool_args = req.get("args", {})
                        args_hash = compute_args_hash(tool_args)
                        per_interrupt_decisions.append({"type": dec})

                        if dec == "approve" and tool_name:
                            approved_grants.append(ApprovalGrant.for_action(tool_name, tool_args))

                        await _audit_record(
                            audit_store,
                            event_type="hitl_decision",
                            decision="APPROVED" if dec == "approve" else "REJECTED",
                            reason=f"Approver '{principal.user_id}' selected '{dec}'.",
                            tenant_id=principal.tenant_id,
                            thread_id=thread_id,
                            actor_user_id=effective_requester,
                            approver_user_id=principal.user_id,
                            tool_name=tool_name,
                            metadata={
                                "action_id": action_id,
                                "args_hash": args_hash,
                                "arguments": tool_args,
                            },
                        )

                    resume_payload[intr.id] = {"decisions": per_interrupt_decisions}

                if quota_check is not None:
                    await asyncio.to_thread(quota_check)

                invoked_graph = True
                lease_lost = asyncio.Event()
                heartbeat_task: asyncio.Task[None] | None = None
                if claimed is not None and claimed.claim_token and state_store is not None:
                    interval = max(0.2, state_store.resuming_lease_seconds / 3.0)
                    token_for_hb = claimed.claim_token

                    async def _lease_heartbeat() -> None:
                        while True:
                            await asyncio.sleep(interval)
                            try:
                                still_owned = await asyncio.to_thread(
                                    state_store.renew_approval_lease,
                                    principal.tenant_id,
                                    thread_id,
                                    token_for_hb,
                                )
                            except Exception as exc:
                                logger.warning(
                                    "runtime.approval_heartbeat_error thread=%s error=%s",
                                    thread_id,
                                    exc,
                                )
                                continue
                            if not still_owned:
                                lease_lost.set()
                                logger.warning(
                                    "runtime.approval_lease_lost thread=%s", thread_id
                                )
                                return

                    heartbeat_task = asyncio.create_task(_lease_heartbeat())
                try:
                    with grant_approval(*approved_grants):
                        result = await active_agent.ainvoke(
                            Command(resume=resume_payload), config=config
                        )
                finally:
                    if heartbeat_task is not None:
                        heartbeat_task.cancel()
                        with suppress(asyncio.CancelledError):
                            await heartbeat_task
        except BaseException as exc:
            if claimed is not None and state_store is not None:
                if invoked_graph:
                    await asyncio.to_thread(
                        state_store.mark_failed_approval,
                        principal.tenant_id,
                        thread_id,
                        claim_token=claimed.claim_token,
                    )
                    await _audit_record(
                        audit_store,
                        event_type="hitl_resume",
                        decision="EXECUTION_FAILED",
                        reason=f"Graph execution failed after resume; claim marked failed (at-most-once): {type(exc).__name__}",
                        tenant_id=principal.tenant_id,
                        thread_id=thread_id,
                        actor_user_id=effective_requester,
                        approver_user_id=principal.user_id,
                    )
                else:
                    await asyncio.to_thread(
                        state_store.release_pending_approval,
                        principal.tenant_id,
                        thread_id,
                        claim_token=claimed.claim_token,
                    )
            raise

        pending = _extract_pending_actions(result)
        if state_store is not None:
            token = claimed.claim_token if claimed is not None else None
            if pending:
                updated = await asyncio.to_thread(
                    state_store.set_pending_approval,
                    principal.tenant_id,
                    thread_id,
                    exec_principal.user_id,
                    exec_principal.scopes,
                    pending,
                    expected_claim_token=token,
                )
                if not updated:
                    logger.warning(
                        "runtime.chained_pending_claim_lost thread=%s lease_lost=%s",
                        thread_id,
                        lease_lost.is_set(),
                    )
            else:
                cleared = await asyncio.to_thread(
                    state_store.clear_pending_approval,
                    principal.tenant_id,
                    thread_id,
                    claim_token=token,
                )
                if not cleared:
                    logger.warning(
                        "runtime.clear_pending_claim_lost thread=%s lease_lost=%s",
                        thread_id,
                        lease_lost.is_set(),
                    )

        return RunOutcome(
            thread_id=thread_id,
            status="interrupted" if pending else "completed",
            reply=_extract_reply(result),
            pending_actions=pending,
        )


def _build_synthetic_abort_tool_messages(snapshot: Any, reason: str) -> list[ToolMessage]:
    """Build error ToolMessages for any unresponded tool_calls in the last AIMessage."""
    messages = (
        snapshot.values.get("messages", [])
        if hasattr(snapshot, "values") and isinstance(snapshot.values, dict)
        else []
    )
    responded_ids = {
        getattr(m, "tool_call_id", None)
        for m in messages
        if isinstance(m, ToolMessage)
    }
    synthetic: list[ToolMessage] = []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tc_id = tc.get("id")
                if tc_id and tc_id not in responded_ids:
                    synthetic.append(
                        ToolMessage(
                            content=f"ABORTED: {reason}",
                            tool_call_id=tc_id,
                            name=tc.get("name", "unknown_tool"),
                            status="error",
                        )
                    )
            break
    return synthetic


def _find_terminal_node_for_abort(agent: Any) -> str | None:
    """Return the graph node whose outgoing edge targets '__end__' (never '__end__' itself)."""
    get_graph = getattr(agent, "get_graph", None)
    if not callable(get_graph):
        return None
    try:
        graph = get_graph()
        edges = getattr(graph, "edges", ())
    except Exception:
        return None
    unconditional: list[str] = []
    conditional: list[str] = []
    for edge in edges:
        target = getattr(edge, "target", None)
        source = getattr(edge, "source", None)
        if target == "__end__" and source and source not in ("__start__", "__end__"):
            if getattr(edge, "conditional", False):
                conditional.append(source)
            else:
                unconditional.append(source)
    if unconditional:
        return unconditional[-1]
    if conditional:
        return conditional[-1]
    return None


async def abort_turn(
    agent: Any,
    *,
    principal: Principal,
    thread_id: str,
    config: dict[str, Any],
    reason: str = "Aborted pending/failed/expired approval.",
    audit_store: AuditStore | None = None,
    state_store: RuntimeStateStore | None = None,
) -> RunOutcome:
    """Atomically cancel a pending, expired, failed, or stale-resuming HITL state."""
    validate_safe_id(thread_id, "thread_id")
    scoped_tid = _assert_scoped_thread_config(config, principal.tenant_id, thread_id)
    async with _get_thread_lock(scoped_tid):
        claimed = None
        if state_store is not None:
            claimed = await asyncio.to_thread(
                state_store.claim_for_abort, principal.tenant_id, thread_id
            )

        was_stale_resuming = bool(claimed and claimed.was_stale_resuming)
        try:
            with bind_principal(principal, thread_id=thread_id):
                snapshot = await agent.aget_state(config)
                reply = "Pending approval aborted."

                if snapshot.next:
                    interrupts = [
                        intr for task in snapshot.tasks for intr in getattr(task, "interrupts", ())
                    ]
                    if interrupts:
                        resume_payload: dict[str, Any] = {}
                        for intr in interrupts:
                            reqs = intr.value.get("action_requests", [])
                            resume_payload[intr.id] = {
                                "decisions": [{"type": "reject"} for _ in range(len(reqs))]
                            }
                        result = await agent.ainvoke(Command(resume=resume_payload), config=config)
                        reply = _extract_reply(result) or reply
                    else:
                        synthetic_msgs = _build_synthetic_abort_tool_messages(snapshot, reason)
                        terminal_node = _find_terminal_node_for_abort(agent)
                        abort_msgs: list[Any] = [
                            *synthetic_msgs,
                            AIMessage(content=f"Aborted: {reason}"),
                        ]
                        if terminal_node is not None:
                            await agent.aupdate_state(
                                config,
                                {"messages": abort_msgs},
                                as_node=terminal_node,
                            )
                        else:
                            await agent.aupdate_state(
                                config,
                                {"messages": abort_msgs},
                            )
                        reply = f"Aborted: {reason}"
        except Exception:
            if state_store is not None:
                await asyncio.to_thread(
                    state_store.mark_failed_approval,
                    principal.tenant_id,
                    thread_id,
                    claim_token=claimed.claim_token if claimed is not None else None,
                )
            raise

        if state_store is not None:
            await asyncio.to_thread(
                state_store.clear_pending_approval,
                principal.tenant_id,
                thread_id,
                claim_token=claimed.claim_token if claimed is not None else None,
            )

        await _audit_record(
            audit_store,
            event_type="hitl_abort",
            decision="ABORTED_OUTCOME_UNKNOWN" if was_stale_resuming else "ABORTED",
            reason=(
                f"Aborted stale resuming lease (prior execution outcome unknown): {reason}"
                if was_stale_resuming
                else reason
            ),
            tenant_id=principal.tenant_id,
            thread_id=thread_id,
            actor_user_id=principal.user_id,
        )

        return RunOutcome(
            thread_id=thread_id,
            status="completed",
            reply=reply,
            pending_actions=[],
        )
