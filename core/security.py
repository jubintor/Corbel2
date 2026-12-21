"""Identity-bound Principal, strict ID validation, RBAC, tenant-scoped tools, and argument-bound HITL enforcement."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

logger = logging.getLogger("corbel.security")

SAFE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
SAFE_USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_|@.:-]{1,128}$")


def validate_safe_id(value: str, label: str = "identifier") -> str:
    """Reject path traversal, slashes, whitespace, or malformed IDs."""
    if not isinstance(value, str) or not SAFE_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"Invalid {label}: must match ^[a-zA-Z0-9_-]{{1,64}}$."
        )
    return value


def validate_user_id(value: str, label: str = "user_id") -> str:
    """Validate IdP-compatible user_id (e.g. Auth0 'auth0|...', emails) while blocking traversal/control chars."""
    if (
        not isinstance(value, str)
        or ".." in value
        or "/" in value
        or "\\" in value
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or not SAFE_USER_ID_PATTERN.fullmatch(value)
    ):
        raise ValueError(
            f"Invalid {label}: must match ^[A-Za-z0-9_|@.:-]{{1,128}}$ with no '..', slashes, whitespace, or control chars."
        )
    return value


def safe_workspace_path(base_dir: Path, tenant_id: str, thread_id: str) -> Path:
    """Resolve a tenant/thread workspace path and verify strict directory containment."""
    clean_tenant = validate_safe_id(tenant_id, "tenant_id")
    clean_thread = validate_safe_id(thread_id, "thread_id")
    root = base_dir.resolve()
    target = (root / clean_tenant / clean_thread).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Resolved workspace path escapes base workspace directory.")
    return target


def scoped_checkpoint_thread_id(tenant_id: str, thread_id: str) -> str:
    """Namespace checkpoint thread IDs by tenant so two tenants never share state."""
    clean_tenant = validate_safe_id(tenant_id, "tenant_id")
    clean_thread = validate_safe_id(thread_id, "thread_id")
    return f"{clean_tenant}::{clean_thread}"


def _normalize_for_hash(obj: Any) -> Any:
    """Normalize numeric types (e.g. 250 == 250.0) so Pydantic coercion doesn't break grants."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        return int(obj) if obj.is_integer() else obj
    if isinstance(obj, dict):
        return {str(k): _normalize_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_hash(v) for v in obj]
    return obj


def compute_args_hash(arguments: dict[str, Any] | None) -> str:
    """Deterministic SHA-256 fingerprint of normalized tool call arguments for approval binding."""
    normalized = _normalize_for_hash(arguments or {})
    canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- Security Exceptions ---


class SecurityPolicyError(PermissionError):
    """Base exception for all runtime authorization, tenant, and approval failures."""


class UnauthenticatedPrincipalError(SecurityPolicyError):
    """Raised when a guarded operation runs without a bound Principal."""


class ScopeDeniedError(SecurityPolicyError):
    """Raised when the active Principal lacks required permission scopes."""


class TenantIsolationError(SecurityPolicyError):
    """Raised when a Principal attempts to access another tenant's resources."""


class ApprovalRequiredError(SecurityPolicyError):
    """Raised when an approval-gated tool is invoked without a matching argument-bound human grant."""


# --- Identity, Approval Grant & Policy Models ---


@dataclass(frozen=True, slots=True)
class Principal:
    """Immutable verified caller identity and granted permission scopes."""

    tenant_id: str
    user_id: str
    scopes: frozenset[str]
    allowed_tenants: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        validate_safe_id(self.tenant_id, "tenant_id")
        validate_user_id(self.user_id, "user_id")
        if not self.allowed_tenants:
            object.__setattr__(self, "allowed_tenants", frozenset({self.tenant_id}))
        else:
            for tid in self.allowed_tenants:
                validate_safe_id(tid, "allowed_tenant_id")

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def can_access_tenant(self, target_tenant_id: str) -> bool:
        return target_tenant_id in self.allowed_tenants


@dataclass(frozen=True, slots=True)
class ApprovalGrant:
    """Binds a human approval to a specific tool name and exact argument hash."""

    tool_name: str
    args_hash: str

    @classmethod
    def for_action(cls, tool_name: str, arguments: dict[str, Any] | None) -> ApprovalGrant:
        return cls(tool_name=tool_name, args_hash=compute_args_hash(arguments))


@dataclass(frozen=True, slots=True)
class SecurityAuditEvent:
    """Structured record emitted on authorization denials or allowed executions."""

    timestamp: str
    decision: str
    tenant_id: str | None
    user_id: str | None
    thread_id: str | None
    tool_name: str
    reason: str
    args_hash: str | None = None
    required_all_scopes: tuple[str, ...] = ()
    required_any_scopes: tuple[str, ...] = ()


AuditSink = Callable[[SecurityAuditEvent], None]


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Declarative access and governance rules attached to a registered tool."""

    tool_name: str
    all_of_scopes: frozenset[str]
    any_of_scopes: frozenset[str] = field(default_factory=frozenset)
    require_approval: bool = True
    tenant_arg: str | None = None
    owner_tenant_id: str | None = None

    def is_satisfied_by(self, principal: Principal) -> bool:
        if self.owner_tenant_id is not None and not principal.can_access_tenant(
            self.owner_tenant_id
        ):
            return False
        if not self.all_of_scopes.issubset(principal.scopes):
            return False
        if self.any_of_scopes and not (self.any_of_scopes & principal.scopes):
            return False
        return True


# --- Request-Scoped ContextVars ---


_CURRENT_PRINCIPAL: ContextVar[Principal | None] = ContextVar(
    "_CURRENT_PRINCIPAL", default=None
)
_CURRENT_THREAD_ID: ContextVar[str | None] = ContextVar(
    "_CURRENT_THREAD_ID", default=None
)
_APPROVED_GRANTS: ContextVar[frozenset[ApprovalGrant]] = ContextVar(
    "_APPROVED_GRANTS", default=frozenset()
)


def set_principal(principal: Principal) -> Token[Principal | None]:
    return _CURRENT_PRINCIPAL.set(principal)


def reset_principal(token: Token[Principal | None]) -> None:
    _CURRENT_PRINCIPAL.reset(token)


@contextmanager
def bind_principal(
    principal: Principal, *, thread_id: str | None = None
) -> Iterator[Principal]:
    """Context manager guaranteeing deterministic Principal & thread_id cleanup."""
    p_token = _CURRENT_PRINCIPAL.set(principal)
    t_token = _CURRENT_THREAD_ID.set(thread_id)
    try:
        yield principal
    finally:
        _CURRENT_THREAD_ID.reset(t_token)
        _CURRENT_PRINCIPAL.reset(p_token)


@contextmanager
def grant_approval(*grants: ApprovalGrant) -> Iterator[None]:
    """Bind argument-specific human approval grants during a resumed HITL turn."""
    current = _APPROVED_GRANTS.get()
    token = _APPROVED_GRANTS.set(current | frozenset(grants))
    try:
        yield
    finally:
        _APPROVED_GRANTS.reset(token)


def get_thread_id() -> str | None:
    """Return the active thread_id bound to the current execution context, if any."""
    return _CURRENT_THREAD_ID.get()


def get_principal() -> Principal:
    """Return the active Principal or fail closed if unbound."""
    principal = _CURRENT_PRINCIPAL.get()
    if principal is None:
        raise UnauthenticatedPrincipalError(
            "No authenticated Principal bound to execution context."
        )
    return principal


def require_tenant(resource_tenant_id: str, *, tool_name: str = "data_access") -> Principal:
    """Verify the active Principal is authorized for the target resource's tenant_id."""
    validate_safe_id(resource_tenant_id, "resource_tenant_id")
    principal = get_principal()
    if not principal.can_access_tenant(resource_tenant_id):
        raise TenantIsolationError(
            f"Tenant isolation violation on '{tool_name}': Principal '{principal.user_id}' "
            f"(tenant='{principal.tenant_id}') cannot access tenant '{resource_tenant_id}'."
        )
    return principal


# --- Guarded Tool Proxy (Unbypassable Wrapper for External Tools) ---


class _GuardedToolProxy(BaseTool):
    """Wraps any BaseTool so _run, _arun, invoke, and ainvoke all enforce ToolPolicy and post-execution auditing."""

    inner_tool: Any
    authorize_fn: Any
    record_outcome_fn: Any
    policy: Any

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        principal, args_hash = self.authorize_fn(self.policy, kwargs)
        try:
            if hasattr(self.inner_tool, "func") and self.inner_tool.func is not None:
                res = self.inner_tool.func(*args, **kwargs)
            else:
                res = self.inner_tool._run(*args, **kwargs)
        except Exception as exc:
            self.record_outcome_fn(self.policy, principal, args_hash, ok=False, error=exc)
            raise
        self.record_outcome_fn(self.policy, principal, args_hash, ok=True, error=None)
        return res

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        principal, args_hash = await asyncio.to_thread(self.authorize_fn, self.policy, kwargs)
        try:
            if hasattr(self.inner_tool, "coroutine") and self.inner_tool.coroutine is not None:
                res = await self.inner_tool.coroutine(*args, **kwargs)
            else:
                res = await self.inner_tool._arun(*args, **kwargs)
        except Exception as exc:
            await asyncio.to_thread(
                self.record_outcome_fn, self.policy, principal, args_hash, ok=False, error=exc
            )
            raise
        await asyncio.to_thread(
            self.record_outcome_fn, self.policy, principal, args_hash, ok=True, error=None
        )
        return res


# --- Tool Registry ---


class ToolRegistry:
    """Central catalog enforcing RBAC, tenant-scoped tools, argument-bound HITL, and audit logging."""

    def __init__(self, *, audit_sink: AuditSink | None = None) -> None:
        # Keyed by (owner_tenant_id, tool_name); owner_tenant_id=None means shared built-in tool.
        self._tools: dict[tuple[str | None, str], BaseTool] = {}
        self._policies: dict[tuple[str | None, str], ToolPolicy] = {}
        self._audit_sink = audit_sink

    def set_audit_sink(self, sink: AuditSink | None) -> None:
        self._audit_sink = sink

    @property
    def approval_required(self) -> frozenset[str]:
        return frozenset(
            policy.tool_name
            for policy in self._policies.values()
            if policy.require_approval
        )

    def approval_required_for(self, tenant_id: str) -> frozenset[str]:
        return frozenset(
            policy.tool_name
            for policy in self._policies.values()
            if policy.require_approval
            and (policy.owner_tenant_id is None or policy.owner_tenant_id == tenant_id)
        )

    def get_policy(
        self, tool_name: str, *, tenant_id: str | None = None
    ) -> ToolPolicy | None:
        if tenant_id is not None and (tenant_id, tool_name) in self._policies:
            return self._policies[(tenant_id, tool_name)]
        return self._policies.get((None, tool_name))

    def get_tool(
        self, tool_name: str, *, tenant_id: str | None = None
    ) -> BaseTool | None:
        if tenant_id is not None and (tenant_id, tool_name) in self._tools:
            return self._tools[(tenant_id, tool_name)]
        return self._tools.get((None, tool_name))

    def _emit_audit(
        self,
        *,
        decision: str,
        tool_name: str,
        reason: str,
        principal: Principal | None = None,
        policy: ToolPolicy | None = None,
        args_hash: str | None = None,
    ) -> None:
        event = SecurityAuditEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            decision=decision,
            tenant_id=principal.tenant_id if principal else None,
            user_id=principal.user_id if principal else None,
            thread_id=_CURRENT_THREAD_ID.get(),
            tool_name=tool_name,
            reason=reason,
            args_hash=args_hash,
            required_all_scopes=tuple(sorted(policy.all_of_scopes)) if policy else (),
            required_any_scopes=tuple(sorted(policy.any_of_scopes)) if policy else (),
        )
        if decision.startswith("DENIED"):
            logger.warning(
                "security.%s tool=%s tenant=%s user=%s reason=%s",
                decision.lower(),
                tool_name,
                event.tenant_id,
                event.user_id,
                reason,
            )
        if self._audit_sink is not None:
            self._audit_sink(event)

    def _record_outcome(
        self,
        policy: ToolPolicy,
        principal: Principal,
        args_hash: str,
        *,
        ok: bool,
        error: Exception | None,
    ) -> None:
        self._emit_audit(
            decision="EXECUTED_OK" if ok else "EXECUTED_ERROR",
            tool_name=policy.tool_name,
            reason="Tool executed successfully." if ok else f"Tool raised {type(error).__name__}: {error}",
            principal=principal,
            policy=policy,
            args_hash=args_hash,
        )

    def _authorize_call(self, policy: ToolPolicy, kwargs: dict[str, Any]) -> tuple[Principal, str]:
        """Enforce identity, tenant ownership, RBAC scopes, tenant_arg, and argument-bound HITL."""
        args_hash = compute_args_hash(kwargs)
        try:
            principal = get_principal()
        except UnauthenticatedPrincipalError as exc:
            self._emit_audit(
                decision="DENIED_UNBOUND",
                tool_name=policy.tool_name,
                reason=str(exc),
                policy=policy,
                args_hash=args_hash,
            )
            raise

        if policy.owner_tenant_id is not None and not principal.can_access_tenant(
            policy.owner_tenant_id
        ):
            reason = (
                f"Tenant isolation violation: tool '{policy.tool_name}' belongs to "
                f"tenant '{policy.owner_tenant_id}', not '{principal.tenant_id}'."
            )
            self._emit_audit(
                decision="DENIED_TENANT",
                tool_name=policy.tool_name,
                reason=reason,
                principal=principal,
                policy=policy,
            )
            raise TenantIsolationError(reason)

        if not policy.is_satisfied_by(principal):
            reason = (
                f"Principal '{principal.user_id}' (tenant='{principal.tenant_id}') lacks "
                f"required scopes (all_of={sorted(policy.all_of_scopes)}, "
                f"any_of={sorted(policy.any_of_scopes)})."
            )
            self._emit_audit(
                decision="DENIED_SCOPE",
                tool_name=policy.tool_name,
                reason=reason,
                principal=principal,
                policy=policy,
            )
            raise ScopeDeniedError(reason)

        pre_injection_kwargs = dict(kwargs)
        if policy.tenant_arg:
            if policy.tenant_arg not in kwargs or kwargs[policy.tenant_arg] is None:
                kwargs[policy.tenant_arg] = principal.tenant_id
            else:
                requested_tenant = str(kwargs[policy.tenant_arg])
                if not principal.can_access_tenant(requested_tenant):
                    reason = (
                        f"Cross-tenant call blocked on '{policy.tool_name}': caller tenant "
                        f"'{principal.tenant_id}' != requested '{requested_tenant}'."
                    )
                    self._emit_audit(
                        decision="DENIED_TENANT",
                        tool_name=policy.tool_name,
                        reason=reason,
                        principal=principal,
                        policy=policy,
                    )
                    raise TenantIsolationError(reason)

        if policy.require_approval:
            active_grants = _APPROVED_GRANTS.get()
            post_grant = ApprovalGrant.for_action(policy.tool_name, kwargs)
            pre_grant = ApprovalGrant.for_action(policy.tool_name, pre_injection_kwargs)
            # Also match when LLM omitted tenant_arg completely vs Pydantic defaulting it to None
            stripped_kwargs = (
                {k: v for k, v in pre_injection_kwargs.items() if k != policy.tenant_arg}
                if policy.tenant_arg and pre_injection_kwargs.get(policy.tenant_arg) is None
                else pre_injection_kwargs
            )
            stripped_grant = ApprovalGrant.for_action(policy.tool_name, stripped_kwargs)
            if (
                post_grant not in active_grants
                and pre_grant not in active_grants
                and stripped_grant not in active_grants
            ):
                reason = (
                    f"Tool '{policy.tool_name}' requires an exact argument-bound human "
                    f"approval grant before execution."
                )
                self._emit_audit(
                    decision="DENIED_APPROVAL",
                    tool_name=policy.tool_name,
                    reason=reason,
                    principal=principal,
                    policy=policy,
                )
                raise ApprovalRequiredError(reason)

        args_hash = compute_args_hash(kwargs)
        self._emit_audit(
            decision="ALLOWED",
            tool_name=policy.tool_name,
            reason="Authorized tool invocation.",
            principal=principal,
            policy=policy,
            args_hash=args_hash,
        )
        return principal, args_hash

    @staticmethod
    def _normalize_policy(
        *,
        tool_name: str,
        scope: str | None,
        scopes: Sequence[str] | None,
        any_of_scopes: Sequence[str] | None,
        require_approval: bool,
        tenant_arg: str | None,
        owner_tenant_id: str | None,
    ) -> ToolPolicy:
        if owner_tenant_id is not None:
            validate_safe_id(owner_tenant_id, "owner_tenant_id")
        required_all: set[str] = set()
        if scope:
            required_all.add(scope)
        if scopes:
            required_all.update(scopes)
        required_any = frozenset(any_of_scopes or ())
        if not required_all and not required_any:
            raise ValueError(
                f"Tool '{tool_name}' must declare at least one required scope (fail-closed)."
            )
        return ToolPolicy(
            tool_name=tool_name,
            all_of_scopes=frozenset(required_all),
            any_of_scopes=required_any,
            require_approval=require_approval,
            tenant_arg=tenant_arg,
            owner_tenant_id=owner_tenant_id,
        )

    def register(
        self,
        *,
        scope: str | None = None,
        scopes: Sequence[str] | None = None,
        any_of_scopes: Sequence[str] | None = None,
        require_approval: bool = True,
        tenant_arg: str | None = None,
        owner_tenant_id: str | None = None,
        name: str | None = None,
    ) -> Callable[[Callable[..., Any]], BaseTool]:
        """Decorator registering a local sync or async function with RBAC & HITL guards."""

        def decorator(fn: Callable[..., Any]) -> BaseTool:
            tool_name = name or fn.__name__
            policy = self._normalize_policy(
                tool_name=tool_name,
                scope=scope,
                scopes=scopes,
                any_of_scopes=any_of_scopes,
                require_approval=require_approval,
                tenant_arg=tenant_arg,
                owner_tenant_id=owner_tenant_id,
            )

            if inspect.iscoroutinefunction(fn):

                @wraps(fn)
                async def guarded_async(*args: Any, **kwargs: Any) -> Any:
                    principal, args_hash = await asyncio.to_thread(self._authorize_call, policy, kwargs)
                    try:
                        res = await fn(*args, **kwargs)
                    except Exception as exc:
                        await asyncio.to_thread(
                            self._record_outcome, policy, principal, args_hash, ok=False, error=exc
                        )
                        raise
                    await asyncio.to_thread(
                        self._record_outcome, policy, principal, args_hash, ok=True, error=None
                    )
                    return res

                tool = StructuredTool.from_function(
                    coroutine=guarded_async,
                    name=tool_name,
                    description=fn.__doc__ or f"Execute {tool_name}",
                )
            else:

                @wraps(fn)
                def guarded_sync(*args: Any, **kwargs: Any) -> Any:
                    principal, args_hash = self._authorize_call(policy, kwargs)
                    try:
                        res = fn(*args, **kwargs)
                    except Exception as exc:
                        self._record_outcome(policy, principal, args_hash, ok=False, error=exc)
                        raise
                    self._record_outcome(policy, principal, args_hash, ok=True, error=None)
                    return res

                tool = StructuredTool.from_function(
                    func=guarded_sync,
                    name=tool_name,
                    description=fn.__doc__ or f"Execute {tool_name}",
                )

            key = (owner_tenant_id, tool_name)
            self._tools[key] = tool
            self._policies[key] = policy
            return tool

        return decorator

    def register_external(
        self,
        tool: BaseTool,
        *,
        scope: str | None = None,
        scopes: Sequence[str] | None = None,
        any_of_scopes: Sequence[str] | None = None,
        require_approval: bool = True,
        tenant_arg: str | None = None,
        owner_tenant_id: str | None = None,
    ) -> BaseTool:
        """Wrap an external tool inside an unbypassable _GuardedToolProxy bound to owner_tenant_id."""
        policy = self._normalize_policy(
            tool_name=tool.name,
            scope=scope,
            scopes=scopes,
            any_of_scopes=any_of_scopes,
            require_approval=require_approval,
            tenant_arg=tenant_arg,
            owner_tenant_id=owner_tenant_id,
        )

        wrapped = _GuardedToolProxy(
            name=tool.name,
            description=tool.description,
            args_schema=getattr(tool, "args_schema", None),
            inner_tool=tool,
            authorize_fn=self._authorize_call,
            record_outcome_fn=self._record_outcome,
            policy=policy,
        )
        key = (owner_tenant_id, tool.name)
        self._tools[key] = wrapped
        self._policies[key] = policy
        return wrapped

    def unregister_for_tenant_prefix(self, tenant_id: str, prefix: str) -> list[str]:
        """Remove all tenant-owned tools matching '<prefix>_' (used by /mcp/disconnect)."""
        removed: list[str] = []
        to_delete = [
            key
            for key in self._tools
            if key[0] == tenant_id and (key[1] == prefix or key[1].startswith(f"{prefix}_"))
        ]
        for key in to_delete:
            self._tools.pop(key, None)
            self._policies.pop(key, None)
            removed.append(key[1])
        return removed

    def tools_for(self, principal: Principal) -> list[BaseTool]:
        """Return only tools owned by (or shared with) and permitted for the Principal."""
        allowed: list[BaseTool] = []
        for key, tool in self._tools.items():
            policy = self._policies[key]
            if policy.is_satisfied_by(principal):
                allowed.append(tool)
            else:
                logger.debug(
                    "security.tool_filtered tool=%s owner_tenant=%s caller_tenant=%s user=%s",
                    policy.tool_name,
                    policy.owner_tenant_id,
                    principal.tenant_id,
                    principal.user_id,
                )
        return allowed
