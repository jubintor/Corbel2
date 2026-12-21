"""Server-side allowlist and fail-closed classification policy for tenant-scoped MCP servers."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# Minimal safe baseline environment variables passed to stdio MCP subprocesses.
# Secrets like CORBEL_JWT_SECRET or OPENAI_API_KEY are NEVER inherited.
_SAFE_DEFAULT_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "PYTHONUTF8",
)

# Host secrets, reserved tenant keys, and code-injection env vars that must NEVER
# be forwarded to an MCP subprocess — even if listed in env_allowlist or connection["env"].
_FORBIDDEN_ENV_KEYS = frozenset(
    {
        "CORBEL_TENANT_ID",
        "CORBEL_JWT_SECRET",
        "CORBEL_DATABASE_URL",
        "DATABASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONSTARTUP",
    }
)


def _validate_env_allowlist(allowlist: frozenset[str]) -> None:
    for key in allowlist:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"env_allowlist contains blank or invalid key: {key!r}")
        if key.upper() in _FORBIDDEN_ENV_KEYS:
            raise ValueError(
                f"Forbidden environment variable cannot be allowlisted for MCP subprocesses: {key!r}"
            )


def _validate_static_conn_env(
    raw_env: Any,
    *,
    allowlist: frozenset[str],
) -> dict[str, str]:
    """Validate connection['env'] strictly against env_allowlist and forbidden keys."""
    if raw_env is None:
        return {}
    if not isinstance(raw_env, Mapping):
        raise TypeError(
            f"MCP connection['env'] must be a mapping of str -> str, got {type(raw_env).__name__}"
        )
    validated: dict[str, str] = {}
    for key, val in raw_env.items():
        if not isinstance(key, str) or not key.strip():
            raise TypeError(f"MCP connection['env'] contains invalid key: {key!r}")
        if not isinstance(val, str):
            raise TypeError(
                f"MCP connection['env'][{key!r}] must be str, got {type(val).__name__}"
            )
        if key.upper() in _FORBIDDEN_ENV_KEYS:
            raise ValueError(
                f"Forbidden environment variable blocked in MCP connection['env']: {key!r}"
            )
        if key not in allowlist:
            raise ValueError(
                f"MCP connection['env'] key {key!r} is not in env_allowlist; "
                "static connection config cannot bypass the environment allowlist."
            )
        validated[key] = val
    return validated


@dataclass(frozen=True, slots=True)
class AllowedMcpServer:
    """Server-side definition of an approved MCP connector.

    Callers can ONLY connect servers listed here by server_id.
    Every tool exposed by an MCP server defaults to mcp:write + require_approval=True
    unless its exact tool name (with or without server prefix) is listed in read_only_tools.
    """

    server_id: str
    transport: str  # "stdio" | "http"
    connection: dict[str, Any]
    read_only_tools: frozenset[str] = field(default_factory=frozenset)
    env_allowlist: frozenset[str] = field(default_factory=frozenset)
    read_scope: str = "mcp:read"
    write_scope: str = "mcp:write"

    def __post_init__(self) -> None:
        _validate_env_allowlist(self.env_allowlist)
        if self.transport == "stdio":
            _validate_static_conn_env(
                self.connection.get("env"),
                allowlist=self.env_allowlist,
            )

    def connection_for_tenant(self, tenant_id: str) -> dict[str, Any]:
        """Return a tenant-isolated connection config with a minimal, secret-free environment."""
        _validate_env_allowlist(self.env_allowlist)
        conn = dict(self.connection)
        if self.transport == "stdio":
            # Re-validate connection["env"] at use time in case the underlying dict was mutated
            static_env = _validate_static_conn_env(
                conn.get("env"),
                allowlist=self.env_allowlist,
            )
            env: dict[str, str] = {}
            for key in _SAFE_DEFAULT_ENV_KEYS:
                if key in os.environ:
                    env[key] = os.environ[key]
            for key in self.env_allowlist:
                if key in os.environ:
                    env[key] = os.environ[key]
            env.update(static_env)
            env["CORBEL_TENANT_ID"] = tenant_id
            conn["env"] = env
        elif self.transport == "http":
            raw_headers = conn.get("headers", {})
            headers = {
                k: v
                for k, v in dict(raw_headers).items()
                if str(k).lower() != "x-corbel-tenant-id"
            }
            headers["X-Corbel-Tenant-Id"] = tenant_id
            conn["headers"] = headers
        return conn

    def classify_tool(self, tool_name: str) -> tuple[str, bool]:
        """Return (required_scope, require_approval). Fail-closed by default."""
        unprefixed = (
            tool_name[len(self.server_id) + 1 :]
            if tool_name.startswith(f"{self.server_id}_")
            else tool_name
        )
        if tool_name in self.read_only_tools or unprefixed in self.read_only_tools:
            return (self.read_scope, False)
        return (self.write_scope, True)


def default_mcp_allowlist() -> dict[str, AllowedMcpServer]:
    """Static server-side allowlist of approved MCP servers."""
    return {
        "comms": AllowedMcpServer(
            server_id="comms",
            transport="stdio",
            connection={
                "transport": "stdio",
                "command": sys.executable,
                "args": ["mcp_servers/workspace_comms.py"],
            },
            read_only_tools=frozenset({"list_slack_channels"}),
        ),
        "rag": AllowedMcpServer(
            server_id="rag",
            transport="stdio",
            connection={
                "transport": "stdio",
                "command": sys.executable,
                "args": ["mcp_servers/rag_server.py"],
            },
            read_only_tools=frozenset({"rag_search"}),
            env_allowlist=frozenset(
                {
                    "CORBEL_ADAPTER_MODE",
                    "CORBEL_QDRANT_URL",
                    "CORBEL_QDRANT_COLLECTION",
                    "CORBEL_REDIS_URL",
                    "CORBEL_WEB_SEARCH_PROVIDER",
                    "CORBEL_DENSE_DIM",
                    "CORBEL_EMBEDDING_MODEL",
                    "CORBEL_GRADER_MODEL",
                    "CORBEL_RERANKER_URL",
                    "CORBEL_RERANKER_MODEL",
                    "CORBEL_CACHE_SIMILARITY_THRESHOLD",
                }
            ),
        ),
    }
