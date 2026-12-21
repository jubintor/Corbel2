"""Short-term context bounding and multi-tenant Long-Term Memory store for Corbel v17.

In `dummy` mode, uses an in-memory store with zero external dependencies.
In `production` mode, lazily wires LangGraph `AsyncPostgresSaver` (short-term
checkpoints) and `AsyncPostgresStore` with `pgvector` index config (long-term
memory) sharing a single `psycopg_pool.AsyncConnectionPool`.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from core.adapters import AdapterSettings, build_embedding_provider
from core.audit import redact_payload


@dataclass(frozen=True)
class MemoryItem:
    memory_id: str
    tenant_id: str
    user_id: str
    namespace: str  # "profile" | "memories" | "org_rules"
    content: str
    created_at: str


def _msg_role(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("role", ""))
    return str(getattr(msg, "type", getattr(msg, "role", "")))


def _msg_content_len(msg: Any) -> int:
    if isinstance(msg, dict):
        return len(str(msg.get("content", "")))
    return len(str(getattr(msg, "content", "")))


def trim_short_term_messages(
    messages: list[Any],
    *,
    max_messages: int = 20,
    max_chars: int = 24_000,
) -> list[Any]:
    """Keep system prompt(s) plus the most recent turns within a bounded character/message budget.

    Works on both OpenAI-style message dicts and LangChain BaseMessage objects.
    """
    if not messages:
        return []
    system_msgs = [m for m in messages if _msg_role(m) == "system"]
    non_system = [m for m in messages if _msg_role(m) != "system"]

    kept: list[Any] = []
    total_chars = sum(_msg_content_len(m) for m in system_msgs)
    for msg in reversed(non_system[-max_messages:]):
        msg_len = _msg_content_len(msg)
        if kept and total_chars + msg_len > max_chars:
            break
        kept.append(msg)
        total_chars += msg_len
    kept.reverse()
    return system_msgs + kept


def format_memories_for_prompt(items: list[MemoryItem]) -> str:
    """Format retrieved tenant/user long-term memories for injection into a turn prompt."""
    if not items:
        return ""
    lines = ["Relevant Long-Term Memories (tenant-scoped, redacted):"]
    for item in items:
        lines.append(f"- [{item.namespace}] {item.content}")
    return "\n".join(lines)


class TenantLongTermMemoryStore:
    """Tenant- and user-namespaced long-term memory store (dev InMemory / prod AsyncPostgresStore adapter)."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str], list[MemoryItem]] = {}

    def put_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        namespace: str,
        content: str,
    ) -> MemoryItem:
        if namespace not in {"profile", "memories", "org_rules"}:
            raise ValueError(f"Unsupported memory namespace: {namespace!r}")
        if not content.strip():
            raise ValueError("Memory content cannot be empty.")

        safe_content = str(redact_payload({"text": content.strip()})["text"])
        scope_user = "*" if namespace == "org_rules" else user_id
        key = (tenant_id, scope_user, namespace)
        existing = self._items.setdefault(key, [])

        for item in existing:
            if item.content == safe_content:
                return item

        item = MemoryItem(
            memory_id=f"mem-{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            user_id=scope_user,
            namespace=namespace,
            content=safe_content,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        existing.append(item)
        return item

    def search_memories(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        limit: int = 5,
    ) -> list[MemoryItem]:
        candidates = (
            list(self._items.get((tenant_id, user_id, "profile"), []))
            + list(self._items.get((tenant_id, user_id, "memories"), []))
            + list(self._items.get((tenant_id, "*", "org_rules"), []))
        )
        if not query.strip():
            return candidates[-limit:]
        q_terms = {w.lower() for w in query.split() if len(w) > 2}
        scored = sorted(
            candidates,
            key=lambda m: sum(1 for t in q_terms if t in m.content.lower()),
            reverse=True,
        )
        return scored[:limit]

    async def aput_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        namespace: str,
        content: str,
    ) -> MemoryItem:
        return self.put_memory(
            tenant_id=tenant_id,
            user_id=user_id,
            namespace=namespace,
            content=content,
        )

    async def asearch_memories(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        limit: int = 5,
    ) -> list[MemoryItem]:
        return self.search_memories(
            tenant_id=tenant_id,
            user_id=user_id,
            query=query,
            limit=limit,
        )


class PostgresLongTermMemoryStore(TenantLongTermMemoryStore):
    """Production Long-Term Memory adapter backed by LangGraph `AsyncPostgresStore` + pgvector.

    Strictly namespaces every write/read by:
      - `(tenant_id, user_id, "profile")`
      - `(tenant_id, user_id, "memories")`
      - `(tenant_id, "*", "org_rules")`
    and applies `redact_payload()` before every write.
    """

    def __init__(self, pg_store: Any) -> None:
        super().__init__()
        self._pg_store = pg_store

    async def aput_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        namespace: str,
        content: str,
    ) -> MemoryItem:
        if namespace not in {"profile", "memories", "org_rules"}:
            raise ValueError(f"Unsupported memory namespace: {namespace!r}")
        if not content.strip():
            raise ValueError("Memory content cannot be empty.")

        safe_content = str(redact_payload({"text": content.strip()})["text"])
        scope_user = "*" if namespace == "org_rules" else user_id
        ns_tuple = (tenant_id, scope_user, namespace)
        item = MemoryItem(
            memory_id=f"mem-{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            user_id=scope_user,
            namespace=namespace,
            content=safe_content,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        await self._pg_store.aput(
            ns_tuple,
            item.memory_id,
            {
                "text": item.content,
                "memory_id": item.memory_id,
                "tenant_id": item.tenant_id,
                "user_id": item.user_id,
                "namespace": item.namespace,
                "created_at": item.created_at,
            },
        )
        return item

    async def asearch_memories(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str = "",
        limit: int = 5,
    ) -> list[MemoryItem]:
        namespaces = [
            (tenant_id, user_id, "profile"),
            (tenant_id, user_id, "memories"),
            (tenant_id, "*", "org_rules"),
        ]
        found: list[tuple[float, MemoryItem]] = []
        search_query = query.strip() or None
        for ns in namespaces:
            rows = await self._pg_store.asearch(ns, query=search_query, limit=limit)
            for row in rows:
                val = getattr(row, "value", None)
                if not isinstance(val, dict):
                    continue
                score = float(getattr(row, "score", 0.0) or 0.0)
                found.append(
                    (
                        score,
                        MemoryItem(
                            memory_id=str(val.get("memory_id") or getattr(row, "key", "")),
                            tenant_id=str(val.get("tenant_id", ns[0])),
                            user_id=str(val.get("user_id", ns[1])),
                            namespace=str(val.get("namespace", ns[2])),
                            content=str(val.get("text", "")),
                            created_at=str(val.get("created_at", "")),
                        ),
                    )
                )
        found.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
        return [item for _, item in found[:limit]]


def build_pgvector_index_config(
    settings: AdapterSettings,
    *,
    embed_fn: Any | None = None,
) -> dict[str, Any]:
    """Build LangGraph AsyncPostgresStore pgvector index configuration."""
    embed = embed_fn
    if embed is None:
        embed_model = os.getenv("CORBEL_MEMORY_EMBED_MODEL", "").strip()
        if embed_model:
            embed = embed_model
        else:
            embed = build_embedding_provider(settings).embed_dense
    return {
        "dims": settings.dense_dim,
        "embed": embed,
        "fields": ["text"],
    }


@dataclass
class PostgresPersistenceBundle:
    """Shared psycopg async pool + LangGraph checkpointer + pgvector memory store."""

    pool: Any
    checkpointer: Any
    pg_store: Any
    memory_store: PostgresLongTermMemoryStore

    async def close(self) -> None:
        close_fn = getattr(self.pool, "close", None)
        if callable(close_fn):
            res = close_fn()
            if hasattr(res, "__await__"):
                await res


async def create_postgres_persistence(
    settings: AdapterSettings,
    *,
    embed_fn: Any | None = None,
    pool: Any | None = None,
    saver_cls: Any | None = None,
    store_cls: Any | None = None,
) -> PostgresPersistenceBundle:
    """Lazily initialize shared psycopg AsyncConnectionPool + AsyncPostgresSaver + AsyncPostgresStore.

    All PostgreSQL/LangGraph-Postgres imports are strictly lazy so `CORBEL_ADAPTER_MODE=dummy`
    runs cleanly without `psycopg` or `langgraph-checkpoint-postgres` installed.
    """
    owns_pool = pool is None
    if pool is None:
        if not settings.postgres_dsn:
            raise RuntimeError(
                "CORBEL_POSTGRES_DSN is required when CORBEL_ADAPTER_MODE=production."
            )
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(
            conninfo=settings.postgres_dsn,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await pool.open()

    try:
        if saver_cls is None:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver as _Saver

            saver_cls = _Saver
        if store_cls is None:
            from langgraph.store.postgres.aio import AsyncPostgresStore as _Store

            store_cls = _Store

        checkpointer = saver_cls(pool)
        await checkpointer.setup()

        index_config = build_pgvector_index_config(settings, embed_fn=embed_fn)
        pg_store = store_cls(pool, index=index_config)
        await pg_store.setup()

        return PostgresPersistenceBundle(
            pool=pool,
            checkpointer=checkpointer,
            pg_store=pg_store,
            memory_store=PostgresLongTermMemoryStore(pg_store),
        )
    except Exception:
        if owns_pool:
            close_fn = getattr(pool, "close", None)
            if callable(close_fn):
                res = close_fn()
                if hasattr(res, "__await__"):
                    await res
        raise
