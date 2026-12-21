"""Durable SQLite store for thread ownership, atomic HITL approval claims, and approval TTL."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class PendingApprovalRecord:
    tenant_id: str
    thread_id: str
    requester_user_id: str
    requester_scopes: frozenset[str]
    pending_actions: list[dict[str, Any]]
    status: str
    expires_at: str
    lease_expires_at: str | None = None
    claim_token: str | None = None
    was_stale_resuming: bool = False


class QuotaExceededError(RuntimeError):
    """Raised when a tenant exceeds its configured rate or cost budget."""


class ApprovalConflictError(RuntimeError):
    """Raised when a pending approval is already being resumed, expired, or missing."""


class RuntimeStateStore:
    """Persists thread owners and atomic HITL approval claims across restarts and workers."""

    def __init__(self, db_path: Path | str, *, default_ttl_seconds: int = 300, resuming_lease_seconds: int = 120) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_ttl_seconds = max(1, int(default_ttl_seconds))
        self._resuming_lease_seconds = max(1, int(resuming_lease_seconds))
        self._lock = threading.Lock()
        self._init_schema()

    @property
    def resuming_lease_seconds(self) -> int:
        return self._resuming_lease_seconds

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS threads (
                        tenant_id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        owner_user_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, thread_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pending_approvals (
                        tenant_id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        requester_user_id TEXT NOT NULL,
                        requester_scopes_json TEXT NOT NULL,
                        pending_actions_json TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'pending',
                        expires_at TEXT NOT NULL,
                        lease_expires_at TEXT,
                        claim_token TEXT,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, thread_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenant_mcp_servers (
                        tenant_id TEXT NOT NULL,
                        server_id TEXT NOT NULL,
                        connected_at TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, server_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS thread_locks (
                        tenant_id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        owner_token TEXT NOT NULL,
                        lease_expires_at TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, thread_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenant_usage (
                        tenant_id TEXT NOT NULL,
                        window_key TEXT NOT NULL,
                        request_count INTEGER NOT NULL DEFAULT 0,
                        char_count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (tenant_id, window_key)
                    )
                    """
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def register_thread(self, tenant_id: str, thread_id: str, owner_user_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT owner_user_id FROM threads WHERE tenant_id = ? AND thread_id = ?",
                    (tenant_id, thread_id),
                ).fetchone()
                if existing is not None and existing["owner_user_id"] != owner_user_id:
                    conn.execute("ROLLBACK")
                    raise PermissionError(
                        f"Thread '{thread_id}' already belongs to another user in tenant '{tenant_id}'."
                    )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO threads (tenant_id, thread_id, owner_user_id, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (tenant_id, thread_id, owner_user_id, now),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def get_thread_owner(self, tenant_id: str, thread_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT owner_user_id FROM threads WHERE tenant_id = ? AND thread_id = ?",
                (tenant_id, thread_id),
            ).fetchone()
        return row["owner_user_id"] if row else None

    def set_pending_approval(
        self,
        tenant_id: str,
        thread_id: str,
        requester_user_id: str,
        requester_scopes: frozenset[str] | set[str] | list[str],
        pending_actions: list[dict[str, Any]],
        *,
        ttl_seconds: int | None = None,
        expected_claim_token: str | None = None,
    ) -> bool:
        """Persist pending approval. If expected_claim_token is given, only updates if still owner."""
        now_dt = datetime.now(timezone.utc)
        ttl = self._default_ttl_seconds if ttl_seconds is None else max(0, int(ttl_seconds))
        expires_at = (now_dt + timedelta(seconds=ttl)).isoformat()
        now = now_dt.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if expected_claim_token is not None:
                    cur = conn.execute(
                        """
                        UPDATE pending_approvals
                        SET requester_user_id = ?,
                            requester_scopes_json = ?,
                            pending_actions_json = ?,
                            status = 'pending',
                            expires_at = ?,
                            lease_expires_at = NULL,
                            claim_token = NULL,
                            updated_at = ?
                        WHERE tenant_id = ? AND thread_id = ? AND claim_token = ?
                        """,
                        (
                            requester_user_id,
                            json.dumps(sorted(set(requester_scopes))),
                            json.dumps(pending_actions, default=str),
                            expires_at,
                            now,
                            tenant_id,
                            thread_id,
                            expected_claim_token,
                        ),
                    )
                    conn.execute("COMMIT")
                    return cur.rowcount == 1
                conn.execute(
                    """
                    INSERT INTO pending_approvals (
                        tenant_id, thread_id, requester_user_id, requester_scopes_json,
                        pending_actions_json, status, expires_at, lease_expires_at, claim_token, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', ?, NULL, NULL, ?)
                    ON CONFLICT(tenant_id, thread_id) DO UPDATE SET
                        requester_user_id = excluded.requester_user_id,
                        requester_scopes_json = excluded.requester_scopes_json,
                        pending_actions_json = excluded.pending_actions_json,
                        status = 'pending',
                        expires_at = excluded.expires_at,
                        lease_expires_at = NULL,
                        claim_token = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (
                        tenant_id,
                        thread_id,
                        requester_user_id,
                        json.dumps(sorted(set(requester_scopes))),
                        json.dumps(pending_actions, default=str),
                        expires_at,
                        now,
                    ),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim_pending_approval(
        self, tenant_id: str, thread_id: str
    ) -> PendingApprovalRecord:
        """Atomically transition a pending approval from 'pending' -> 'resuming'.

        Prevents concurrent /resume calls from double-executing approved tools.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM pending_approvals WHERE tenant_id = ? AND thread_id = ?",
                    (tenant_id, thread_id),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError(
                        "No pending approval record found for this thread (fail-closed)."
                    )
                if row["status"] != "pending":
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError(
                        f"Pending approval is already '{row['status']}' (concurrent resume blocked)."
                    )
                if row["expires_at"] <= now:
                    conn.execute(
                        "UPDATE pending_approvals SET status = 'expired', updated_at = ? "
                        "WHERE tenant_id = ? AND thread_id = ?",
                        (now, tenant_id, thread_id),
                    )
                    conn.execute("COMMIT")
                    raise ApprovalConflictError(
                        "Pending approval has expired and can no longer be resumed."
                    )

                lease_exp = (
                    datetime.now(timezone.utc) + timedelta(seconds=self._resuming_lease_seconds)
                ).isoformat()
                claim_token = uuid.uuid4().hex
                cur = conn.execute(
                    """
                    UPDATE pending_approvals
                    SET status = 'resuming', lease_expires_at = ?, claim_token = ?, updated_at = ?
                    WHERE tenant_id = ? AND thread_id = ? AND status = 'pending'
                    """,
                    (lease_exp, claim_token, now, tenant_id, thread_id),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError(
                        "Concurrent resume lost atomic approval claim."
                    )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        return PendingApprovalRecord(
            tenant_id=row["tenant_id"],
            thread_id=row["thread_id"],
            requester_user_id=row["requester_user_id"],
            requester_scopes=frozenset(json.loads(row["requester_scopes_json"])),
            pending_actions=json.loads(row["pending_actions_json"]),
            status="resuming",
            expires_at=row["expires_at"],
            lease_expires_at=lease_exp,
            claim_token=claim_token,
        )

    def renew_approval_lease(self, tenant_id: str, thread_id: str, claim_token: str) -> bool:
        """Heartbeat: extend lease_expires_at while this worker still holds the 'resuming' claim."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=self._resuming_lease_seconds)).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE pending_approvals
                    SET lease_expires_at = ?, updated_at = ?
                    WHERE tenant_id = ? AND thread_id = ? AND status = 'resuming' AND claim_token = ?
                    """,
                    (lease_exp, now, tenant_id, thread_id, claim_token),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_pending_approval(
        self, tenant_id: str, thread_id: str, *, claim_token: str | None = None
    ) -> None:
        """Restore 'resuming' -> 'pending' if validation failed before graph execution."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if claim_token is not None:
                    conn.execute(
                        """
                        UPDATE pending_approvals
                        SET status = 'pending', lease_expires_at = NULL, claim_token = NULL, updated_at = ?
                        WHERE tenant_id = ? AND thread_id = ? AND status = 'resuming' AND claim_token = ?
                        """,
                        (now, tenant_id, thread_id, claim_token),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE pending_approvals
                        SET status = 'pending', lease_expires_at = NULL, claim_token = NULL, updated_at = ?
                        WHERE tenant_id = ? AND thread_id = ? AND status = 'resuming'
                        """,
                        (now, tenant_id, thread_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def clear_pending_approval(
        self, tenant_id: str, thread_id: str, *, claim_token: str | None = None
    ) -> bool:
        """Delete pending approval row. If claim_token is supplied, only deletes if still owner."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if claim_token is not None:
                    cur = conn.execute(
                        "DELETE FROM pending_approvals WHERE tenant_id = ? AND thread_id = ? AND claim_token = ?",
                        (tenant_id, thread_id, claim_token),
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM pending_approvals WHERE tenant_id = ? AND thread_id = ?",
                        (tenant_id, thread_id),
                    )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_failed_approval(
        self, tenant_id: str, thread_id: str, *, claim_token: str | None = None
    ) -> None:
        """Transition 'resuming' or 'aborting' -> 'failed' when execution or abort raises an error.

        Ensures neither a failed resume nor a failed abort can ever leave a row stuck.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if claim_token is not None:
                    conn.execute(
                        """
                        UPDATE pending_approvals
                        SET status = 'failed', lease_expires_at = NULL, claim_token = NULL, updated_at = ?
                        WHERE tenant_id = ? AND thread_id = ?
                          AND status IN ('resuming', 'aborting')
                          AND claim_token = ?
                        """,
                        (now, tenant_id, thread_id, claim_token),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE pending_approvals
                        SET status = 'failed', lease_expires_at = NULL, claim_token = NULL, updated_at = ?
                        WHERE tenant_id = ? AND thread_id = ?
                          AND status IN ('resuming', 'aborting')
                        """,
                        (now, tenant_id, thread_id),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_pending_status(self, tenant_id: str, thread_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM pending_approvals WHERE tenant_id = ? AND thread_id = ?",
                (tenant_id, thread_id),
            ).fetchone()
        return row["status"] if row else None

    def claim_for_abort(self, tenant_id: str, thread_id: str) -> PendingApprovalRecord | None:
        """Atomically claim a pending/failed/expired row for abort ('aborting').

        Blocks with ApprovalConflictError if another worker is actively 'resuming' this thread,
        preventing cross-worker abort/resume overlap.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM pending_approvals WHERE tenant_id = ? AND thread_id = ?",
                    (tenant_id, thread_id),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                was_stale = False
                if row["status"] == "resuming":
                    lease_exp = row["lease_expires_at"]
                    if lease_exp is not None and lease_exp > now:
                        conn.execute("ROLLBACK")
                        raise ApprovalConflictError(
                            "Cannot abort: another worker is actively resuming this approval."
                        )
                    was_stale = True
                if row["status"] == "aborting":
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError(
                        "Cannot abort: another worker is already aborting this approval."
                    )
                abort_token = uuid.uuid4().hex
                cur = conn.execute(
                    """
                    UPDATE pending_approvals
                    SET status = 'aborting', claim_token = ?, updated_at = ?
                    WHERE tenant_id = ? AND thread_id = ?
                      AND status IN ('pending', 'failed', 'expired', 'resuming')
                    """,
                    (abort_token, now, tenant_id, thread_id),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError("Concurrent worker modified pending approval.")
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

        return PendingApprovalRecord(
            tenant_id=row["tenant_id"],
            thread_id=row["thread_id"],
            requester_user_id=row["requester_user_id"],
            requester_scopes=frozenset(json.loads(row["requester_scopes_json"])),
            pending_actions=json.loads(row["pending_actions_json"]),
            status="aborting",
            expires_at=row["expires_at"],
            lease_expires_at=row["lease_expires_at"],
            claim_token=abort_token,
            was_stale_resuming=was_stale,
        )

    def get_pending_approval(self, tenant_id: str, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE tenant_id = ? AND thread_id = ?",
                (tenant_id, thread_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "tenant_id": row["tenant_id"],
            "thread_id": row["thread_id"],
            "requester_user_id": row["requester_user_id"],
            "status": row["status"],
            "expires_at": row["expires_at"],
            "pending_actions": json.loads(row["pending_actions_json"]),
        }

    def list_pending_for_tenant(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return all pending/failed/expired approval records for a tenant (Approvals Inbox)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM pending_approvals
                WHERE tenant_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()
        return [
            {
                "tenant_id": r["tenant_id"],
                "thread_id": r["thread_id"],
                "requester_user_id": r["requester_user_id"],
                "status": r["status"],
                "expires_at": r["expires_at"],
                "updated_at": r["updated_at"],
                "pending_actions": json.loads(r["pending_actions_json"]),
            }
            for r in rows
        ]

    # --- Durable Tenant MCP Registrations ---

    def register_tenant_mcp(self, tenant_id: str, server_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tenant_mcp_servers (tenant_id, server_id, connected_at)
                    VALUES (?, ?, ?)
                    """,
                    (tenant_id, server_id, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def unregister_tenant_mcp(self, tenant_id: str, server_id: str) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "DELETE FROM tenant_mcp_servers WHERE tenant_id = ? AND server_id = ?",
                    (tenant_id, server_id),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def list_tenant_mcp_servers(self, tenant_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT server_id FROM tenant_mcp_servers WHERE tenant_id = ? ORDER BY server_id ASC",
                (tenant_id,),
            ).fetchall()
        return [str(r["server_id"]) for r in rows]

    # --- Cross-Worker Thread Lease Locks (for /chat) ---

    def acquire_thread_lock(
        self, tenant_id: str, thread_id: str, owner_token: str, *, lease_seconds: int = 120
    ) -> None:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_exp = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT owner_token, lease_expires_at FROM thread_locks WHERE tenant_id = ? AND thread_id = ?",
                    (tenant_id, thread_id),
                ).fetchone()
                if row is not None and row["lease_expires_at"] > now and row["owner_token"] != owner_token:
                    conn.execute("ROLLBACK")
                    raise ApprovalConflictError(
                        "Thread is currently busy on another worker. Try again shortly."
                    )
                conn.execute(
                    """
                    INSERT INTO thread_locks (tenant_id, thread_id, owner_token, lease_expires_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(tenant_id, thread_id) DO UPDATE SET
                        owner_token = excluded.owner_token,
                        lease_expires_at = excluded.lease_expires_at
                    """,
                    (tenant_id, thread_id, owner_token, lease_exp),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def renew_thread_lock(
        self, tenant_id: str, thread_id: str, owner_token: str, *, lease_seconds: int = 120
    ) -> bool:
        """Heartbeat: extend thread_locks lease while this worker still owns the lock."""
        lease_exp = (
            datetime.now(timezone.utc) + timedelta(seconds=max(1, int(lease_seconds)))
        ).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE thread_locks
                    SET lease_expires_at = ?
                    WHERE tenant_id = ? AND thread_id = ? AND owner_token = ?
                    """,
                    (lease_exp, tenant_id, thread_id, owner_token),
                )
                conn.execute("COMMIT")
                return cur.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_thread_lock(self, tenant_id: str, thread_id: str, owner_token: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "DELETE FROM thread_locks WHERE tenant_id = ? AND thread_id = ? AND owner_token = ?",
                    (tenant_id, thread_id, owner_token),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    # --- Per-Tenant Rate & Daily Budget Enforcement ---

    def check_and_consume_quota(
        self,
        tenant_id: str,
        *,
        chars: int,
        max_rpm: int = 60,
        max_daily_chars: int = 500_000,
    ) -> None:
        now_dt = datetime.now(timezone.utc)
        minute_key = f"rpm:{now_dt.strftime('%Y%m%d%H%M')}"
        day_key = f"day:{now_dt.strftime('%Y%m%d')}"
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                m_row = conn.execute(
                    "SELECT request_count FROM tenant_usage WHERE tenant_id = ? AND window_key = ?",
                    (tenant_id, minute_key),
                ).fetchone()
                cur_rpm = int(m_row["request_count"]) if m_row else 0
                if cur_rpm + 1 > max_rpm:
                    conn.execute("ROLLBACK")
                    raise QuotaExceededError(
                        f"Tenant rate limit exceeded ({max_rpm} requests/minute)."
                    )

                d_row = conn.execute(
                    "SELECT char_count FROM tenant_usage WHERE tenant_id = ? AND window_key = ?",
                    (tenant_id, day_key),
                ).fetchone()
                cur_chars = int(d_row["char_count"]) if d_row else 0
                if cur_chars + chars > max_daily_chars:
                    conn.execute("ROLLBACK")
                    raise QuotaExceededError(
                        f"Tenant daily character budget exceeded ({max_daily_chars} chars/day)."
                    )

                conn.execute(
                    """
                    INSERT INTO tenant_usage (tenant_id, window_key, request_count, char_count)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(tenant_id, window_key) DO UPDATE SET
                        request_count = request_count + 1,
                        char_count = char_count + excluded.char_count
                    """,
                    (tenant_id, minute_key, chars),
                )
                conn.execute(
                    """
                    INSERT INTO tenant_usage (tenant_id, window_key, request_count, char_count)
                    VALUES (?, ?, 1, ?)
                    ON CONFLICT(tenant_id, window_key) DO UPDATE SET
                        request_count = request_count + 1,
                        char_count = char_count + excluded.char_count
                    """,
                    (tenant_id, day_key, chars),
                )
                # Opportunistically prune expired usage windows so tenant_usage never grows unbounded
                rpm_cutoff = f"rpm:{(now_dt - timedelta(minutes=2)).strftime('%Y%m%d%H%M')}"
                day_cutoff = f"day:{(now_dt - timedelta(days=2)).strftime('%Y%m%d')}"
                conn.execute(
                    "DELETE FROM tenant_usage WHERE (window_key LIKE 'rpm:%' AND window_key < ?) "
                    "OR (window_key LIKE 'day:%' AND window_key < ?)",
                    (rpm_cutoff, day_cutoff),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
