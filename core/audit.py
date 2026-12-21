"""Multi-worker safe, tamper-evident SQLite audit ledger with external cryptographic signing,
remote append-only forwarding, WORM checkpoint publishing, monotonic anchoring,
independent height reconciliation, and US + GCC PII redaction.

Security Model Note:
    Application-layer code cannot itself replace hardware/IAM key custody or
    out-of-band infrastructure. For production tamper-resistance against full
    application/DB compromise, wire `AuditStore` to:
      1. `signer`: an external KMS/HSM/TPM signing service (`ExternalSignerProtocol` /
         `HttpKmsSigner`) whose private key is unreachable by the app process.
      2. `remote_audit_service`: a remote append-only ledger (`RemoteAuditServiceProtocol` /
         `HttpRemoteAuditService`) receiving every record immediately on commit.
      3. `checkpoint_publisher`: an immutable WORM/object-lock/transparency-log publisher
         (`CheckpointPublisherProtocol` / `WormFileCheckpointPublisher`) for signed
         interval checkpoints (`seq + entry_hash + timestamp + key_id + signature`).
      4. Independent monitoring calling `reconcile_audit_heights()` / `compare_external_state()`
         from outside the application host to compare local vs. external heights and hashes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger("corbel.audit")

GENESIS_HASH = "0" * 64

_SENSITIVE_KEY_TOKENS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "private_key",
    "ssn",
    "emirates_id",
    "iban",
    "credit_card",
    "card_number",
    "cvv",
)

# Best-effort PII / secret regexes (US + GCC formats).
# Order matters: specific IDs (Emirates ID, IBAN, CPR/QID/Iqama) run BEFORE phone patterns.
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_EMIRATES_ID_RE = re.compile(r"\b784(?:[\s-]?\d{4}[\s-]?\d{7}[\s-]?\d)\b")
_BAHRAIN_CPR_RE = re.compile(r"(?i)\b(cpr|bahrain\s+id)([\s:#-]*)\d{9}\b")
_QATAR_QID_RE = re.compile(r"(?i)\b(qid|qatar\s+id)([\s:#-]*)\d{11}\b")
_SAUDI_IQAMA_RE = re.compile(r"(?i)\b(iqama|saudi\s+id)([\s:#-]*)[12]\d{9}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){2,7}(?:[\s-]?[A-Z0-9]{1,4})?\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_GCC_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+|00)(?:971|973|966|974|965|968)[\s.-]?(?:\d[\s.-]?){7,10}\d(?!\w)"
)
_LOCAL_GCC_MOBILE_RE = re.compile(
    r"(?i)\b(telephone|mobile|phone|tel|cell|whatsapp|call|contact)([\s:#-]*)(?:0?5\d[\s.-]?\d{3}[\s.-]?\d{4}|[35679]\d{3}[\s.-]?\d{4})\b"
)
_UNLABELLED_GCC_LOCAL_RE = re.compile(
    r"(?<!\w)(?:05\d[\s.-]?\d{3}[\s.-]?\d{4}|[35679]\d{3}[\s.-]?\d{4})(?!\w)"
)
_US_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[\s.-])?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\w)"
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS)


def _passes_luhn(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, ch in enumerate(reverse_digits):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if _passes_luhn(digits):
        return "[REDACTED_CARD]"
    return raw


def redact_string(
    value: str,
    *,
    max_len: int = 256,
    redact_unlabelled_local_phones: bool = False,
) -> str:
    """Best-effort scrubbing of common US/GCC PII and credential patterns before auditing."""
    cleaned = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", value)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _EMIRATES_ID_RE.sub("[REDACTED_EMIRATES_ID]", cleaned)
    cleaned = _BAHRAIN_CPR_RE.sub(r"\1\2[REDACTED_CPR]", cleaned)
    cleaned = _QATAR_QID_RE.sub(r"\1\2[REDACTED_QID]", cleaned)
    cleaned = _SAUDI_IQAMA_RE.sub(r"\1\2[REDACTED_IQAMA]", cleaned)
    cleaned = _IBAN_RE.sub("[REDACTED_IBAN]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_SSN]", cleaned)
    cleaned = _GCC_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _LOCAL_GCC_MOBILE_RE.sub(r"\1\2[REDACTED_PHONE]", cleaned)
    if redact_unlabelled_local_phones:
        cleaned = _UNLABELLED_GCC_LOCAL_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(_redact_card_match, cleaned)
    cleaned = _US_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    if len(cleaned) > max_len:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
        cleaned = f"{cleaned[:max_len]}...[truncated;sha256={digest}]"
    return cleaned


def redact_payload(obj: Any, *, redact_unlabelled_local_phones: bool = False) -> Any:
    """Recursively redact sensitive keys and PII strings in structured audit metadata."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return redact_string(obj, redact_unlabelled_local_phones=redact_unlabelled_local_phones)
    if isinstance(obj, dict):
        redacted: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                redacted[key_str] = "[REDACTED_SECRET]"
            else:
                redacted[key_str] = redact_payload(
                    v, redact_unlabelled_local_phones=redact_unlabelled_local_phones
                )
        return redacted
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [
            redact_payload(item, redact_unlabelled_local_phones=redact_unlabelled_local_phones)
            for item in obj
        ]
    return redact_string(str(obj), redact_unlabelled_local_phones=redact_unlabelled_local_phones)


def _compute_entry_hash(prev_hash: str, fields: dict[str, Any]) -> str:
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


def _record_signing_payload(audit_id: str, timestamp: str, entry_hash: str) -> bytes:
    """Canonical payload signed by an external KMS/HSM for every audit record."""
    return f"corbel.audit.record.v1|{audit_id}|{timestamp}|{entry_hash}".encode("utf-8")


@contextmanager
def _file_lock(lock_path: Path):
    """Cross-process advisory file lock for monotonic anchor updates."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as fh:
        if os.name == "posix":
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        else:
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


@dataclass(frozen=True, slots=True)
class SignedAnchor:
    """Tamper-evident checkpoint containing seq + entry_hash + timestamp + signature."""

    seq: int
    entry_hash: str
    timestamp: str
    key_id: str | None = None
    algorithm: str | None = None
    signature: str | None = None

    def canonical_payload(self) -> bytes:
        return (
            f"corbel.audit.anchor.v1|{self.seq}|{self.entry_hash}|"
            f"{self.timestamp}|{self.key_id or ''}"
        ).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "entry_hash": self.entry_hash,
            "timestamp": self.timestamp,
        }
        if self.key_id is not None:
            out["key_id"] = self.key_id
        if self.algorithm is not None:
            out["algorithm"] = self.algorithm
        if self.signature is not None:
            out["signature"] = self.signature
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignedAnchor:
        seq = int(data["seq"])
        entry_hash = str(data["entry_hash"])
        if seq < 1 or len(entry_hash) != 64:
            raise ValueError("Invalid anchor seq or entry_hash")
        return cls(
            seq=seq,
            entry_hash=entry_hash,
            timestamp=str(data.get("timestamp") or ""),
            key_id=str(data["key_id"]) if data.get("key_id") is not None else None,
            algorithm=str(data["algorithm"]) if data.get("algorithm") is not None else None,
            signature=str(data["signature"]) if data.get("signature") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class AuditRecord:
    seq: int
    audit_id: str
    timestamp: str
    tenant_id: str | None
    thread_id: str | None
    actor_user_id: str | None
    approver_user_id: str | None
    event_type: str
    tool_name: str | None
    decision: str
    reason: str
    metadata: dict[str, Any]
    prev_hash: str
    entry_hash: str
    signature: str | None = None
    signer_key_id: str | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "audit_id": self.audit_id,
            "timestamp": self.timestamp,
            "tenant_id": self.tenant_id,
            "thread_id": self.thread_id,
            "actor_user_id": self.actor_user_id,
            "approver_user_id": self.approver_user_id,
            "event_type": self.event_type,
            "tool_name": self.tool_name,
            "decision": self.decision,
            "reason": self.reason,
            "metadata": self.metadata,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "signature": self.signature,
            "signer_key_id": self.signer_key_id,
        }


@runtime_checkable
class ExternalSignerProtocol(Protocol):
    """Opaque external signer interface (KMS, HSM, TPM, or dedicated signing service).

    Private key material MUST stay outside the Corbel application process/DB.
    """

    @property
    def key_id(self) -> str: ...

    @property
    def algorithm(self) -> str: ...

    def sign(self, payload: bytes) -> str: ...

    def verify(self, payload: bytes, signature: str) -> bool: ...


@runtime_checkable
class RemoteAuditServiceProtocol(Protocol):
    """Remote append-only audit service that enforces monotonic sequence and immutability."""

    def append(self, record: AuditRecord) -> dict[str, Any] | None: ...

    def latest_checkpoint(self) -> SignedAnchor | tuple[int, str] | None: ...


@runtime_checkable
class CheckpointPublisherProtocol(Protocol):
    """External WORM / object-lock / transparency-log publisher for signed checkpoints."""

    def publish(self, anchor: SignedAnchor) -> None: ...

    def latest(self) -> SignedAnchor | None: ...


class HttpKmsSigner:
    """Delegates signing/verification over HTTPS to an external KMS/HSM signing service.

    No private key is ever loaded into Corbel process memory or stored in the DB.
    """

    def __init__(
        self,
        *,
        endpoint_url: str,
        key_id: str,
        algorithm: str = "ECDSA_SHA256",
        auth_token_provider: Callable[[], str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        if not endpoint_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ValueError("HttpKmsSigner endpoint_url must use https:// (or localhost for dev)")
        self._endpoint_url = endpoint_url.rstrip("/")
        self._key_id = key_id
        self._algorithm = algorithm
        self._auth_token_provider = auth_token_provider
        self._timeout = float(timeout_seconds)

    @property
    def key_id(self) -> str:
        return self._key_id

    @property
    def algorithm(self) -> str:
        return self._algorithm

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._auth_token_provider is not None:
            headers["Authorization"] = f"Bearer {self._auth_token_provider()}"
        return headers

    def sign(self, payload: bytes) -> str:
        import httpx

        resp = httpx.post(
            f"{self._endpoint_url}/sign",
            json={
                "key_id": self._key_id,
                "algorithm": self._algorithm,
                "payload_b64": base64.b64encode(payload).decode("ascii"),
            },
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        sig = resp.json().get("signature")
        if not isinstance(sig, str) or not sig.strip():
            raise RuntimeError("External KMS signer returned an empty signature")
        return sig

    def verify(self, payload: bytes, signature: str) -> bool:
        import httpx

        resp = httpx.post(
            f"{self._endpoint_url}/verify",
            json={
                "key_id": self._key_id,
                "algorithm": self._algorithm,
                "payload_b64": base64.b64encode(payload).decode("ascii"),
                "signature": signature,
            },
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return bool(resp.json().get("valid", False))


class HttpRemoteAuditService:
    """Immediate HTTP forwarder to a remote append-only audit service."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        auth_token_provider: Callable[[], str] | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        if not endpoint_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ValueError(
                "HttpRemoteAuditService endpoint_url must use https:// (or localhost for dev)"
            )
        self._endpoint_url = endpoint_url.rstrip("/")
        self._auth_token_provider = auth_token_provider
        self._timeout = float(timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._auth_token_provider is not None:
            headers["Authorization"] = f"Bearer {self._auth_token_provider()}"
        return headers

    def append(self, record: AuditRecord) -> dict[str, Any] | None:
        import httpx

        resp = httpx.post(
            f"{self._endpoint_url}/v1/audit/append",
            json=record.to_wire_dict(),
            headers=self._headers(),
            timeout=self._timeout,
        )
        resp.raise_for_status()
        return resp.json() if resp.content else None

    def latest_checkpoint(self) -> SignedAnchor | None:
        import httpx

        resp = httpx.get(
            f"{self._endpoint_url}/v1/audit/checkpoint",
            headers=self._headers(),
            timeout=self._timeout,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        return SignedAnchor.from_dict(data) if data else None


class WormFileCheckpointPublisher:
    """Write-once (O_CREAT | O_EXCL) checkpoint publisher for WORM mounts / object-lock mirrors."""

    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def publish(self, anchor: SignedAnchor) -> None:
        target = self._dir / f"checkpoint_{anchor.seq:012d}.json"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        payload = json.dumps(anchor.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        try:
            fd = os.open(str(target), flags, 0o444)
        except FileExistsError as exc:
            raise RuntimeError(
                f"WORM violation: checkpoint for seq={anchor.seq} already exists at {target}"
            ) from exc
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)

    def latest(self) -> SignedAnchor | None:
        files = sorted(self._dir.glob("checkpoint_*.json"))
        if not files:
            return None
        data = json.loads(files[-1].read_text(encoding="utf-8"))
        return SignedAnchor.from_dict(data)


AnchorSink = Callable[[int, str], None]
RedactorFn = Callable[[Any], Any]


def _normalize_external_checkpoint(
    raw: SignedAnchor | tuple[int, str] | None,
) -> SignedAnchor | None:
    if raw is None:
        return None
    if isinstance(raw, SignedAnchor):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        return SignedAnchor(seq=int(raw[0]), entry_hash=str(raw[1]), timestamp="")
    raise TypeError(f"Unsupported external checkpoint type: {type(raw).__name__}")


def reconcile_audit_heights(
    *,
    local_max_seq: int,
    local_hash_lookup: Callable[[int], str | None],
    external_checkpoints: dict[str, SignedAnchor | tuple[int, str] | None],
    signer: ExternalSignerProtocol | None = None,
    max_allowed_lag: int = 0,
) -> dict[str, Any]:
    """Independent height & hash comparator for out-of-band monitoring and verification.

    Compares local sequence height and entry hashes against all external checkpoints
    (remote append-only ledger, WORM storage, transparency log, local signed anchor).
    Detects DB rollbacks, full DB rewrites, signature forgery, and replication drift.
    """
    mismatches: list[str] = []
    sources: dict[str, dict[str, Any]] = {}

    for source_name, raw_cp in external_checkpoints.items():
        cp = _normalize_external_checkpoint(raw_cp)
        if cp is None:
            sources[source_name] = {"present": False}
            continue

        sig_valid: bool | None = None
        if signer is not None:
            if not cp.signature:
                sig_valid = False
                mismatches.append(f"{source_name}: missing signature on checkpoint seq={cp.seq}")
            else:
                sig_valid = bool(signer.verify(cp.canonical_payload(), cp.signature))
                if not sig_valid:
                    mismatches.append(f"{source_name}: invalid signature on checkpoint seq={cp.seq}")

        if local_max_seq < cp.seq:
            mismatches.append(
                f"{source_name}: local DB truncated/rolled back (local_max_seq={local_max_seq} < external_seq={cp.seq})"
            )
            local_hash = None
        else:
            local_hash = local_hash_lookup(cp.seq)
            if local_hash != cp.entry_hash:
                mismatches.append(
                    f"{source_name}: hash mismatch at seq={cp.seq} (possible full DB rewrite)"
                )

        lag = local_max_seq - cp.seq
        if max_allowed_lag >= 0 and lag > max_allowed_lag:
            mismatches.append(
                f"{source_name}: external checkpoint lag ({lag}) exceeds max_allowed_lag ({max_allowed_lag})"
            )

        sources[source_name] = {
            "present": True,
            "external_seq": cp.seq,
            "external_hash": cp.entry_hash,
            "timestamp": cp.timestamp,
            "key_id": cp.key_id,
            "signature_valid": sig_valid,
            "local_hash_matches": (local_hash == cp.entry_hash),
            "height_lag": lag,
        }

    return {
        "consistent": len(mismatches) == 0,
        "local_max_seq": local_max_seq,
        "sources": sources,
        "mismatches": mismatches,
    }


class AuditStore:
    """Append-only, hash-chained SQLite audit log with external signing & attestation hooks."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        anchor_path: Path | str | None = None,
        anchor_sink: AnchorSink | None = None,
        signer: ExternalSignerProtocol | None = None,
        remote_audit_service: RemoteAuditServiceProtocol | None = None,
        checkpoint_publisher: CheckpointPublisherProtocol | None = None,
        checkpoint_interval_records: int = 1,
        checkpoint_interval_seconds: float = 0.0,
        fail_closed_on_remote_error: bool = True,
        redactor: RedactorFn | None = None,
        full_verify_interval_seconds: float = 60.0,
        escalate_on_external_write: bool = True,
        redact_unlabelled_local_phones: bool = False,
    ) -> None:
        if signer is not None and not isinstance(signer, ExternalSignerProtocol):
            raise TypeError(
                "signer must implement ExternalSignerProtocol (never pass raw private keys into AuditStore)"
            )
        if remote_audit_service is not None and not isinstance(
            remote_audit_service, RemoteAuditServiceProtocol
        ):
            raise TypeError("remote_audit_service must implement RemoteAuditServiceProtocol")
        if checkpoint_publisher is not None and not isinstance(
            checkpoint_publisher, CheckpointPublisherProtocol
        ):
            raise TypeError("checkpoint_publisher must implement CheckpointPublisherProtocol")

        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._anchor_path = Path(anchor_path) if anchor_path else None
        self._anchor_sink = anchor_sink
        self._signer = signer
        self._remote_audit_service = remote_audit_service
        self._checkpoint_publisher = checkpoint_publisher
        self._checkpoint_interval_records = max(1, int(checkpoint_interval_records))
        self._checkpoint_interval_seconds = max(0.0, float(checkpoint_interval_seconds))
        self._fail_closed_on_remote_error = bool(fail_closed_on_remote_error)
        self._last_checkpoint_published_at: float = 0.0
        self._last_checkpoint_published_seq: int = 0

        self._redact_unlabelled_local_phones = bool(redact_unlabelled_local_phones)
        self._redactor = redactor or (
            lambda obj: redact_payload(
                obj, redact_unlabelled_local_phones=self._redact_unlabelled_local_phones
            )
        )
        self._full_verify_interval_seconds = max(0.0, float(full_verify_interval_seconds))
        self._escalate_on_external_write = bool(escalate_on_external_write)
        self._lock = threading.Lock()
        self._verify_lock = threading.Lock()
        self._verified_seq: int = 0
        self._verified_hash: str = GENESIS_HASH
        self._last_full_verify_at: float = 0.0
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=15.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._last_data_version: int = self._read_data_version()

    def _read_data_version(self) -> int:
        row = self._conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    def _connect(self) -> sqlite3.Connection:
        return self._conn

    def _connect_readonly(self) -> sqlite3.Connection:
        uri = f"{self._db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._conn
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        audit_id TEXT UNIQUE NOT NULL,
                        timestamp TEXT NOT NULL,
                        tenant_id TEXT,
                        thread_id TEXT,
                        actor_user_id TEXT,
                        approver_user_id TEXT,
                        event_type TEXT NOT NULL,
                        tool_name TEXT,
                        decision TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        signature TEXT,
                        signer_key_id TEXT
                    )
                    """
                )
                # Safe online migration for pre-v16.2 SQLite audit databases
                existing_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()
                }
                if "signature" not in existing_cols:
                    conn.execute("ALTER TABLE audit_logs ADD COLUMN signature TEXT")
                if "signer_key_id" not in existing_cols:
                    conn.execute("ALTER TABLE audit_logs ADD COLUMN signer_key_id TEXT")

                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_audit_tenant_seq
                    ON audit_logs (tenant_id, seq DESC)
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_update
                    BEFORE UPDATE ON audit_logs
                    BEGIN
                        SELECT RAISE(ABORT, 'audit_logs is append-only: UPDATE is forbidden');
                    END;
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS trg_audit_logs_no_delete
                    BEFORE DELETE ON audit_logs
                    BEGIN
                        SELECT RAISE(ABORT, 'audit_logs is append-only: DELETE is forbidden');
                    END;
                    """
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _build_signed_anchor(self, seq: int, entry_hash: str, timestamp: str) -> SignedAnchor:
        if self._signer is None:
            return SignedAnchor(seq=seq, entry_hash=entry_hash, timestamp=timestamp)
        unsigned = SignedAnchor(
            seq=seq,
            entry_hash=entry_hash,
            timestamp=timestamp,
            key_id=self._signer.key_id,
            algorithm=self._signer.algorithm,
        )
        sig = self._signer.sign(unsigned.canonical_payload())
        return SignedAnchor(
            seq=seq,
            entry_hash=entry_hash,
            timestamp=timestamp,
            key_id=self._signer.key_id,
            algorithm=self._signer.algorithm,
            signature=sig,
        )

    def _should_publish_external_checkpoint(self, seq: int) -> bool:
        if self._checkpoint_publisher is None:
            return False
        if self._last_checkpoint_published_seq == 0:
            return True
        if (seq - self._last_checkpoint_published_seq) >= self._checkpoint_interval_records:
            return True
        if (
            self._checkpoint_interval_seconds > 0
            and (time.monotonic() - self._last_checkpoint_published_at)
            >= self._checkpoint_interval_seconds
        ):
            return True
        return False

    def _publish_anchor(
        self, seq: int, entry_hash: str, timestamp: str | None = None
    ) -> SignedAnchor:
        """Monotonically advance local signed anchor and publish external WORM checkpoint."""
        effective_ts = timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat()
        signed_anchor = self._build_signed_anchor(seq, entry_hash, effective_ts)

        if self._anchor_path is not None:
            lock_path = self._anchor_path.with_suffix(f"{self._anchor_path.suffix}.lock")
            with _file_lock(lock_path):
                current = self.read_anchor()
                if current is not None and current[0] < 0:
                    logger.critical(
                        "audit.corrupt_anchor path=%s seq=%s: refusing to advance past corrupt anchor.",
                        self._anchor_path,
                        seq,
                    )
                elif current is None or current[0] < seq:
                    tmp_path = self._anchor_path.with_name(
                        f".{self._anchor_path.name}.{uuid.uuid4().hex}.tmp"
                    )
                    tmp_path.write_text(
                        json.dumps(signed_anchor.to_dict(), sort_keys=True),
                        encoding="utf-8",
                    )
                    os.replace(tmp_path, self._anchor_path)

        if self._should_publish_external_checkpoint(seq):
            try:
                assert self._checkpoint_publisher is not None
                self._checkpoint_publisher.publish(signed_anchor)
                self._last_checkpoint_published_seq = seq
                self._last_checkpoint_published_at = time.monotonic()
            except Exception:
                logger.critical(
                    "audit.checkpoint_publish_failed seq=%s", seq, exc_info=True
                )
                if self._fail_closed_on_remote_error:
                    raise

        if self._anchor_sink is not None:
            self._anchor_sink(seq, entry_hash)

        return signed_anchor

    def read_signed_anchor(self) -> SignedAnchor | None:
        """Read full signed external anchor. Returns None if absent; raises ValueError if corrupt."""
        if self._anchor_path is None or not self._anchor_path.exists():
            return None
        try:
            data = json.loads(self._anchor_path.read_text(encoding="utf-8"))
            return SignedAnchor.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt audit anchor at {self._anchor_path}") from exc

    def read_anchor(self) -> tuple[int, str] | None:
        """Read external anchor (seq, entry_hash). Returns (-1, '') if anchor file is corrupt."""
        if self._anchor_path is None or not self._anchor_path.exists():
            return None
        try:
            signed = self.read_signed_anchor()
            if signed is None:
                return None
            return (signed.seq, signed.entry_hash)
        except ValueError:
            return (-1, "")

    def record(
        self,
        *,
        event_type: str,
        decision: str,
        reason: str,
        tenant_id: str | None = None,
        thread_id: str | None = None,
        actor_user_id: str | None = None,
        approver_user_id: str | None = None,
        tool_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditRecord:
        audit_id = uuid.uuid4().hex
        timestamp = datetime.now(timezone.utc).isoformat()
        safe_reason = redact_string(
            reason,
            max_len=512,
            redact_unlabelled_local_phones=self._redact_unlabelled_local_phones,
        )
        safe_meta = self._redactor(metadata or {})
        meta_json = json.dumps(safe_meta, sort_keys=True, separators=(",", ":"), default=str)

        with self._lock:
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                last = conn.execute(
                    "SELECT entry_hash FROM audit_logs ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = last["entry_hash"] if last else GENESIS_HASH

                hash_fields = {
                    "audit_id": audit_id,
                    "timestamp": timestamp,
                    "tenant_id": tenant_id,
                    "thread_id": thread_id,
                    "actor_user_id": actor_user_id,
                    "approver_user_id": approver_user_id,
                    "event_type": event_type,
                    "tool_name": tool_name,
                    "decision": decision,
                    "reason": safe_reason,
                    "metadata_json": meta_json,
                }
                entry_hash = _compute_entry_hash(prev_hash, hash_fields)

                signature: str | None = None
                signer_key_id: str | None = None
                if self._signer is not None:
                    signature = self._signer.sign(
                        _record_signing_payload(audit_id, timestamp, entry_hash)
                    )
                    signer_key_id = self._signer.key_id

                cursor = conn.execute(
                    """
                    INSERT INTO audit_logs (
                        audit_id, timestamp, tenant_id, thread_id,
                        actor_user_id, approver_user_id, event_type,
                        tool_name, decision, reason, metadata_json,
                        prev_hash, entry_hash, signature, signer_key_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        audit_id,
                        timestamp,
                        tenant_id,
                        thread_id,
                        actor_user_id,
                        approver_user_id,
                        event_type,
                        tool_name,
                        decision,
                        safe_reason,
                        meta_json,
                        prev_hash,
                        entry_hash,
                        signature,
                        signer_key_id,
                    ),
                )
                seq = int(cursor.lastrowid)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        rec = AuditRecord(
            seq=seq,
            audit_id=audit_id,
            timestamp=timestamp,
            tenant_id=tenant_id,
            thread_id=thread_id,
            actor_user_id=actor_user_id,
            approver_user_id=approver_user_id,
            event_type=event_type,
            tool_name=tool_name,
            decision=decision,
            reason=safe_reason,
            metadata=safe_meta,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            signature=signature,
            signer_key_id=signer_key_id,
        )

        # Immediately forward every record to the remote append-only audit service
        # so a full local DB rewrite or truncation is detectable immediately.
        if self._remote_audit_service is not None:
            try:
                self._remote_audit_service.append(rec)
            except Exception:
                logger.critical(
                    "audit.remote_append_failed seq=%s audit_id=%s",
                    seq,
                    audit_id,
                    exc_info=True,
                )
                if self._fail_closed_on_remote_error:
                    raise

        self._publish_anchor(seq, entry_hash, timestamp)
        return rec

    def compare_external_state(self, *, max_allowed_lag: int = 0) -> dict[str, Any]:
        """Compare local SQLite sequence height & hashes against external checkpoints."""
        ro_conn = self._connect_readonly()
        try:
            row = ro_conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM audit_logs"
            ).fetchone()
            local_max_seq = int(row["max_seq"]) if row else 0

            def _lookup(seq: int) -> str | None:
                r = ro_conn.execute(
                    "SELECT entry_hash FROM audit_logs WHERE seq = ?", (seq,)
                ).fetchone()
                return str(r["entry_hash"]) if r else None

            external_cps: dict[str, SignedAnchor | tuple[int, str] | None] = {}
            if self._anchor_path is not None and self._anchor_path.exists():
                try:
                    external_cps["local_anchor"] = self.read_signed_anchor()
                except ValueError:
                    return {
                        "consistent": False,
                        "local_max_seq": local_max_seq,
                        "sources": {"local_anchor": {"present": True, "corrupt": True}},
                        "mismatches": ["local_anchor: corrupt anchor file"],
                    }
            if self._remote_audit_service is not None:
                external_cps["remote_audit_service"] = (
                    self._remote_audit_service.latest_checkpoint()
                )
            if self._checkpoint_publisher is not None:
                external_cps["checkpoint_publisher"] = self._checkpoint_publisher.latest()

            return reconcile_audit_heights(
                local_max_seq=local_max_seq,
                local_hash_lookup=_lookup,
                external_checkpoints=external_cps,
                signer=self._signer,
                max_allowed_lag=max_allowed_lag,
            )
        finally:
            ro_conn.close()

    def verify_chain(
        self,
        *,
        expected_anchor: tuple[int, str] | None = None,
        full: bool = False,
    ) -> bool:
        """Verify hash-chain, signatures, and external anchors."""
        report = self.verify_chain_report(expected_anchor=expected_anchor, full=full)
        return bool(report["chain_valid"])

    def verify_chain_report(
        self,
        *,
        expected_anchor: tuple[int, str] | None = None,
        full: bool = False,
    ) -> dict[str, Any]:
        """Verify hash-chain, external signatures, and external checkpoints on a read-only connection."""
        with self._verify_lock:
            with self._lock:
                cur_dv = self._read_data_version()
                external_write_detected = cur_dv != self._last_data_version
                self._last_data_version = cur_dv

            stale_full = (
                self._full_verify_interval_seconds > 0
                and (time.monotonic() - self._last_full_verify_at)
                >= self._full_verify_interval_seconds
            )
            must_full = (
                full
                or self._verified_seq == 0
                or (self._escalate_on_external_write and external_write_detected)
                or stale_full
            )

            ro_conn = self._connect_readonly()
            try:
                total_row = ro_conn.execute(
                    "SELECT COUNT(*) AS cnt, COALESCE(MAX(seq), 0) AS max_seq FROM audit_logs"
                ).fetchone()
                total_rows = int(total_row["cnt"])
                max_seq = int(total_row["max_seq"])

                if must_full:
                    self._verified_seq = 0
                    self._verified_hash = GENESIS_HASH
                    mode = "full"
                    verified_from = 1 if total_rows > 0 else 0
                    rows = ro_conn.execute("SELECT * FROM audit_logs ORDER BY seq ASC").fetchall()
                    expected_prev = GENESIS_HASH
                else:
                    wm = ro_conn.execute(
                        "SELECT entry_hash FROM audit_logs WHERE seq = ?",
                        (self._verified_seq,),
                    ).fetchone()
                    if wm is None or wm["entry_hash"] != self._verified_hash:
                        self._verified_seq = 0
                        self._verified_hash = GENESIS_HASH
                        mode = "full"
                        verified_from = 1 if total_rows > 0 else 0
                        rows = ro_conn.execute(
                            "SELECT * FROM audit_logs ORDER BY seq ASC"
                        ).fetchall()
                        expected_prev = GENESIS_HASH
                    else:
                        mode = "incremental"
                        verified_from = self._verified_seq + 1
                        rows = ro_conn.execute(
                            "SELECT * FROM audit_logs WHERE seq > ? ORDER BY seq ASC",
                            (self._verified_seq,),
                        ).fetchall()
                        expected_prev = self._verified_hash

                for row in rows:
                    if row["prev_hash"] != expected_prev:
                        return {
                            "chain_valid": False,
                            "verification_mode": mode,
                            "external_write_detected": external_write_detected,
                            "verified_from_seq": verified_from,
                            "verified_to_seq": int(row["seq"]) - 1,
                            "total_rows": total_rows,
                        }
                    fields = {
                        "audit_id": row["audit_id"],
                        "timestamp": row["timestamp"],
                        "tenant_id": row["tenant_id"],
                        "thread_id": row["thread_id"],
                        "actor_user_id": row["actor_user_id"],
                        "approver_user_id": row["approver_user_id"],
                        "event_type": row["event_type"],
                        "tool_name": row["tool_name"],
                        "decision": row["decision"],
                        "reason": row["reason"],
                        "metadata_json": row["metadata_json"],
                    }
                    computed = _compute_entry_hash(expected_prev, fields)
                    if computed != row["entry_hash"]:
                        return {
                            "chain_valid": False,
                            "verification_mode": mode,
                            "external_write_detected": external_write_detected,
                            "verified_from_seq": verified_from,
                            "verified_to_seq": int(row["seq"]) - 1,
                            "total_rows": total_rows,
                        }
                    if self._signer is not None:
                        sig = row["signature"]
                        if not sig or not self._signer.verify(
                            _record_signing_payload(
                                row["audit_id"], row["timestamp"], row["entry_hash"]
                            ),
                            sig,
                        ):
                            return {
                                "chain_valid": False,
                                "verification_mode": mode,
                                "external_write_detected": external_write_detected,
                                "verified_from_seq": verified_from,
                                "verified_to_seq": int(row["seq"]) - 1,
                                "total_rows": total_rows,
                                "signature_valid": False,
                            }
                    expected_prev = computed
                    self._verified_seq = int(row["seq"])
                    self._verified_hash = computed

                if mode == "full":
                    self._last_full_verify_at = time.monotonic()

                anchor = expected_anchor if expected_anchor is not None else self.read_anchor()
                if anchor is not None:
                    anchor_seq, anchor_hash = anchor
                    if anchor_seq < 1 or not anchor_hash:
                        return {
                            "chain_valid": False,
                            "verification_mode": mode,
                            "external_write_detected": external_write_detected,
                            "verified_from_seq": verified_from,
                            "verified_to_seq": self._verified_seq,
                            "total_rows": total_rows,
                        }
                    row = ro_conn.execute(
                        "SELECT entry_hash FROM audit_logs WHERE seq = ?",
                        (anchor_seq,),
                    ).fetchone()
                    if row is None or row["entry_hash"] != anchor_hash:
                        return {
                            "chain_valid": False,
                            "verification_mode": mode,
                            "external_write_detected": external_write_detected,
                            "verified_from_seq": verified_from,
                            "verified_to_seq": self._verified_seq,
                            "total_rows": total_rows,
                        }
                    if expected_anchor is None and self._signer is not None:
                        try:
                            signed_anchor = self.read_signed_anchor()
                        except ValueError:
                            signed_anchor = None
                        if (
                            signed_anchor is None
                            or not signed_anchor.signature
                            or not self._signer.verify(
                                signed_anchor.canonical_payload(), signed_anchor.signature
                            )
                        ):
                            return {
                                "chain_valid": False,
                                "verification_mode": mode,
                                "external_write_detected": external_write_detected,
                                "verified_from_seq": verified_from,
                                "verified_to_seq": self._verified_seq,
                                "total_rows": total_rows,
                                "anchor_signature_valid": False,
                            }

                # Check external remote audit service & WORM checkpoint publisher heights
                if self._remote_audit_service is not None or self._checkpoint_publisher is not None:
                    ext_report = self.compare_external_state(
                        max_allowed_lag=max(0, self._checkpoint_interval_records - 1)
                    )
                    if not ext_report["consistent"]:
                        return {
                            "chain_valid": False,
                            "verification_mode": mode,
                            "external_write_detected": external_write_detected,
                            "verified_from_seq": verified_from,
                            "verified_to_seq": self._verified_seq,
                            "total_rows": total_rows,
                            "external_reconciliation": ext_report,
                        }
            finally:
                ro_conn.close()

        return {
            "chain_valid": True,
            "verification_mode": mode,
            "external_write_detected": external_write_detected,
            "verified_from_seq": verified_from if rows else self._verified_seq,
            "verified_to_seq": max_seq,
            "total_rows": total_rows,
        }

    def list_for_tenant(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent audit events strictly scoped to a single tenant (read-only connection)."""
        ro_conn = self._connect_readonly()
        try:
            rows = ro_conn.execute(
                """
                SELECT * FROM audit_logs
                WHERE tenant_id = ?
                ORDER BY seq DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()
        finally:
            ro_conn.close()
        return [
            {
                "seq": r["seq"],
                "audit_id": r["audit_id"],
                "timestamp": r["timestamp"],
                "tenant_id": r["tenant_id"],
                "thread_id": r["thread_id"],
                "actor_user_id": r["actor_user_id"],
                "approver_user_id": r["approver_user_id"],
                "event_type": r["event_type"],
                "tool_name": r["tool_name"],
                "decision": r["decision"],
                "reason": r["reason"],
                "metadata": json.loads(r["metadata_json"]),
                "entry_hash": r["entry_hash"],
                "signature": r["signature"],
                "signer_key_id": r["signer_key_id"],
            }
            for r in rows
        ]
