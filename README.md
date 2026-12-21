# Corbel Runtime (v15)

A governed, multi-tenant AI execution harness built with FastAPI, LangGraph, DeepAgents (`0.7.44`), and MCP.

## Implemented Security & Governance Controls

| Control | Implementation |
| :--- | :--- |
| **Verified Identity & IdP Claims (`core/auth.py`)** | `Authorization: Bearer <JWT>` validated for signature, `iss`, `aud`, and `exp` (`PyJWT`). Supports **RS256 via OIDC JWKS (`CORBEL_JWKS_URL`) or PEM public key** and HS256 (min 32-char high-entropy secret, placeholder rejection). Uses explicit configurable trusted claims (`CORBEL_JWT_TENANT_CLAIM`, e.g. `tid` for Entra ID, and `CORBEL_JWT_SCOPES_CLAIM`, e.g. `scp`/`roles`/`scopes`)—never merging untrusted claims unconditionally. `401` responses are generic. |
| **Least-Privilege Filesystem Sandbox (`core/engine.py`)** | Main agent allows reads on `/docs/**` and `/work/**` and writes **only** on `/work/**` (denying reads/writes on `/**`). The `fact-verifier` sub-agent is strictly read-only. |
| **Cross-Worker Locking, Atomic HITL & Tenant Approvals Inbox (`core/state_store.py`, `core/runtime.py`)** | Cross-worker SQLite lease locks (`thread_locks`) prevent concurrent `/chat` interleaving across workers. Pending approvals persist with TTL (`300s`) and resuming leases (`120s`). Approvers can list all tenant-wide pending actions via `GET /approvals/pending` or per-thread via `GET /threads/{thread_id}/pending`, and abort stuck/expired/failed threads via `POST /threads/{thread_id}/abort`. |
| **Durable Tenant-Isolated MCP (`core/state_store.py`, `core/mcp_policy.py`, `api/app.py`)** | `POST /mcp/connect` requires `mcp:admin`, connects only allowlisted servers, persists `(tenant_id, server_id)` in SQLite, and automatically rehydrates tenant MCP tools on restart or across workers. Subprocesses receive a minimal secret-free environment. |
| **Per-Tenant Request & Input-Size Quotas (`core/state_store.py`, `api/app.py`)** | Enforces per-tenant requests-per-minute (`CORBEL_TENANT_MAX_RPM`) and daily input-character quotas (`CORBEL_TENANT_DAILY_CHAR_BUDGET`) on both `/chat` and `/resume` (charged only after busy/pending 409 checks, with automatic pruning of expired usage windows). |
| **Fail-Closed RBAC & Normalized Argument-Bound Grants (`core/security.py`)** | `ToolRegistry` normalizes numeric types (`250 == 250.0`), handles `tenant_arg` injection alongside `require_approval=True`, and emits pre-execution (`ALLOWED`/`DENIED_*`) and post-execution (`EXECUTED_OK`/`EXECUTED_ERROR`) audit events. |
| **Hash-Anchored, Monotonic, Redacted Audit Log (`core/audit.py`)** | Multi-worker safe (`BEGIN IMMEDIATE`) SQLite audit ledger with `BEFORE UPDATE`/`BEFORE DELETE` triggers, external-write-aware `PRAGMA data_version` + periodic full `verify_chain_report()`, monotonic file-locked external hash anchoring, and best-effort US + GCC PII redaction plus a pluggable `redactor` hook. |
| **Upload Overwrite Protection & Integrity (`api/app.py`)** | Pure ASGI `UploadSizeLimitMiddleware` rejects oversized bodies before Starlette spools them; uploads use atomic `open(..., 'xb')` (`409 Conflict` on race/duplicate unless `overwrite=true`, which uses temp-file + `os.replace`) and record `sha256` (and `previous_sha256` on overwrite) in the audit log. |
| **XSS-Safe Workspace UI (`web/index.html`)** | All dynamic values are rendered via DOM nodes and `textContent`—never `innerHTML`. Integrates `/threads/{thread_id}/pending` and the tenant-wide `/approvals/pending` inbox. |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
python -m api  # or: uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

## Running the Governance & API Contract Tests

```bash
pytest -v
```
