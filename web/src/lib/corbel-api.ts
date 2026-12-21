import type {
  AuditResponse,
  ChunkerStrategy,
  IngestSummary,
  JwtClaims,
  MemoryItem,
  MemoryNamespace,
  PendingAction,
  RagQueryResponse,
  SkillItem,
  TenantApprovalItem,
} from "./corbel-types";

const API_BASE = (
  process.env.NEXT_PUBLIC_CORBEL_API_URL || "/api/corbel"
).replace(/\/+$/, "");

export class CorbelApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

export function decodeJwtPayload(token: string): JwtClaims | null {
  try {
    const parts = String(token || "").split(".");
    if (parts.length < 2) return null;
    let b64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    while (b64.length % 4) b64 += "=";
    const json =
      typeof window !== "undefined"
        ? window.atob(b64)
        : Buffer.from(b64, "base64").toString("utf-8");
    return JSON.parse(json) as JwtClaims;
  } catch {
    return null;
  }
}

function buildHeaders(
  token: string,
  tenantId?: string,
  extra: Record<string, string> = {}
): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  if (tenantId) {
    headers["X-Corbel-Tenant-Id"] = tenantId;
  }
  return headers;
}

async function parseResponse<T>(res: Response): Promise<T> {
  const text = await res.text();
  let data: unknown = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const detail =
      typeof data === "object" &&
      data !== null &&
      "detail" in data &&
      typeof (data as { detail: unknown }).detail === "string"
        ? (data as { detail: string }).detail
        : `Request failed with status ${res.status}`;
    throw new CorbelApiError(res.status, detail);
  }
  return data as T;
}

export async function getHealth(): Promise<{ status: string; version: string }> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  return parseResponse(res);
}

export async function mintDevToken(payload: {
  tenant_id: string;
  user_id: string;
  scopes: string[];
}): Promise<{ access_token: string; token_type: string }> {
  const res = await fetch(`${API_BASE}/auth/dev-token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function createThread(
  token: string,
  tenantId?: string,
  threadId?: string
): Promise<{ thread_id: string; tenant_id: string; owner: string }> {
  const res = await fetch(`${API_BASE}/threads`, {
    method: "POST",
    headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
    body: JSON.stringify(threadId ? { thread_id: threadId } : {}),
  });
  return parseResponse(res);
}

export async function deleteThread(
  token: string,
  tenantId: string | undefined,
  threadId: string
): Promise<void> {
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}`,
    {
      method: "DELETE",
      headers: buildHeaders(token, tenantId),
    }
  );
  if (!res.ok && res.status !== 404 && res.status !== 405) {
    await parseResponse(res);
  }
}

export async function sendChat(
  token: string,
  tenantId: string | undefined,
  threadId: string,
  payload: { message: string; pinned_skill?: string | null }
): Promise<{
  thread_id: string;
  status: string;
  reply: string;
  pending_actions: PendingAction[];
}> {
  const body: Record<string, unknown> = { message: payload.message };
  if (payload.pinned_skill) {
    body.pinned_skill = payload.pinned_skill;
  }
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/chat`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
      body: JSON.stringify(body),
    }
  );
  return parseResponse(res);
}

export async function streamChat(
  token: string,
  tenantId: string | undefined,
  threadId: string,
  payload: { message: string; pinned_skill?: string | null },
  callbacks: {
    onDelta: (delta: string) => void;
  }
): Promise<{
  thread_id: string;
  status: string;
  reply: string;
  pending_actions: PendingAction[];
}> {
  const body: Record<string, unknown> = { message: payload.message };
  if (payload.pinned_skill) {
    body.pinned_skill = payload.pinned_skill;
  }
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/chat/stream`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId, {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      }),
      body: JSON.stringify(body),
    }
  );
  if (!res.ok) {
    return parseResponse(res);
  }
  if (!res.body) {
    return sendChat(token, tenantId, threadId, payload);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let accumulated = "";
  let finalOutcome: {
    thread_id: string;
    status: string;
    reply: string;
    pending_actions: PendingAction[];
  } | null = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame
        .split("\n")
        .find((l) => l.startsWith("data: "));
      if (!line) continue;
      const raw = line.slice(6).trim();
      if (!raw) continue;
      const evt = JSON.parse(raw) as {
        event?: string;
        delta?: string;
        thread_id?: string;
        status?: string;
        reply?: string;
        pending_actions?: PendingAction[];
        detail?: string;
      };
      if (evt.event === "delta" && evt.delta) {
        accumulated += evt.delta;
        callbacks.onDelta(evt.delta);
      } else if (evt.event === "error") {
        throw new CorbelApiError(
          evt.status ? Number(evt.status) : 500,
          evt.detail || "Streaming chat error."
        );
      } else if (evt.event === "done") {
        finalOutcome = {
          thread_id: evt.thread_id || threadId,
          status: evt.status || "completed",
          reply: evt.reply || accumulated,
          pending_actions: evt.pending_actions || [],
        };
      }
    }
  }

  return (
    finalOutcome || {
      thread_id: threadId,
      status: "completed",
      reply: accumulated,
      pending_actions: [],
    }
  );
}

export async function resumeThread(
  token: string,
  tenantId: string | undefined,
  threadId: string,
  decisions: Record<string, "approve" | "reject">
): Promise<{
  thread_id: string;
  status: string;
  reply: string;
  pending_actions: PendingAction[];
}> {
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/resume`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
      body: JSON.stringify({ decisions }),
    }
  );
  return parseResponse(res);
}

export async function abortThread(
  token: string,
  tenantId: string | undefined,
  threadId: string,
  reason = "Aborted by operator from Corbel v17 UI."
): Promise<{
  thread_id: string;
  status: string;
  reply: string;
  pending_actions: PendingAction[];
}> {
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/abort`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
      body: JSON.stringify({ reason }),
    }
  );
  return parseResponse(res);
}

export async function getThreadPending(
  token: string,
  tenantId: string | undefined,
  threadId: string
): Promise<{
  thread_id: string;
  pending: { status?: string; pending_actions?: PendingAction[] } | null;
}> {
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/pending`,
    {
      headers: buildHeaders(token, tenantId),
    }
  );
  return parseResponse(res);
}

export async function getThreadFiles(
  token: string,
  tenantId: string | undefined,
  threadId: string
): Promise<{ docs: string[]; work: string[] }> {
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/files`,
    {
      headers: buildHeaders(token, tenantId),
    }
  );
  return parseResponse(res);
}

export async function uploadThreadFile(
  token: string,
  tenantId: string | undefined,
  threadId: string,
  file: File,
  overwrite = true
): Promise<{ filename: string; path: string; bytes: number; sha256: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(
    `${API_BASE}/threads/${encodeURIComponent(threadId)}/upload?overwrite=${overwrite ? "true" : "false"}`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId),
      body: form,
    }
  );
  return parseResponse(res);
}

export async function ingestDocument(
  token: string,
  tenantId: string | undefined,
  file: File,
  opts?: {
    docId?: string;
    asyncMode?: boolean;
    chunker?: ChunkerStrategy;
  }
): Promise<IngestSummary> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams();
  if (opts?.docId) params.set("doc_id", opts.docId);
  if (opts?.asyncMode !== undefined) {
    params.set("async_mode", opts.asyncMode ? "true" : "false");
  }
  const qs = params.toString();
  const url = `${API_BASE}/documents/ingest${qs ? `?${qs}` : ""}`;
  const res = await fetch(url, {
    method: "POST",
    headers: buildHeaders(token, tenantId),
    body: form,
  });
  const data = await parseResponse<IngestSummary>(res);
  return {
    ...data,
    filename: data.filename || file.name,
    chunker: opts?.chunker || data.chunker || "HybridChunker",
    ingested_at: new Date().toISOString(),
  };
}

export async function queryRag(
  token: string,
  tenantId: string | undefined,
  query: string,
  topK = 5
): Promise<RagQueryResponse> {
  const res = await fetch(`${API_BASE}/rag/query`, {
    method: "POST",
    headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
    body: JSON.stringify({ query, top_k: topK }),
  });
  return parseResponse(res);
}

export async function listSkills(
  token: string,
  tenantId?: string
): Promise<{ tenant_id: string; skills: SkillItem[] }> {
  const res = await fetch(`${API_BASE}/skills`, {
    headers: buildHeaders(token, tenantId),
  });
  return parseResponse(res);
}

export async function createSkill(
  token: string,
  tenantId: string | undefined,
  payload: {
    name: string;
    description: string;
    instructions: string;
    allowed_tools: string[];
    visibility: "personal" | "tenant";
  }
): Promise<{
  skill_id: string;
  name: string;
  visibility: "personal" | "tenant";
  status: string;
  sha256: string;
}> {
  const res = await fetch(`${API_BASE}/skills`, {
    method: "POST",
    headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseResponse(res);
}

export async function importSkillBundle(
  token: string,
  tenantId: string | undefined,
  file: File,
  visibility: "personal" | "tenant" = "personal"
): Promise<{
  skill_id: string;
  name: string;
  visibility: "personal" | "tenant";
  status: string;
}> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(
    `${API_BASE}/skills/import?visibility=${encodeURIComponent(visibility)}`,
    {
      method: "POST",
      headers: buildHeaders(token, tenantId),
      body: form,
    }
  );
  return parseResponse(res);
}

export async function listMemories(
  token: string,
  tenantId?: string,
  q = "",
  limit = 15
): Promise<{ tenant_id: string; memories: MemoryItem[] }> {
  const params = new URLSearchParams({ q, limit: String(limit) });
  const res = await fetch(`${API_BASE}/memory?${params.toString()}`, {
    headers: buildHeaders(token, tenantId),
  });
  return parseResponse(res);
}

export async function saveMemory(
  token: string,
  tenantId: string | undefined,
  namespace: MemoryNamespace,
  content: string
): Promise<MemoryItem> {
  const res = await fetch(`${API_BASE}/memory`, {
    method: "POST",
    headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
    body: JSON.stringify({ namespace, content }),
  });
  return parseResponse(res);
}

export async function listTenantPendingApprovals(
  token: string,
  tenantId?: string,
  limit = 50
): Promise<{ tenant_id: string; approvals: TenantApprovalItem[] }> {
  const res = await fetch(
    `${API_BASE}/approvals/pending?limit=${encodeURIComponent(String(limit))}`,
    {
      headers: buildHeaders(token, tenantId),
    }
  );
  return parseResponse(res);
}

export async function getAuditLogs(
  token: string,
  tenantId?: string,
  limit = 40,
  full = false
): Promise<AuditResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    full: full ? "true" : "false",
  });
  const res = await fetch(`${API_BASE}/audit?${params.toString()}`, {
    headers: buildHeaders(token, tenantId),
  });
  return parseResponse(res);
}

export async function connectMcpServer(
  token: string,
  tenantId: string | undefined,
  serverId: string
): Promise<{ server: string; tenant_id: string; tools: string[] }> {
  const res = await fetch(`${API_BASE}/mcp/connect`, {
    method: "POST",
    headers: buildHeaders(token, tenantId, { "Content-Type": "application/json" }),
    body: JSON.stringify({ server_id: serverId }),
  });
  return parseResponse(res);
}
