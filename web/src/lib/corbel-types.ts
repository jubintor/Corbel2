export type DevPersonaKey = "operator" | "admin" | "approver" | "analyst";

export interface DevPersonaConfig {
  label: string;
  description: string;
  tenant_id: string;
  user_id: string;
  scopes: string[];
}

export const DEV_PERSONAS: Record<DevPersonaKey, DevPersonaConfig> = {
  operator: {
    label: "Operator",
    description: "chat, docs, skills:write, mcp",
    tenant_id: "acme-corp",
    user_id: "operator-1",
    scopes: [
      "chat:run",
      "docs:read",
      "docs:write",
      "skills:write",
      "mcp:read",
      "mcp:write",
    ],
  },
  admin: {
    label: "Admin",
    description: "skills:admin, mcp:admin, audit:read, docs",
    tenant_id: "acme-corp",
    user_id: "admin-1",
    scopes: [
      "chat:run",
      "docs:read",
      "docs:write",
      "skills:write",
      "skills:admin",
      "mcp:admin",
      "mcp:read",
      "audit:read",
      "audit:verify",
    ],
  },
  approver: {
    label: "Approver",
    description: "hitl:approve, audit:read",
    tenant_id: "acme-corp",
    user_id: "approver-1",
    scopes: ["hitl:approve", "audit:read"],
  },
  analyst: {
    label: "Read-Only Analyst",
    description: "chat:run, docs:read, mcp:read",
    tenant_id: "acme-corp",
    user_id: "analyst-1",
    scopes: ["chat:run", "docs:read", "mcp:read"],
  },
};

export interface JwtClaims {
  sub?: string;
  user_id?: string;
  tenant_id?: string;
  scopes?: string[];
  iss?: string;
  aud?: string;
  exp?: number;
  [key: string]: unknown;
}

export interface PendingAction {
  action_id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
}

export interface TenantApprovalItem {
  thread_id: string;
  status?: string;
  requester_user_id?: string;
  pending_actions?: PendingAction[];
  created_at?: string;
}

export interface AuditEvent {
  seq?: number;
  event_type: string;
  decision: string;
  reason?: string;
  tenant_id?: string;
  thread_id?: string;
  actor_user_id?: string;
  tool_name?: string;
  created_at?: string;
  metadata?: Record<string, unknown>;
}

export interface AuditResponse {
  tenant_id: string;
  chain_valid: boolean;
  verification_mode: string;
  verified_from_seq: number;
  verified_to_seq: number;
  events: AuditEvent[];
}

export interface SkillItem {
  skill_id: string;
  name: string;
  description: string;
  visibility: "personal" | "tenant";
  allowed_tools: string[];
}

export type MemoryNamespace = "memories" | "profile" | "org_rules";

export interface MemoryItem {
  memory_id: string;
  namespace: MemoryNamespace;
  content: string;
  created_at?: string;
}

export type ChunkerStrategy = "HybridChunker" | "HierarchicalChunker";

export interface IngestSummary {
  status?: "indexed" | "queued" | string;
  job_id?: string;
  doc_id: string;
  filename?: string;
  chunks_indexed?: number;
  corpus_epoch?: number;
  parser?: string;
  chunker?: ChunkerStrategy | string;
  s3_uri?: string;
  content_sha256?: string;
  ingested_at?: string;
}

export interface RagChunkResult {
  doc_id?: string;
  filename?: string;
  chunk_id?: string;
  page?: number;
  section?: string;
  rrf_score?: number;
  source?: "corpus" | "web" | string;
  text: string;
}

export interface RagQueryResponse {
  cache_hit?: boolean;
  corpus_epoch?: number;
  attempts?: number;
  grounded?: boolean;
  web_fallback_used?: boolean;
  results: RagChunkResult[];
}

export interface ComposerAttachment {
  id: string;
  filename: string;
  sizeBytes?: number;
  status: "chunking" | "ready" | "error";
  docId?: string;
  chunksIndexed?: number;
  corpusEpoch?: number;
  parser?: string;
  errorMessage?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system" | "error";
  content: string;
  openuiResponse?: string;
  createdAt: string;
  pinnedSkill?: string | null;
  attachments?: { filename: string; docId?: string; chunksIndexed?: number }[];
  pendingActions?: PendingAction[];
  hitlStatus?: "pending" | "interrupted" | "resolved" | "aborted";
  ragCitations?: RagChunkResult[];
  webFallbackEnabled?: boolean;
  model?: string;
}

export interface ThreadSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
  pendingActions: PendingAction[];
  hitlStatus?: string;
  workspaceDocs: string[];
  workspaceWork: string[];
}
