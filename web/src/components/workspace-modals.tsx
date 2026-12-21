"use client";

import React, { useEffect, useState } from "react";
import {
  Brain,
  FileText,
  KeyRound,
  Lock,
  Sparkles,
  Trash2,
} from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import {
  DEV_PERSONAS,
  type ChunkerStrategy,
  type DevPersonaKey,
  type JwtClaims,
  type MemoryNamespace,
} from "@/lib/corbel-types";

/* --- 1. Auth & Tenant Settings Modal --- */

interface AuthTenantModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  token: string;
  claims: JwtClaims | null;
  devModeEnabled: boolean;
  onApplyJwt: (rawJwt: string) => Promise<void>;
  onClearJwt: () => void;
  onMintDevToken: (payload: {
    tenant_id: string;
    user_id: string;
    scopes: string[];
  }) => Promise<void>;
}

export function AuthTenantModal({
  open,
  onOpenChange,
  token,
  claims,
  devModeEnabled,
  onApplyJwt,
  onClearJwt,
  onMintDevToken,
}: AuthTenantModalProps) {
  const [jwtDraft, setJwtDraft] = useState(token);
  const [persona, setPersona] = useState<DevPersonaKey>("operator");
  const [tenantId, setTenantId] = useState("acme-corp");
  const [userId, setUserId] = useState("operator-1");
  const [customScopes, setCustomScopes] = useState(
    DEV_PERSONAS.operator.scopes.join(", ")
  );
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ type: "ok" | "err"; text: string } | null>(
    null
  );

  useEffect(() => {
    setJwtDraft(token);
  }, [token, open]);

  const handlePersonaChange = (key: DevPersonaKey) => {
    setPersona(key);
    const p = DEV_PERSONAS[key];
    setTenantId(p.tenant_id);
    setUserId(p.user_id);
    setCustomScopes(p.scopes.join(", "));
  };

  const handleMint = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const scopes = customScopes
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      await onMintDevToken({
        tenant_id: tenantId.trim() || "acme-corp",
        user_id: userId.trim() || "operator-1",
        scopes: scopes.length ? scopes : DEV_PERSONAS.operator.scopes,
      });
      setFeedback({
        type: "ok",
        text: `Minted signed dev JWT for ${userId} @ ${tenantId}.`,
      });
    } catch (err) {
      setFeedback({
        type: "err",
        text: err instanceof Error ? err.message : "Failed to mint dev token.",
      });
    } finally {
      setBusy(false);
    }
  };

  const handleApply = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      await onApplyJwt(jwtDraft);
      setFeedback({ type: "ok", text: "Applied Bearer JWT to active session." });
    } catch (err) {
      setFeedback({
        type: "err",
        text: err instanceof Error ? err.message : "Could not apply JWT.",
      });
    } finally {
      setBusy(false);
    }
  };

  const activeScopes = Array.isArray(claims?.scopes) ? claims.scopes : [];

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-slate-700" />
            <span>Auth &amp; Tenant Context</span>
          </DialogTitle>
          <DialogDescription>
            JWT Bearer tokens are stored in sessionStorage and attached automatically to all Corbel FastAPI requests.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          {/* Active Identity Summary */}
          <div className="rounded-xl border border-slate-200 bg-slate-50/80 p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-slate-500">Tenant:</span>
                <span className="font-mono font-semibold text-slate-900">
                  {String(claims?.tenant_id || "—")}
                </span>
                <span className="text-slate-300">|</span>
                <span className="text-slate-500">User:</span>
                <span className="font-mono font-semibold text-slate-900">
                  {String(claims?.sub || claims?.user_id || "unauthenticated")}
                </span>
              </div>
              <Badge variant={token ? "emerald" : "amber"}>
                {token ? "JWT Active" : "Unauthenticated"}
              </Badge>
            </div>
            {activeScopes.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {activeScopes.map((sc) => (
                  <span
                    key={sc}
                    className="rounded bg-white border border-slate-200 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                  >
                    {sc}
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Manual Bearer JWT */}
          <div className="space-y-2">
            <label className="text-xs font-semibold text-slate-700">
              Bearer JWT Token
            </label>
            <div className="flex gap-2">
              <Input
                type="password"
                value={jwtDraft}
                onChange={(e) => setJwtDraft(e.target.value)}
                placeholder="Paste signed JWT token..."
                className="font-mono text-xs"
              />
              <Button type="button" onClick={handleApply} disabled={busy || !jwtDraft.trim()}>
                Apply JWT
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => {
                  onClearJwt();
                  setJwtDraft("");
                  setFeedback({ type: "ok", text: "Cleared session JWT." });
                }}
                title="Clear JWT"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>

          {/* Dev Mode Token Minter */}
          <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Badge variant="amber">DEV MODE</Badge>
                <span className="text-xs font-semibold text-slate-800">
                  Local Signed Token Minter
                </span>
              </div>
              {!devModeEnabled && (
                <span className="text-[11px] text-amber-700">
                  Backend dev mode not detected
                </span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-slate-600">Role Preset</label>
                <select
                  value={persona}
                  onChange={(e) => handlePersonaChange(e.target.value as DevPersonaKey)}
                  className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2 text-xs text-slate-800"
                >
                  {(Object.keys(DEV_PERSONAS) as DevPersonaKey[]).map((key) => (
                    <option key={key} value={key}>
                      {DEV_PERSONAS[key].label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-slate-600">tenant_id</label>
                <Input
                  value={tenantId}
                  onChange={(e) => setTenantId(e.target.value)}
                  className="h-9 bg-white font-mono text-xs"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-slate-600">user_id</label>
                <Input
                  value={userId}
                  onChange={(e) => setUserId(e.target.value)}
                  className="h-9 bg-white font-mono text-xs"
                />
              </div>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] font-medium text-slate-600">
                Scopes (comma-separated)
              </label>
              <Input
                value={customScopes}
                onChange={(e) => setCustomScopes(e.target.value)}
                className="h-9 bg-white font-mono text-xs"
              />
            </div>

            <Button type="button" onClick={handleMint} disabled={busy} className="w-full">
              {busy ? "Minting..." : "Mint Dev Token"}
            </Button>
          </div>

          {feedback && (
            <div
              className={`rounded-xl border px-3 py-2 text-xs ${
                feedback.type === "ok"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : "border-red-200 bg-red-50 text-red-700"
              }`}
            >
              {feedback.text}
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/* --- 2. Skill Builder Modal --- */

interface SkillBuilderModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialSlug?: string;
  onCreateSkill: (payload: {
    name: string;
    description: string;
    instructions: string;
    allowed_tools: string[];
    visibility: "personal" | "tenant";
  }) => Promise<void>;
}

export function SkillBuilderModal({
  open,
  onOpenChange,
  initialSlug = "",
  onCreateSkill,
}: SkillBuilderModalProps) {
  const [name, setName] = useState(initialSlug);
  const [description, setDescription] = useState("");
  const [instructions, setInstructions] = useState("");
  const [allowedTools, setAllowedTools] = useState("rag.search_corpus, list_workspace_docs");
  const [visibility, setVisibility] = useState<"personal" | "tenant">("personal");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setName(initialSlug.replace(/^\/+/, ""));
      setError(null);
    }
  }, [open, initialSlug]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const cleanedSlug = name
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-");
    if (cleanedSlug.length < 2) {
      setError("Skill slug must be at least 2 characters.");
      return;
    }
    setSaving(true);
    try {
      await onCreateSkill({
        name: cleanedSlug,
        description: description.trim(),
        instructions: instructions.trim(),
        allowed_tools: allowedTools
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean),
        visibility,
      });
      setName("");
      setDescription("");
      setInstructions("");
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save skill.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-violet-600" />
            <span>Create Corbel Skill</span>
          </DialogTitle>
          <DialogDescription>
            Persists via <code className="font-mono text-xs">POST /skills</code> and immediately appears in your <code className="font-mono text-xs">/</code> command palette.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-3.5">
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label className="text-xs font-medium text-slate-700">Skill Slug</label>
              <Input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. compliance-audit"
                className="font-mono text-xs"
                required
              />
            </div>
            <div className="space-y-1">
              <label className="text-xs font-medium text-slate-700">Visibility</label>
              <select
                value={visibility}
                onChange={(e) => setVisibility(e.target.value as "personal" | "tenant")}
                className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
              >
                <option value="personal">Personal (skills:write)</option>
                <option value="tenant">Tenant-wide (skills:admin)</option>
              </select>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Short Description</label>
            <Input
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Summarize regulatory obligations and flag missing citations..."
              required
            />
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">
              Playbook Instructions (Markdown)
            </label>
            <Textarea
              value={instructions}
              onChange={(e) => setInstructions(e.target.value)}
              placeholder="1. Search the tenant RAG corpus first.&#10;2. Cite exact doc_id and page numbers.&#10;3. Escalate external write actions for HITL approval."
              className="min-h-[120px] font-mono text-xs"
              required
            />
          </div>

          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">
              Allowed Tools (comma-separated)
            </label>
            <Input
              value={allowedTools}
              onChange={(e) => setAllowedTools(e.target.value)}
              placeholder="rag.search_corpus, list_workspace_docs"
              className="font-mono text-xs"
            />
          </div>

          {error && (
            <div className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </div>
          )}

          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => onOpenChange(false)}
            >
              Cancel
            </Button>
            <Button type="submit" disabled={saving}>
              {saving ? "Saving Skill..." : "Save Skill"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/* --- 3. Paste Text / URL to Chunk Modal --- */

interface PasteChunkModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  chunker: ChunkerStrategy;
  onSubmitPastedContent: (filename: string, content: string) => Promise<void>;
}

export function PasteChunkModal({
  open,
  onOpenChange,
  chunker,
  onSubmitPastedContent,
}: PasteChunkModalProps) {
  const [title, setTitle] = useState("");
  const [rawText, setRawText] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rawText.trim()) return;
    const baseName = (title.trim() || `pasted-note-${Date.now().toString(36)}`)
      .replace(/[^a-zA-Z0-9._-]+/g, "-");
    const filename = baseName.endsWith(".txt") || baseName.endsWith(".md")
      ? baseName
      : `${baseName}.txt`;
    setSubmitting(true);
    try {
      onOpenChange(false);
      await onSubmitPastedContent(filename, rawText.trim());
      setTitle("");
      setRawText("");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <FileText className="h-4 w-4 text-sky-600" />
            <span>Paste Text or URL to Chunk</span>
          </DialogTitle>
          <DialogDescription>
            Converts pasted text or URL references into a document and runs Corbel&apos;s Docling {chunker} indexing pipeline immediately.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">
              Document Name (optional)
            </label>
            <Input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. policy-excerpt.txt"
            />
          </div>
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">
              Text or URL Content
            </label>
            <Textarea
              value={rawText}
              onChange={(e) => setRawText(e.target.value)}
              placeholder="Paste reference text, policy clauses, or a URL to index into the tenant corpus..."
              className="min-h-[140px] text-xs"
              required
            />
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => onOpenChange(false)}
            >
              Cancel
            </Button>
            <Button type="submit" disabled={submitting || !rawText.trim()}>
              {submitting ? "Chunking..." : "Chunk & Index"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/* --- 4. Quick Add Long-Term Memory Modal --- */

interface QuickMemoryModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSaveMemory: (namespace: MemoryNamespace, content: string) => Promise<void>;
}

export function QuickMemoryModal({
  open,
  onOpenChange,
  onSaveMemory,
}: QuickMemoryModalProps) {
  const [namespace, setNamespace] = useState<MemoryNamespace>("memories");
  const [content, setContent] = useState("");
  const [saving, setSaving] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!content.trim()) return;
    setSaving(true);
    try {
      await onSaveMemory(namespace, content.trim());
      setContent("");
      onOpenChange(false);
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Brain className="h-4 w-4 text-emerald-600" />
            <span>Add Long-Term Memory</span>
          </DialogTitle>
          <DialogDescription>
            Stored under your verified tenant and user with automatic server-side PII redaction.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs text-emerald-800">
            <Lock className="h-3.5 w-3.5 shrink-0" />
            <span>PII redaction active (US + GCC patterns)</span>
          </div>
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Namespace</label>
            <select
              value={namespace}
              onChange={(e) => setNamespace(e.target.value as MemoryNamespace)}
              className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-800"
            >
              <option value="memories">memories</option>
              <option value="profile">profile</option>
              <option value="org_rules">org_rules</option>
            </select>
          </div>
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Memory Content</label>
            <Textarea
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="e.g. Always cite SOC2 control numbers when summarizing vendor contracts."
              className="min-h-[100px] text-xs"
              required
            />
          </div>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              onClick={() => onOpenChange(false)}
            >
              Cancel
            </Button>
            <Button type="submit" disabled={saving || !content.trim()}>
              {saving ? "Saving..." : "Save Memory"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
