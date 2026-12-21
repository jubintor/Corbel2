"use client";

import React, { useRef, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Database,
  FileUp,
  Lock,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type {
  AuditResponse,
  ChunkerStrategy,
  IngestSummary,
  MemoryItem,
  MemoryNamespace,
  RagQueryResponse,
  SkillItem,
  TenantApprovalItem,
} from "@/lib/corbel-types";
import type { DrawerKey } from "./corbel-sidebar";

interface WorkspaceSheetsProps {
  openDrawer: DrawerKey;
  onClose: () => void;
  // Documents & RAG
  indexedDocs: IngestSummary[];
  chunker: ChunkerStrategy;
  onChangeChunker: (chunker: ChunkerStrategy) => void;
  asyncIngest: boolean;
  onChangeAsyncIngest: (val: boolean) => void;
  onIngestFiles: (files: FileList | File[], customDocId?: string) => Promise<void>;
  ragResponse: RagQueryResponse | null;
  ragLoading: boolean;
  ragError: string | null;
  onRunRagQuery: (query: string, topK: number) => Promise<void>;
  // Memory
  memories: MemoryItem[];
  memoryLoading: boolean;
  memoryStatus: { type: "ok" | "err"; text: string } | null;
  onSearchMemories: (q: string) => Promise<void>;
  onSaveMemory: (namespace: MemoryNamespace, content: string) => Promise<void>;
  // Approvals & Audit
  approvals: TenantApprovalItem[];
  approvalsError: string | null;
  auditData: AuditResponse | null;
  auditError: string | null;
  onRefreshGovernance: () => Promise<void>;
  onInspectApprovalThread: (item: TenantApprovalItem) => void;
  // Skills
  skills: SkillItem[];
  onAttachSkill: (slug: string) => void;
  onOpenNewSkill: () => void;
  onImportSkillFile: (file: File, visibility: "personal" | "tenant") => Promise<void>;
}

export function WorkspaceSheets({
  openDrawer,
  onClose,
  indexedDocs,
  chunker,
  onChangeChunker,
  asyncIngest,
  onChangeAsyncIngest,
  onIngestFiles,
  ragResponse,
  ragLoading,
  ragError,
  onRunRagQuery,
  memories,
  memoryLoading,
  memoryStatus,
  onSearchMemories,
  onSaveMemory,
  approvals,
  approvalsError,
  auditData,
  auditError,
  onRefreshGovernance,
  onInspectApprovalThread,
  skills,
  onAttachSkill,
  onOpenNewSkill,
  onImportSkillFile,
}: WorkspaceSheetsProps) {
  const docFileRef = useRef<HTMLInputElement>(null);
  const skillFileRef = useRef<HTMLInputElement>(null);

  const [customDocId, setCustomDocId] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [ragQuery, setRagQuery] = useState("");
  const [ragTopK, setRagTopK] = useState(5);

  const [memNamespace, setMemNamespace] = useState<MemoryNamespace>("memories");
  const [memContent, setMemContent] = useState("");
  const [memSearch, setMemSearch] = useState("");
  const [savingMem, setSavingMem] = useState(false);

  const [skillImportVis, setSkillImportVis] = useState<"personal" | "tenant">("personal");
  const [importingSkill, setImportingSkill] = useState(false);
  const [refreshingGov, setRefreshingGov] = useState(false);

  const handleDocUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setIngesting(true);
    try {
      await onIngestFiles(files, customDocId.trim() || undefined);
      setCustomDocId("");
      if (docFileRef.current) docFileRef.current.value = "";
    } finally {
      setIngesting(false);
    }
  };

  const handleSaveMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!memContent.trim()) return;
    setSavingMem(true);
    try {
      await onSaveMemory(memNamespace, memContent.trim());
      setMemContent("");
    } finally {
      setSavingMem(false);
    }
  };

  const handleImportSkill = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setImportingSkill(true);
    try {
      await onImportSkillFile(files[0], skillImportVis);
      if (skillFileRef.current) skillFileRef.current.value = "";
    } finally {
      setImportingSkill(false);
    }
  };

  return (
    <Sheet open={openDrawer !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent side="right" className="overflow-hidden">
        {/* 1. DOCUMENTS & RAG DRAWER */}
        {openDrawer === "docs" && (
          <>
            <SheetHeader>
              <SheetTitle className="flex items-center gap-2">
                <Database className="h-4 w-4 text-sky-600" />
                <span>Documents &amp; Hybrid RAG</span>
              </SheetTitle>
              <SheetDescription>
                Docling v2 2B parsing, chunking, vector indexing, and tenant-scoped Hybrid RAG inspection.
              </SheetDescription>
            </SheetHeader>

            <div className="flex-1 overflow-y-auto px-6 py-4 space-y-5">
              {/* Upload & Chunking Controls */}
              <div className="rounded-2xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Ingest &amp; Chunk Document
                  </span>
                  <Badge variant="sky">Docling v2 2B</Badge>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="space-y-1">
                    <label className="text-[11px] font-medium text-slate-600">
                      Chunking Strategy
                    </label>
                    <select
                      value={chunker}
                      onChange={(e) => onChangeChunker(e.target.value as ChunkerStrategy)}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-800 focus:border-slate-400 focus:outline-none"
                    >
                      <option value="HybridChunker">HybridChunker (default)</option>
                      <option value="HierarchicalChunker">HierarchicalChunker</option>
                    </select>
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] font-medium text-slate-600">
                      Document ID (optional)
                    </label>
                    <Input
                      value={customDocId}
                      onChange={(e) => setCustomDocId(e.target.value)}
                      placeholder="e.g. q4-policy"
                      className="h-9 text-xs"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3 py-2">
                  <div>
                    <div className="text-xs font-medium text-slate-800">
                      Async Redis Streams Queue
                    </div>
                    <div className="text-[11px] text-slate-500">
                      Return 202 Accepted for high-throughput background workers
                    </div>
                  </div>
                  <Switch
                    checked={asyncIngest}
                    onCheckedChange={onChangeAsyncIngest}
                  />
                </div>

                <input
                  ref={docFileRef}
                  type="file"
                  multiple
                  accept=".pdf,.docx,.md,.txt,.csv,.json"
                  className="hidden"
                  onChange={(e) => handleDocUpload(e.target.files)}
                />
                <Button
                  type="button"
                  onClick={() => docFileRef.current?.click()}
                  disabled={ingesting}
                  className="w-full"
                >
                  <Upload className="h-4 w-4" />
                  <span>{ingesting ? "Chunking & Indexing..." : "Upload & Chunk Files"}</span>
                </Button>
              </div>

              {/* Indexed Files List */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Indexed Corpus ({indexedDocs.length})
                  </span>
                </div>
                {indexedDocs.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
                    No documents indexed in this session yet. Upload a PDF, DOCX, MD, TXT, or CSV above.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {indexedDocs.map((doc, idx) => (
                      <div
                        key={`${doc.doc_id}-${idx}`}
                        className="rounded-xl border border-slate-200 bg-white p-3 space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-sm font-medium text-slate-900">
                            {doc.filename || doc.doc_id}
                          </span>
                          <Badge variant={doc.status === "queued" ? "sky" : "emerald"}>
                            {doc.status === "queued"
                              ? "queued"
                              : `${doc.chunks_indexed ?? 0} chunks`}
                          </Badge>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500 font-mono">
                          <span>id:{doc.doc_id}</span>
                          {doc.corpus_epoch !== undefined && (
                            <span>· epoch:{doc.corpus_epoch}</span>
                          )}
                          <span>· {doc.chunker || "HybridChunker"}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Hybrid RAG Chunk Inspector */}
              <div className="space-y-3 border-t border-slate-200 pt-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Inspect Indexed Chunks (Hybrid RAG)
                </div>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (ragQuery.trim()) onRunRagQuery(ragQuery.trim(), ragTopK);
                  }}
                  className="flex gap-2"
                >
                  <Input
                    value={ragQuery}
                    onChange={(e) => setRagQuery(e.target.value)}
                    placeholder="Query dense + BM25 + RRF chunks..."
                    className="flex-1 text-xs"
                  />
                  <select
                    value={ragTopK}
                    onChange={(e) => setRagTopK(Number(e.target.value))}
                    className="h-9 rounded-lg border border-slate-200 bg-white px-2 text-xs text-slate-700"
                  >
                    <option value={3}>top 3</option>
                    <option value={5}>top 5</option>
                    <option value={10}>top 10</option>
                  </select>
                  <Button type="submit" size="sm" disabled={ragLoading}>
                    <Search className="h-3.5 w-3.5" />
                  </Button>
                </form>

                {ragError && (
                  <div className="rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                    {ragError}
                  </div>
                )}

                {ragResponse && (
                  <div className="space-y-2.5">
                    <div className="flex flex-wrap gap-1.5">
                      <Badge variant={ragResponse.cache_hit ? "emerald" : "default"}>
                        cache_hit: {String(Boolean(ragResponse.cache_hit))}
                      </Badge>
                      <Badge>epoch: {ragResponse.corpus_epoch ?? 0}</Badge>
                      <Badge>attempts: {ragResponse.attempts ?? 1}</Badge>
                      <Badge variant={ragResponse.grounded ? "emerald" : "amber"}>
                        grounded: {String(Boolean(ragResponse.grounded))}
                      </Badge>
                      {ragResponse.web_fallback_used && (
                        <Badge variant="amber">web fallback</Badge>
                      )}
                    </div>

                    {ragResponse.results.length === 0 ? (
                      <div className="text-xs text-slate-500 italic">
                        No matching chunks found in tenant corpus.
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {ragResponse.results.map((chunk, i) => (
                          <div
                            key={`${chunk.doc_id || "c"}-${i}`}
                            className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 space-y-1.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-[11px] font-medium text-slate-700">
                                {chunk.doc_id || "doc"} · p.{chunk.page ?? 0}
                                {chunk.section ? ` · ${chunk.section}` : ""}
                              </span>
                              <div className="flex items-center gap-1">
                                <Badge className="font-mono">
                                  rrf: {chunk.rrf_score ?? 0}
                                </Badge>
                                <Badge variant={chunk.source === "web" ? "amber" : "sky"}>
                                  {chunk.source === "web" ? "web" : "corpus"}
                                </Badge>
                              </div>
                            </div>
                            <p className="text-xs leading-relaxed text-slate-700 whitespace-pre-wrap">
                              {chunk.text}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* 2. LONG-TERM MEMORY DRAWER */}
        {openDrawer === "memory" && (
          <>
            <SheetHeader>
              <SheetTitle className="flex items-center gap-2">
                <Brain className="h-4 w-4 text-emerald-600" />
                <span>Long-Term Memory</span>
              </SheetTitle>
              <SheetDescription>
                Scoped to (tenant_id, user_id, namespace) with automatic PII redaction before storage.
              </SheetDescription>
            </SheetHeader>

            <div className="flex-1 overflow-y-auto px-6 py-4 space-y-5">
              <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs text-emerald-800">
                <Lock className="h-3.5 w-3.5 shrink-0" />
                <span>
                  Automatic US + GCC PII redaction is enforced server-side on every memory write.
                </span>
              </div>

              <form
                onSubmit={handleSaveMemory}
                className="rounded-2xl border border-slate-200 bg-slate-50/70 p-4 space-y-3"
              >
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-slate-700">
                    Store New Memory
                  </label>
                  <select
                    value={memNamespace}
                    onChange={(e) => setMemNamespace(e.target.value as MemoryNamespace)}
                    className="h-8 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-800"
                  >
                    <option value="memories">namespace: memories</option>
                    <option value="profile">namespace: profile</option>
                    <option value="org_rules">namespace: org_rules</option>
                  </select>
                </div>

                <Textarea
                  value={memContent}
                  onChange={(e) => setMemContent(e.target.value)}
                  placeholder="Enter a preference, user profile fact, or organization rule..."
                  className="min-h-[88px] bg-white text-xs"
                />

                <Button type="submit" disabled={savingMem || !memContent.trim()} className="w-full">
                  {savingMem ? "Redacting & Saving..." : "Save to Long-Term Memory"}
                </Button>

                {memoryStatus && (
                  <div
                    className={`rounded-xl border px-3 py-2 text-xs ${
                      memoryStatus.type === "ok"
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                        : "border-red-200 bg-red-50 text-red-700"
                    }`}
                  >
                    {memoryStatus.text}
                  </div>
                )}
              </form>

              <div className="space-y-3">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    onSearchMemories(memSearch);
                  }}
                  className="flex gap-2"
                >
                  <Input
                    value={memSearch}
                    onChange={(e) => setMemSearch(e.target.value)}
                    placeholder="Filter saved memories..."
                    className="flex-1 text-xs"
                  />
                  <Button type="submit" variant="outline" size="sm" disabled={memoryLoading}>
                    <Search className="h-3.5 w-3.5" />
                  </Button>
                </form>

                {memories.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
                    No memories stored yet for this user and tenant.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {memories.map((m) => (
                      <div
                        key={m.memory_id}
                        className="rounded-xl border border-slate-200 bg-white p-3 space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <Badge variant="emerald">{m.namespace}</Badge>
                          <span className="font-mono text-[10px] text-slate-400">
                            {m.memory_id}
                          </span>
                        </div>
                        <p className="text-xs leading-relaxed text-slate-700 whitespace-pre-wrap">
                          {m.content}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* 3. APPROVALS & AUDIT DRAWER */}
        {openDrawer === "approvals" && (
          <>
            <SheetHeader>
              <div className="flex items-center justify-between">
                <div>
                  <SheetTitle className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-amber-600" />
                    <span>Approvals &amp; Audit</span>
                  </SheetTitle>
                  <SheetDescription>
                    Separation-of-duties HITL inbox and hash-anchored tamper-evident audit ledger.
                  </SheetDescription>
                </div>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={refreshingGov}
                  onClick={async () => {
                    setRefreshingGov(true);
                    try {
                      await onRefreshGovernance();
                    } finally {
                      setRefreshingGov(false);
                    }
                  }}
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${refreshingGov ? "animate-spin" : ""}`} />
                </Button>
              </div>
            </SheetHeader>

            <div className="flex-1 overflow-y-auto px-6 py-4">
              <Tabs defaultValue="approvals">
                <TabsList className="w-full grid grid-cols-2">
                  <TabsTrigger value="approvals">
                    Pending Approvals ({approvals.length})
                  </TabsTrigger>
                  <TabsTrigger value="audit">Audit Trail</TabsTrigger>
                </TabsList>

                <TabsContent value="approvals" className="space-y-3">
                  {approvalsError ? (
                    <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-800">
                      {approvalsError}
                    </div>
                  ) : approvals.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500">
                      No pending HITL approvals for this tenant.
                    </div>
                  ) : (
                    approvals.map((item) => (
                      <div
                        key={item.thread_id}
                        className="rounded-xl border border-amber-200 bg-amber-50/40 p-3.5 space-y-2"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-xs font-semibold text-slate-900">
                            {item.thread_id}
                          </span>
                          <Badge variant="amber">{item.status || "pending"}</Badge>
                        </div>
                        <div className="text-xs text-slate-600">
                          Requester: <span className="font-mono">{item.requester_user_id || "—"}</span> ·{" "}
                          {(item.pending_actions || []).length} action(s)
                        </div>
                        <Button
                          type="button"
                          size="sm"
                          onClick={() => {
                            onInspectApprovalThread(item);
                            onClose();
                          }}
                        >
                          Inspect in Chat
                        </Button>
                      </div>
                    ))
                  )}
                </TabsContent>

                <TabsContent value="audit" className="space-y-3">
                  {auditError ? (
                    <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-800">
                      {auditError}
                    </div>
                  ) : auditData ? (
                    <>
                      <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-3 py-2">
                        <div className="flex items-center gap-1.5 text-xs font-medium">
                          {auditData.chain_valid ? (
                            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                          ) : (
                            <ShieldAlert className="h-4 w-4 text-red-600" />
                          )}
                          <span>
                            Hash Chain: {auditData.chain_valid ? "Verified" : "Tampered"}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-slate-500">
                          seq {auditData.verified_from_seq}..{auditData.verified_to_seq}
                        </span>
                      </div>

                      <div className="space-y-2">
                        {auditData.events.map((ev, i) => {
                          const isDenied =
                            ev.decision?.startsWith("DENIED") ||
                            ev.decision?.startsWith("FAILED");
                          return (
                            <div
                              key={`${ev.seq ?? i}-${ev.event_type}`}
                              className="rounded-xl border border-slate-200 bg-white p-3 space-y-1"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-mono text-xs font-semibold text-slate-900">
                                  {ev.event_type}
                                  {ev.tool_name ? ` (${ev.tool_name})` : ""}
                                </span>
                                <Badge variant={isDenied ? "red" : "emerald"}>
                                  {ev.decision}
                                </Badge>
                              </div>
                              <p className="text-xs text-slate-600">{ev.reason}</p>
                              <div className="font-mono text-[10px] text-slate-400">
                                actor: {ev.actor_user_id || "—"}
                                {ev.thread_id ? ` · thread: ${ev.thread_id}` : ""}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </>
                  ) : (
                    <div className="text-xs text-slate-500">
                      Click refresh to load tenant audit events.
                    </div>
                  )}
                </TabsContent>
              </Tabs>
            </div>
          </>
        )}

        {/* 4. SKILLS MANAGEMENT DRAWER */}
        {openDrawer === "skills" && (
          <>
            <SheetHeader>
              <div className="flex items-center justify-between">
                <div>
                  <SheetTitle className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-violet-600" />
                    <span>Skill Library</span>
                  </SheetTitle>
                  <SheetDescription>
                    Progressive-disclosure playbooks separated strictly from RAG document chunks.
                  </SheetDescription>
                </div>
                <Button
                  type="button"
                  size="sm"
                  onClick={() => {
                    onClose();
                    onOpenNewSkill();
                  }}
                >
                  New Skill
                </Button>
              </div>
            </SheetHeader>

            <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
              {/* Import SKILL.md / .zip */}
              <div className="rounded-2xl border border-violet-200 bg-violet-50/50 p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-violet-900">
                    Import SKILL.md or .zip Bundle
                  </span>
                  <select
                    value={skillImportVis}
                    onChange={(e) =>
                      setSkillImportVis(e.target.value as "personal" | "tenant")
                    }
                    className="h-7 rounded-md border border-violet-200 bg-white px-2 text-[11px] text-slate-700"
                  >
                    <option value="personal">personal</option>
                    <option value="tenant">tenant (skills:admin)</option>
                  </select>
                </div>
                <input
                  ref={skillFileRef}
                  type="file"
                  accept=".md,.zip"
                  className="hidden"
                  onChange={(e) => handleImportSkill(e.target.files)}
                />
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={importingSkill}
                  onClick={() => skillFileRef.current?.click()}
                  className="w-full bg-white"
                >
                  <FileUp className="h-3.5 w-3.5" />
                  <span>{importingSkill ? "Importing..." : "Select SKILL.md or .zip"}</span>
                </Button>
              </div>

              {/* Saved Skills */}
              {skills.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500">
                  No skills registered yet. Create one or import a SKILL.md bundle.
                </div>
              ) : (
                <div className="space-y-2.5">
                  {skills.map((skill) => (
                    <div
                      key={skill.skill_id}
                      className="rounded-xl border border-slate-200 bg-white p-3.5 space-y-2"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs font-semibold text-slate-900">
                            /{skill.name}
                          </span>
                          <Badge variant="violet">{skill.visibility}</Badge>
                        </div>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          onClick={() => {
                            onAttachSkill(skill.name);
                            onClose();
                          }}
                        >
                          Use in Chat
                        </Button>
                      </div>
                      <p className="text-xs text-slate-600">{skill.description}</p>
                      {skill.allowed_tools.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {skill.allowed_tools.map((t) => (
                            <span
                              key={t}
                              className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                            >
                              {t}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </SheetContent>
    </Sheet>
  );
}
