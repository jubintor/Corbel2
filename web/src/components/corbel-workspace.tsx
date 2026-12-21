"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Download,
  KeyRound,
  MoreVertical,
  Plug,
  RefreshCw,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import { CorbelSidebar, type DrawerKey } from "./corbel-sidebar";
import { WorkspaceSheets } from "./workspace-sheets";
import {
  AuthTenantModal,
  PasteChunkModal,
  QuickMemoryModal,
  SkillBuilderModal,
} from "./workspace-modals";
import { ChatStream } from "./chat-stream";
import { SlashComposer, type RuntimeModelOption } from "./slash-composer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  CorbelApiError,
  abortThread,
  connectMcpServer,
  createSkill,
  createThread,
  decodeJwtPayload,
  deleteThread,
  getAuditLogs,
  getHealth,
  getThreadFiles,
  getThreadPending,
  importSkillBundle,
  ingestDocument,
  listMemories,
  listSkills,
  listTenantPendingApprovals,
  mintDevToken,
  queryRag,
  resumeThread,
  saveMemory,
  sendChat,
  streamChat,
  uploadThreadFile,
} from "@/lib/corbel-api";
import {
  DEV_PERSONAS,
  type AuditResponse,
  type ChatMessage,
  type ChunkerStrategy,
  type ComposerAttachment,
  type IngestSummary,
  type JwtClaims,
  type MemoryItem,
  type MemoryNamespace,
  type RagQueryResponse,
  type SkillItem,
  type TenantApprovalItem,
  type ThreadSession,
} from "@/lib/corbel-types";

const SESSION_TOKEN_KEY = "corbel_v17_bearer_jwt";

function makeId(prefix: string): string {
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export function CorbelWorkspace() {
  // Auth & Tenant
  const [token, setToken] = useState<string>("");
  const [claims, setClaims] = useState<JwtClaims | null>(null);
  const [devModeEnabled, setDevModeEnabled] = useState(false);
  const [apiVersion, setApiVersion] = useState("0.17.0");

  // Layout & Navigation
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [openDrawer, setOpenDrawer] = useState<DrawerKey>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [skillModalOpen, setSkillModalOpen] = useState(false);
  const [skillPrefillSlug, setSkillPrefillSlug] = useState("");
  const [pasteModalOpen, setPasteModalOpen] = useState(false);
  const [quickMemoryModalOpen, setQuickMemoryModalOpen] = useState(false);

  // Threads & Chat
  const [threads, setThreads] = useState<ThreadSession[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [composerText, setComposerText] = useState("");
  const [activeSkillSlug, setActiveSkillSlug] = useState<string | null>(null);
  const [webSearchFallback, setWebSearchFallback] = useState(false);
  const [selectedModel, setSelectedModel] = useState<RuntimeModelOption>("gpt-6-luna");
  const [attachments, setAttachments] = useState<ComposerAttachment[]>([]);
  const [isSending, setIsSending] = useState(false);

  // Documents & RAG
  const [indexedDocs, setIndexedDocs] = useState<IngestSummary[]>([]);
  const [chunker, setChunker] = useState<ChunkerStrategy>("HybridChunker");
  const [asyncIngest, setAsyncIngest] = useState(false);
  const [ragResponse, setRagResponse] = useState<RagQueryResponse | null>(null);
  const [ragLoading, setRagLoading] = useState(false);
  const [ragError, setRagError] = useState<string | null>(null);

  // Skills
  const [skills, setSkills] = useState<SkillItem[]>([]);

  // Memory
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memoryLoading, setMemoryLoading] = useState(false);
  const [memoryStatus, setMemoryStatus] = useState<{
    type: "ok" | "err";
    text: string;
  } | null>(null);

  // Approvals & Audit
  const [approvals, setApprovals] = useState<TenantApprovalItem[]>([]);
  const [approvalsError, setApprovalsError] = useState<string | null>(null);
  const [auditData, setAuditData] = useState<AuditResponse | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);

  const tenantId = useMemo(
    () => (claims?.tenant_id ? String(claims.tenant_id) : undefined),
    [claims]
  );

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) || null,
    [threads, activeThreadId]
  );

  const formatThreadTitle = useCallback((prompt: string) => {
    const cleaned = prompt.replace(/\s+/g, " ").trim();
    if (!cleaned) return "New conversation";
    return cleaned.length > 45 ? `${cleaned.slice(0, 45).trimEnd()}…` : cleaned;
  }, []);

  const appendMessage = useCallback(
    (threadId: string, msg: Omit<ChatMessage, "id" | "createdAt">) => {
      const full: ChatMessage = {
        ...msg,
        id: makeId("msg"),
        createdAt: new Date().toISOString(),
      };
      setThreads((prev) =>
        prev.map((t) => {
          if (t.id !== threadId) return t;
          const nextTitle =
            t.title === "New conversation" && msg.role === "user"
              ? formatThreadTitle(msg.content)
              : t.title;
          return {
            ...t,
            title: nextTitle,
            updatedAt: full.createdAt,
            messages: [...t.messages, full],
          };
        })
      );
    },
    [formatThreadTitle]
  );

  const applyTokenState = useCallback((rawToken: string) => {
    const cleaned = String(rawToken || "")
      .trim()
      .replace(/^Bearer\s+/i, "");
    const decoded = cleaned ? decodeJwtPayload(cleaned) : null;
    setToken(cleaned);
    setClaims(decoded);
    if (typeof window !== "undefined") {
      if (cleaned) {
        window.sessionStorage.setItem(SESSION_TOKEN_KEY, cleaned);
      } else {
        window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
      }
    }
    return { cleaned, decoded };
  }, []);

  const refreshSkillsList = useCallback(
    async (tok: string, tid?: string) => {
      if (!tok) return;
      try {
        const res = await listSkills(tok, tid);
        setSkills(Array.isArray(res.skills) ? res.skills : []);
      } catch {
        // Keep current list on scope error
      }
    },
    []
  );

  const refreshMemoriesList = useCallback(
    async (tok: string, tid?: string, q = "") => {
      if (!tok) return;
      setMemoryLoading(true);
      try {
        const res = await listMemories(tok, tid, q, 20);
        setMemories(Array.isArray(res.memories) ? res.memories : []);
      } catch {
        // Scope may not include chat:run (e.g. approver)
      } finally {
        setMemoryLoading(false);
      }
    },
    []
  );

  const refreshApprovals = useCallback(async (tok: string, tid?: string) => {
    if (!tok) return;
    try {
      const res = await listTenantPendingApprovals(tok, tid, 50);
      setApprovals(Array.isArray(res.approvals) ? res.approvals : []);
      setApprovalsError(null);
    } catch (err) {
      setApprovals([]);
      setApprovalsError(
        err instanceof CorbelApiError
          ? err.detail
          : "Requires hitl:approve scope."
      );
    }
  }, []);

  const refreshAudit = useCallback(async (tok: string, tid?: string) => {
    if (!tok) return;
    try {
      const res = await getAuditLogs(tok, tid, 40, false);
      setAuditData(res);
      setAuditError(null);
    } catch (err) {
      setAuditData(null);
      setAuditError(
        err instanceof CorbelApiError ? err.detail : "Requires audit:read scope."
      );
    }
  }, []);

  const createFreshThread = useCallback(
    async (tok: string, tid?: string, initialTitle?: string) => {
      if (!tok) return null;
      try {
        const created = await createThread(tok, tid);
        const now = new Date().toISOString();
        const session: ThreadSession = {
          id: created.thread_id,
          title: initialTitle ? formatThreadTitle(initialTitle) : "New conversation",
          createdAt: now,
          updatedAt: now,
          messages: [],
          pendingActions: [],
          workspaceDocs: [],
          workspaceWork: [],
        };
        setThreads((prev) => [session, ...prev.filter((t) => t.id !== session.id)]);
        setActiveThreadId(session.id);
        return session.id;
      } catch (err) {
        if (activeThreadId) {
          appendMessage(activeThreadId, {
            role: "error",
            content:
              err instanceof Error ? err.message : "Failed to create thread.",
          });
        }
        return null;
      }
    },
    [activeThreadId, appendMessage, formatThreadTitle]
  );

  const syncThreadMeta = useCallback(
    async (tok: string, tid: string | undefined, threadId: string) => {
      if (!tok || !threadId) return;
      try {
        const [pendingRes, filesRes] = await Promise.allSettled([
          getThreadPending(tok, tid, threadId),
          getThreadFiles(tok, tid, threadId),
        ]);

        setThreads((prev) =>
          prev.map((t) => {
            if (t.id !== threadId) return t;
            const next = { ...t };
            if (pendingRes.status === "fulfilled") {
              const p = pendingRes.value.pending;
              next.pendingActions =
                p && Array.isArray(p.pending_actions) ? p.pending_actions : [];
              next.hitlStatus = p?.status;
            }
            if (filesRes.status === "fulfilled") {
              next.workspaceDocs = filesRes.value.docs || [];
              next.workspaceWork = filesRes.value.work || [];
            }
            return next;
          })
        );
      } catch {
        // Ignore transient sync errors
      }
    },
    []
  );

  const hydrateAuthenticatedWorkspace = useCallback(
    async (tok: string, decoded: JwtClaims | null) => {
      const tid = decoded?.tenant_id ? String(decoded.tenant_id) : undefined;
      await Promise.all([
        refreshSkillsList(tok, tid),
        refreshMemoriesList(tok, tid),
        refreshApprovals(tok, tid),
        refreshAudit(tok, tid),
      ]);
    },
    [
      refreshApprovals,
      refreshAudit,
      refreshMemoriesList,
      refreshSkillsList,
    ]
  );

  // Initial bootstrap: health + sessionStorage JWT + dev-mode probe
  useEffect(() => {
    let cancelled = false;

    async function bootstrap() {
      try {
        const h = await getHealth();
        if (!cancelled && h.version) setApiVersion(h.version);
      } catch {
        // Backend may still be booting
      }

      let activeTok = "";
      let activeDecoded: JwtClaims | null = null;
      if (typeof window !== "undefined") {
        const stored = window.sessionStorage.getItem(SESSION_TOKEN_KEY);
        if (stored) {
          const res = applyTokenState(stored);
          activeTok = res.cleaned;
          activeDecoded = res.decoded;
        }
      }

      // Probe /auth/dev-token
      try {
        const minted = await mintDevToken(DEV_PERSONAS.operator);
        if (!cancelled) {
          setDevModeEnabled(true);
          if (!activeTok && minted.access_token) {
            const res = applyTokenState(minted.access_token);
            activeTok = res.cleaned;
            activeDecoded = res.decoded;
          }
        }
      } catch (err) {
        if (err instanceof CorbelApiError && err.status !== 404 && !cancelled) {
          setDevModeEnabled(true);
        }
      }

      if (!cancelled && activeTok) {
        await hydrateAuthenticatedWorkspace(activeTok, activeDecoded);
      }
    }

    bootstrap();
    return () => {
      cancelled = true;
    };
  }, [applyTokenState, hydrateAuthenticatedWorkspace]);

  // Refresh governance when Approvals & Audit drawer opens
  useEffect(() => {
    if (openDrawer === "approvals" && token) {
      refreshApprovals(token, tenantId);
      refreshAudit(token, tenantId);
    } else if (openDrawer === "memory" && token) {
      refreshMemoriesList(token, tenantId);
    } else if (openDrawer === "skills" && token) {
      refreshSkillsList(token, tenantId);
    }
  }, [
    openDrawer,
    token,
    tenantId,
    refreshApprovals,
    refreshAudit,
    refreshMemoriesList,
    refreshSkillsList,
  ]);

  // Upload & Chunk pipeline (used by both Composer + menu and Paste modal)
  const handleComposerFilesSelected = useCallback(
    async (files: FileList | File[]) => {
      const fileArr = Array.from(files);
      if (fileArr.length === 0) return;

      if (!token) {
        setAuthModalOpen(true);
        return;
      }

      let targetThreadId = activeThreadId;
      if (!targetThreadId) {
        const firstName = fileArr[0]?.name || "Uploaded document";
        targetThreadId = await createFreshThread(token, tenantId, firstName);
      }

      // 1. Immediately add 64x64 "chunking" spinner ring tiles above the input
      const pendingItems: { id: string; file: File }[] = fileArr.map((file) => ({
        id: makeId("att"),
        file,
      }));

      setAttachments((prev) => [
        ...prev,
        ...pendingItems.map(({ id, file }) => ({
          id,
          filename: file.name,
          sizeBytes: file.size,
          status: "chunking" as const,
        })),
      ]);

      // 2. Run Docling ingestion (+ optional thread workspace upload) for each file
      await Promise.all(
        pendingItems.map(async ({ id, file }) => {
          try {
            const summary = await ingestDocument(token, tenantId, file, {
              asyncMode: asyncIngest,
              chunker,
            });

            // Also mirror into active thread /docs workspace if available (non-blocking)
            if (targetThreadId) {
              uploadThreadFile(token, tenantId, targetThreadId, file, true).catch(
                () => {}
              );
            }

            setIndexedDocs((prev) => [summary, ...prev]);
            setAttachments((prev) =>
              prev.map((a) =>
                a.id === id
                  ? {
                      ...a,
                      status: "ready",
                      docId: summary.doc_id,
                      chunksIndexed: summary.chunks_indexed,
                      corpusEpoch: summary.corpus_epoch,
                      parser: summary.parser,
                    }
                  : a
              )
            );
          } catch (err) {
            const errMsg =
              err instanceof Error ? err.message : "Failed to chunk document.";
            setAttachments((prev) =>
              prev.map((a) =>
                a.id === id
                  ? {
                      ...a,
                      status: "error",
                      errorMessage: errMsg,
                    }
                  : a
              )
            );
          }
        })
      );
    },
    [activeThreadId, asyncIngest, chunker, createFreshThread, tenantId, token]
  );

  // Drawer file upload handler
  const handleDrawerIngestFiles = useCallback(
    async (files: FileList | File[], customDocId?: string) => {
      if (!token) {
        setAuthModalOpen(true);
        return;
      }
      const arr = Array.from(files);
      for (let i = 0; i < arr.length; i++) {
        const file = arr[i];
        const summary = await ingestDocument(token, tenantId, file, {
          docId: arr.length === 1 ? customDocId : undefined,
          asyncMode: asyncIngest,
          chunker,
        });
        setIndexedDocs((prev) => [summary, ...prev]);
      }
    },
    [asyncIngest, chunker, tenantId, token]
  );

  // Paste Text / URL to Chunk
  const handlePasteContentChunk = useCallback(
    async (filename: string, content: string) => {
      const file = new File([content], filename, { type: "text/plain" });
      await handleComposerFilesSelected([file]);
    },
    [handleComposerFilesSelected]
  );

  // Send chat turn
  const executeChatPrompt = useCallback(
    async (
      rawText: string,
      opts?: {
        pinnedSkill?: string | null;
        readyAttachments?: ComposerAttachment[];
        webFallback?: boolean;
      }
    ) => {
      if (!token) {
        setAuthModalOpen(true);
        return;
      }

      const readyDocs = (opts?.readyAttachments ?? []).filter(
        (a) => a.status === "ready"
      );
      const skillToUse = opts?.pinnedSkill ?? activeSkillSlug;
      const webEnabled = opts?.webFallback ?? webSearchFallback;

      const userDisplayText =
        rawText.trim() ||
        (readyDocs.length > 0
          ? `Analyze attached document(s): ${readyDocs.map((d) => d.filename).join(", ")}`
          : "");

      if (!userDisplayText) return;

      let tid = activeThreadId;
      if (!tid) {
        tid = await createFreshThread(token, tenantId, userDisplayText);
        if (!tid) return;
      }

      appendMessage(tid, {
        role: "user",
        content: userDisplayText,
        pinnedSkill: skillToUse,
        webFallbackEnabled: webEnabled,
        model: selectedModel,
        attachments: readyDocs.map((d) => ({
          filename: d.filename,
          docId: d.docId,
          chunksIndexed: d.chunksIndexed,
        })),
      });

      // Build outgoing payload referencing indexed doc_ids/filenames and web fallback flag
      const contextNotes: string[] = [];
      if (readyDocs.length > 0) {
        const docRefs = readyDocs
          .map(
            (d) =>
              `${d.filename} (doc_id=${d.docId || "indexed"}, chunks=${d.chunksIndexed ?? 0})`
          )
          .join("; ");
        contextNotes.push(`[Indexed attachments: ${docRefs}]`);
      }
      if (webEnabled) {
        contextNotes.push("[CRAG web_search_fallback: enabled]");
      }
      const messagePayload = contextNotes.length
        ? `${userDisplayText}\n\n${contextNotes.join("\n")}`
        : userDisplayText;

      setIsSending(true);
      const streamMsgId = makeId("msg");
      const streamCreatedAt = new Date().toISOString();
      let streamMsgInserted = false;

      const upsertStreamMessage = (nextContent: string) => {
        setThreads((prev) =>
          prev.map((t) => {
            if (t.id !== tid) return t;
            const exists = t.messages.some((m) => m.id === streamMsgId);
            if (!exists) {
              return {
                ...t,
                updatedAt: new Date().toISOString(),
                messages: [
                  ...t.messages,
                  {
                    id: streamMsgId,
                    role: "assistant",
                    content: nextContent,
                    model: selectedModel,
                    createdAt: streamCreatedAt,
                  },
                ],
              };
            }
            return {
              ...t,
              updatedAt: new Date().toISOString(),
              messages: t.messages.map((m) =>
                m.id === streamMsgId ? { ...m, content: nextContent } : m
              ),
            };
          })
        );
      };

      try {
        let streamedText = "";
        const outcome = await streamChat(
          token,
          tenantId,
          tid,
          {
            message: messagePayload,
            pinned_skill: skillToUse,
          },
          {
            onDelta: (delta) => {
              streamMsgInserted = true;
              streamedText += delta;
              upsertStreamMessage(streamedText);
            },
          }
        );

        if (outcome.reply && (!streamMsgInserted || outcome.reply !== streamedText)) {
          upsertStreamMessage(outcome.reply);
        }

        setThreads((prev) =>
          prev.map((t) =>
            t.id === tid
              ? {
                  ...t,
                  pendingActions:
                    outcome.status === "interrupted"
                      ? outcome.pending_actions || []
                      : [],
                  hitlStatus: outcome.status,
                }
              : t
          )
        );

        if (outcome.status === "interrupted") {
          refreshApprovals(token, tenantId);
        }
        syncThreadMeta(token, tenantId, tid);
      } catch (err) {
        const detail =
          err instanceof CorbelApiError
            ? `Chat error (${err.status}): ${err.detail}`
            : err instanceof Error
              ? err.message
              : "Chat request failed.";
        appendMessage(tid, {
          role: "error",
          content: detail,
        });
        if (err instanceof CorbelApiError && err.status === 409) {
          syncThreadMeta(token, tenantId, tid);
        }
      } finally {
        setIsSending(false);
      }
    },
    [
      activeSkillSlug,
      activeThreadId,
      appendMessage,
      createFreshThread,
      refreshApprovals,
      selectedModel,
      syncThreadMeta,
      tenantId,
      token,
      webSearchFallback,
    ]
  );

  const handleSendComposer = async () => {
    const text = composerText;
    const readyAttachments = attachments.filter((a) => a.status === "ready");
    setComposerText("");
    setAttachments([]);
    await executeChatPrompt(text, {
      pinnedSkill: activeSkillSlug,
      readyAttachments,
      webFallback: webSearchFallback,
    });
  };

  const handleRegenerate = async (assistantMsgId: string) => {
    if (!activeThread) return;
    const idx = activeThread.messages.findIndex((m) => m.id === assistantMsgId);
    if (idx <= 0) return;
    for (let i = idx - 1; i >= 0; i--) {
      if (activeThread.messages[i].role === "user") {
        const prevUser = activeThread.messages[i];
        await executeChatPrompt(prevUser.content, {
          pinnedSkill: prevUser.pinnedSkill,
          webFallback: prevUser.webFallbackEnabled,
        });
        return;
      }
    }
  };

  const handleSubmitHitl = async (
    decisions: Record<string, "approve" | "reject">
  ) => {
    if (!token || !activeThreadId) return;
    try {
      const outcome = await resumeThread(token, tenantId, activeThreadId, decisions);
      appendMessage(activeThreadId, {
        role: "system",
        content: `HITL decisions submitted: ${Object.entries(decisions)
          .map(([k, v]) => `${k}=${v}`)
          .join(", ")}`,
      });
      if (outcome.reply) {
        appendMessage(activeThreadId, {
          role: "assistant",
          content: outcome.reply,
        });
      }
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThreadId
            ? {
                ...t,
                pendingActions:
                  outcome.status === "interrupted"
                    ? outcome.pending_actions || []
                    : [],
                hitlStatus: outcome.status,
              }
            : t
        )
      );
      refreshApprovals(token, tenantId);
      refreshAudit(token, tenantId);
    } catch (err) {
      appendMessage(activeThreadId, {
        role: "error",
        content:
          err instanceof CorbelApiError
            ? `HITL resume denied (${err.status}): ${err.detail}`
            : "HITL resume failed.",
      });
    }
  };

  const handleAbortHitl = async () => {
    if (!token || !activeThreadId) return;
    try {
      const outcome = await abortThread(token, tenantId, activeThreadId);
      appendMessage(activeThreadId, {
        role: "system",
        content: outcome.reply || "Thread pending actions aborted.",
      });
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThreadId
            ? { ...t, pendingActions: [], hitlStatus: "aborted" }
            : t
        )
      );
      refreshApprovals(token, tenantId);
    } catch (err) {
      appendMessage(activeThreadId, {
        role: "error",
        content:
          err instanceof CorbelApiError
            ? `Abort failed (${err.status}): ${err.detail}`
            : "Abort failed.",
      });
    }
  };

  const handleSelectThread = async (tid: string) => {
    setActiveThreadId(tid);
    if (token) {
      await syncThreadMeta(token, tenantId, tid);
    }
  };

  const handleRenameThread = (tid: string, newTitle: string) => {
    setThreads((prev) =>
      prev.map((t) => (t.id === tid ? { ...t, title: newTitle } : t))
    );
  };

  const handleDeleteThread = (tid: string) => {
    if (token) {
      deleteThread(token, tenantId, tid).catch(() => {});
    }
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== tid);
      if (activeThreadId === tid) {
        setActiveThreadId(null);
      }
      return next;
    });
  };

  const handleRunRagQuery = async (query: string, topK: number) => {
    if (!token) {
      setAuthModalOpen(true);
      return;
    }
    setRagLoading(true);
    setRagError(null);
    try {
      const data = await queryRag(token, tenantId, query, topK);
      setRagResponse(data);
    } catch (err) {
      setRagError(
        err instanceof CorbelApiError ? err.detail : "RAG query failed."
      );
    } finally {
      setRagLoading(false);
    }
  };

  const handleSaveMemory = async (namespace: MemoryNamespace, content: string) => {
    if (!token) {
      setAuthModalOpen(true);
      return;
    }
    setMemoryStatus(null);
    try {
      const saved = await saveMemory(token, tenantId, namespace, content);
      setMemoryStatus({
        type: "ok",
        text: `Saved redacted memory (${saved.namespace}): ${saved.content}`,
      });
      await refreshMemoriesList(token, tenantId);
      if (activeThreadId) {
        appendMessage(activeThreadId, {
          role: "system",
          content: `Saved long-term memory in '${saved.namespace}' (PII-redacted).`,
        });
      }
    } catch (err) {
      setMemoryStatus({
        type: "err",
        text: err instanceof CorbelApiError ? err.detail : "Failed to save memory.",
      });
      throw err;
    }
  };

  const handleCreateSkill = async (payload: {
    name: string;
    description: string;
    instructions: string;
    allowed_tools: string[];
    visibility: "personal" | "tenant";
  }) => {
    if (!token) {
      setAuthModalOpen(true);
      throw new Error("Authenticate first before creating a skill.");
    }
    const created = await createSkill(token, tenantId, payload);
    await refreshSkillsList(token, tenantId);
    setActiveSkillSlug(created.name);
    if (activeThreadId) {
      appendMessage(activeThreadId, {
        role: "system",
        content: `Created & attached skill /${created.name} (${created.visibility}).`,
      });
    }
  };

  const handleImportSkill = async (
    file: File,
    visibility: "personal" | "tenant"
  ) => {
    if (!token) {
      setAuthModalOpen(true);
      return;
    }
    const imported = await importSkillBundle(token, tenantId, file, visibility);
    await refreshSkillsList(token, tenantId);
    if (activeThreadId) {
      appendMessage(activeThreadId, {
        role: "system",
        content: `Imported skill /${imported.name} (${imported.visibility}).`,
      });
    }
  };

  const handleConnectRagMcp = async () => {
    if (!token) {
      setAuthModalOpen(true);
      return;
    }
    try {
      const res = await connectMcpServer(token, tenantId, "rag");
      if (activeThreadId) {
        appendMessage(activeThreadId, {
          role: "system",
          content: `Connected tenant-isolated MCP server "${res.server}" (${res.tools.length} tools).`,
        });
      }
    } catch (err) {
      if (activeThreadId) {
        appendMessage(activeThreadId, {
          role: "error",
          content:
            err instanceof CorbelApiError
              ? `MCP connect denied (${err.status}): ${err.detail}`
              : "MCP connect failed.",
        });
      }
    }
  };

  const displayTenant = String(claims?.tenant_id || "—");
  const displayUser = String(claims?.sub || claims?.user_id || "unauthenticated");

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-slate-900">
      {/* Left Collapsible Sidebar */}
      <CorbelSidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((prev) => !prev)}
        threads={threads}
        activeThreadId={activeThreadId}
        onSelectThread={handleSelectThread}
        onNewChat={() => {
          setActiveThreadId(null);
          setComposerText("");
          setAttachments([]);
        }}
        onRenameThread={handleRenameThread}
        onDeleteThread={handleDeleteThread}
        skills={skills}
        activeSkillSlug={activeSkillSlug}
        onAttachSkill={(slug) =>
          setActiveSkillSlug((curr) => (curr === slug ? null : slug))
        }
        onOpenNewSkill={() => {
          setSkillPrefillSlug("");
          setSkillModalOpen(true);
        }}
        onOpenDrawer={(drawer) => setOpenDrawer(drawer)}
        onOpenAuthModal={() => setAuthModalOpen(true)}
        pendingApprovalsCount={approvals.length}
        indexedDocsCount={indexedDocs.length}
        memoriesCount={memories.length}
        claims={claims}
        hasToken={Boolean(token)}
      />

      {/* Right Main Chat Workspace */}
      <main className="relative flex flex-1 flex-col overflow-hidden bg-white">
        {/* Top Utility Bar */}
        <header
          data-no-print="true"
          className="flex h-13 shrink-0 items-center justify-between gap-3 border-b border-slate-100 bg-white/90 px-5 backdrop-blur-xs"
        >
          <div className="flex min-w-0 items-center gap-2 overflow-x-auto">
            <Badge variant="default" className="font-mono">
              Tenant: {displayTenant}
            </Badge>
            <Badge variant="default" className="font-mono">
              User: {displayUser}
            </Badge>
            <button
              type="button"
              onClick={() => setAuthModalOpen(true)}
              className="cursor-pointer"
            >
              <Badge variant={token ? "emerald" : "amber"}>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    token ? "bg-emerald-500" : "bg-amber-500"
                  }`}
                />
                {token ? "JWT Active" : "Authenticate"}
              </Badge>
            </button>
            <span className="hidden font-mono text-[11px] text-slate-400 lg:inline">
              API v{apiVersion}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => window.print()}
              className="h-8 rounded-full px-3 text-xs"
            >
              <Download className="h-3.5 w-3.5 text-slate-500" />
              <span className="hidden sm:inline">Export to PDF</span>
            </Button>

            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label="Workspace options"
                  className="h-8 w-8 rounded-full"
                >
                  <MoreVertical className="h-4 w-4 text-slate-500" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-52">
                <DropdownMenuItem onClick={() => setAuthModalOpen(true)}>
                  <KeyRound className="h-3.5 w-3.5 text-slate-500" />
                  <span>Auth &amp; Tenant Settings</span>
                </DropdownMenuItem>
                <DropdownMenuItem onClick={() => setOpenDrawer("approvals")}>
                  <ShieldCheck className="h-3.5 w-3.5 text-amber-600" />
                  <span>Approvals &amp; Audit</span>
                </DropdownMenuItem>
                <DropdownMenuItem onClick={handleConnectRagMcp}>
                  <Plug className="h-3.5 w-3.5 text-sky-600" />
                  <span>Connect RAG MCP Server</span>
                </DropdownMenuItem>
                <DropdownMenuItem
                  onClick={() => {
                    if (token) {
                      refreshApprovals(token, tenantId);
                      refreshAudit(token, tenantId);
                      refreshSkillsList(token, tenantId);
                      refreshMemoriesList(token, tenantId);
                    }
                  }}
                >
                  <RefreshCw className="h-3.5 w-3.5 text-slate-500" />
                  <span>Sync Tenant State</span>
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  disabled={!activeThreadId}
                  onClick={() => {
                    if (!activeThreadId) return;
                    setThreads((prev) =>
                      prev.map((t) =>
                        t.id === activeThreadId ? { ...t, messages: [] } : t
                      )
                    );
                  }}
                  className="text-red-600 focus:bg-red-50 focus:text-red-700"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Clear Thread Messages</span>
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </header>

        {/* Centered Message Stream + OpenUI Generative Rendering */}
        <ChatStream
          messages={activeThread?.messages ?? []}
          pendingActions={activeThread?.pendingActions ?? []}
          hitlStatus={activeThread?.hitlStatus}
          isSending={isSending}
          onRegenerate={handleRegenerate}
          onSubmitHitlDecisions={handleSubmitHitl}
          onAbortHitl={handleAbortHitl}
          onQuickPrompt={(prompt) => {
            setComposerText(prompt);
          }}
          onOpenUiAction={(ev) => {
            if (activeThreadId && ev) {
              appendMessage(activeThreadId, {
                role: "system",
                content: `OpenUI action triggered: ${JSON.stringify(ev)}`,
              });
            }
          }}
        />

        {/* Bottom Floating Chat Composer Card */}
        <SlashComposer
          value={composerText}
          onChange={setComposerText}
          onSend={handleSendComposer}
          disabled={!token}
          isSending={isSending}
          skills={skills}
          activeSkillSlug={activeSkillSlug}
          onSelectSkill={setActiveSkillSlug}
          onOpenCreateSkill={(prefill = "") => {
            setSkillPrefillSlug(prefill);
            setSkillModalOpen(true);
          }}
          attachments={attachments}
          onFilesSelected={handleComposerFilesSelected}
          onRemoveAttachment={(id) =>
            setAttachments((prev) => prev.filter((a) => a.id !== id))
          }
          onOpenPasteModal={() => setPasteModalOpen(true)}
          onOpenInspectChunks={() => setOpenDrawer("docs")}
          onOpenQuickMemory={() => setQuickMemoryModalOpen(true)}
          webSearchFallback={webSearchFallback}
          onToggleWebSearchFallback={() => setWebSearchFallback((prev) => !prev)}
          selectedModel={selectedModel}
          onSelectModel={setSelectedModel}
        />
      </main>

      {/* Slide-Over Module Sheets (Docs & RAG, Memory, Approvals & Audit, Skills) */}
      <WorkspaceSheets
        openDrawer={openDrawer}
        onClose={() => setOpenDrawer(null)}
        indexedDocs={indexedDocs}
        chunker={chunker}
        onChangeChunker={setChunker}
        asyncIngest={asyncIngest}
        onChangeAsyncIngest={setAsyncIngest}
        onIngestFiles={handleDrawerIngestFiles}
        ragResponse={ragResponse}
        ragLoading={ragLoading}
        ragError={ragError}
        onRunRagQuery={handleRunRagQuery}
        memories={memories}
        memoryLoading={memoryLoading}
        memoryStatus={memoryStatus}
        onSearchMemories={(q) => refreshMemoriesList(token, tenantId, q)}
        onSaveMemory={handleSaveMemory}
        approvals={approvals}
        approvalsError={approvalsError}
        auditData={auditData}
        auditError={auditError}
        onRefreshGovernance={async () => {
          await Promise.all([
            refreshApprovals(token, tenantId),
            refreshAudit(token, tenantId),
          ]);
        }}
        onInspectApprovalThread={(item) => {
          setThreads((prev) => {
            const exists = prev.some((t) => t.id === item.thread_id);
            if (exists) {
              return prev.map((t) =>
                t.id === item.thread_id
                  ? {
                      ...t,
                      pendingActions: item.pending_actions || [],
                      hitlStatus: item.status || "pending",
                    }
                  : t
              );
            }
            const now = new Date().toISOString();
            return [
              {
                id: item.thread_id,
                title: `Approval · ${item.thread_id.slice(0, 12)}`,
                createdAt: now,
                updatedAt: now,
                messages: [],
                pendingActions: item.pending_actions || [],
                hitlStatus: item.status || "pending",
                workspaceDocs: [],
                workspaceWork: [],
              },
              ...prev,
            ];
          });
          setActiveThreadId(item.thread_id);
        }}
        skills={skills}
        onAttachSkill={(slug) => setActiveSkillSlug(slug)}
        onOpenNewSkill={() => {
          setSkillPrefillSlug("");
          setSkillModalOpen(true);
        }}
        onImportSkillFile={handleImportSkill}
      />

      {/* Modals */}
      <AuthTenantModal
        open={authModalOpen}
        onOpenChange={setAuthModalOpen}
        token={token}
        claims={claims}
        devModeEnabled={devModeEnabled}
        onApplyJwt={async (rawJwt) => {
          const { cleaned, decoded } = applyTokenState(rawJwt);
          if (cleaned) {
            await hydrateAuthenticatedWorkspace(cleaned, decoded);
          }
        }}
        onClearJwt={() => {
          applyTokenState("");
        }}
        onMintDevToken={async (payload) => {
          const minted = await mintDevToken(payload);
          const { cleaned, decoded } = applyTokenState(minted.access_token);
          await hydrateAuthenticatedWorkspace(cleaned, decoded);
        }}
      />

      <SkillBuilderModal
        open={skillModalOpen}
        onOpenChange={setSkillModalOpen}
        initialSlug={skillPrefillSlug}
        onCreateSkill={handleCreateSkill}
      />

      <PasteChunkModal
        open={pasteModalOpen}
        onOpenChange={setPasteModalOpen}
        chunker={chunker}
        onSubmitPastedContent={handlePasteContentChunk}
      />

      <QuickMemoryModal
        open={quickMemoryModalOpen}
        onOpenChange={setQuickMemoryModalOpen}
        onSaveMemory={handleSaveMemory}
      />
    </div>
  );
}
