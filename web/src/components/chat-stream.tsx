"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileText,
  Globe,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { OpenUiMessageRenderer } from "./openui-message-renderer";
import type { ChatMessage, PendingAction } from "@/lib/corbel-types";

interface HitlApprovalCardProps {
  actions: PendingAction[];
  statusLabel?: string;
  onSubmitDecisions: (decisions: Record<string, "approve" | "reject">) => Promise<void>;
  onAbort: () => Promise<void>;
}

function HitlApprovalCard({
  actions,
  statusLabel = "interrupted",
  onSubmitDecisions,
  onAbort,
}: HitlApprovalCardProps) {
  const [decisions, setDecisions] = useState<Record<string, "approve" | "reject">>(() => {
    const init: Record<string, "approve" | "reject"> = {};
    actions.forEach((a) => {
      init[a.action_id] = "approve";
    });
    return init;
  });
  const [busy, setBusy] = useState(false);

  const setAll = (val: "approve" | "reject") => {
    const next: Record<string, "approve" | "reject"> = {};
    actions.forEach((a) => {
      next[a.action_id] = val;
    });
    setDecisions(next);
  };

  const handleSubmit = async () => {
    setBusy(true);
    try {
      await onSubmitDecisions(decisions);
    } finally {
      setBusy(false);
    }
  };

  const handleAbort = async () => {
    setBusy(true);
    try {
      await onAbort();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="my-3 rounded-2xl border border-amber-200 bg-amber-50/60 p-4 space-y-3 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 text-amber-600" />
          <span className="text-xs font-semibold text-amber-900">
            Human-in-the-Loop Approval Required
          </span>
          <Badge variant="amber">{statusLabel}</Badge>
        </div>
        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => setAll("approve")}
            className="h-7 bg-white text-[11px]"
          >
            Approve All
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => setAll("reject")}
            className="h-7 bg-white text-[11px]"
          >
            Reject All
          </Button>
        </div>
      </div>

      <div className="space-y-2">
        {actions.map((action) => {
          const choice = decisions[action.action_id] || "approve";
          return (
            <div
              key={action.action_id}
              className="rounded-xl border border-amber-200/80 bg-white p-3 space-y-2"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs font-semibold text-slate-900">
                    {action.tool_name}
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">
                    {action.action_id}
                  </span>
                </div>
                <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      setDecisions((prev) => ({ ...prev, [action.action_id]: "approve" }))
                    }
                    className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                      choice === "approve"
                        ? "bg-emerald-600 text-white shadow-2xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <CheckCircle2 className="h-3 w-3" />
                    Approve
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      setDecisions((prev) => ({ ...prev, [action.action_id]: "reject" }))
                    }
                    className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                      choice === "reject"
                        ? "bg-red-600 text-white shadow-2xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    <XCircle className="h-3 w-3" />
                    Reject
                  </button>
                </div>
              </div>
              <pre className="overflow-x-auto rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-700 border border-slate-100">
                {JSON.stringify(action.arguments || {}, null, 2)}
              </pre>
            </div>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={busy}
          onClick={handleAbort}
          className="border-red-200 bg-white text-red-600 hover:bg-red-50 hover:text-red-700"
        >
          Abort Thread
        </Button>
        <Button type="button" size="sm" disabled={busy} onClick={handleSubmit}>
          {busy ? "Resuming..." : "Submit Decisions & Resume"}
        </Button>
      </div>
    </div>
  );
}

interface ChatStreamProps {
  messages: ChatMessage[];
  pendingActions: PendingAction[];
  hitlStatus?: string;
  isSending: boolean;
  onRegenerate: (messageId: string) => void;
  onSubmitHitlDecisions: (decisions: Record<string, "approve" | "reject">) => Promise<void>;
  onAbortHitl: () => Promise<void>;
  onOpenUiAction?: (event: unknown) => void;
  onQuickPrompt?: (prompt: string) => void;
}

export function ChatStream({
  messages,
  pendingActions,
  hitlStatus,
  isSending,
  onRegenerate,
  onSubmitHitlDecisions,
  onAbortHitl,
  onOpenUiAction,
  onQuickPrompt,
}: ChatStreamProps) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, pendingActions.length, isSending]);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  if (messages.length === 0 && pendingActions.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-6 pb-20 text-center">
        <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-slate-900 text-lg font-bold text-white shadow-sm">
          C
        </div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
          What can Corbel help you govern today?
        </h1>
        <p className="mt-2 max-w-md text-sm text-slate-500">
          Upload documents for Docling Hybrid RAG, invoke saved skills with{" "}
          <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs text-slate-700">
            /
          </code>
          , or execute audited workflows with Human-in-the-Loop approvals.
        </p>

        <div className="mt-6 grid w-full max-w-2xl grid-cols-1 gap-2.5 sm:grid-cols-3 text-left">
          {[
            {
              title: "Query Tenant Corpus",
              desc: "Search indexed Docling chunks with hybrid dense + BM25 RRF",
              prompt: "Search our indexed tenant documents and summarize key findings with citations.",
            },
            {
              title: "Compliance Review",
              desc: "Run an audited policy check with HITL approval gates",
              prompt: "Audit our latest uploaded policy document for missing compliance controls.",
            },
            {
              title: "Recall Org Rules",
              desc: "Apply redacted long-term memory rules to this task",
              prompt: "List my active org_rules and profile preferences from long-term memory.",
            },
          ].map((card) => (
            <button
              key={card.title}
              type="button"
              onClick={() => onQuickPrompt?.(card.prompt)}
              className="rounded-2xl border border-slate-200 bg-white p-3.5 transition-all hover:border-slate-300 hover:bg-slate-50/70 hover:shadow-xs cursor-pointer"
            >
              <div className="text-xs font-semibold text-slate-900">{card.title}</div>
              <div className="mt-1 text-[11px] leading-relaxed text-slate-500">
                {card.desc}
              </div>
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto px-4 pt-6 pb-44">
      <div className="mx-auto max-w-3xl space-y-6">
        {messages.map((msg) => {
          if (msg.role === "user") {
            return (
              <div key={msg.id} className="flex flex-col items-end gap-1.5">
                {(msg.pinnedSkill ||
                  (msg.attachments && msg.attachments.length > 0) ||
                  msg.webFallbackEnabled) && (
                  <div className="flex flex-wrap justify-end gap-1.5">
                    {msg.pinnedSkill && (
                      <Badge variant="violet" className="font-mono">
                        <Sparkles className="h-3 w-3" />/{msg.pinnedSkill}
                      </Badge>
                    )}
                    {msg.webFallbackEnabled && (
                      <Badge variant="sky">
                        <Globe className="h-3 w-3" />
                        Web fallback
                      </Badge>
                    )}
                    {msg.attachments?.map((att, idx) => (
                      <Badge key={`${att.filename}-${idx}`} variant="default">
                        <FileText className="h-3 w-3 text-slate-500" />
                        <span>{att.filename}</span>
                        {att.chunksIndexed !== undefined && (
                          <span className="text-slate-400">
                            ({att.chunksIndexed} chunks)
                          </span>
                        )}
                      </Badge>
                    ))}
                  </div>
                )}

                <div className="max-w-[82%] rounded-3xl rounded-br-lg bg-slate-900 px-4 py-2.5 text-[14.5px] leading-relaxed text-white shadow-xs whitespace-pre-wrap break-words">
                  {msg.content}
                </div>
              </div>
            );
          }

          if (msg.role === "system") {
            return (
              <div key={msg.id} className="flex justify-center">
                <div className="rounded-full border border-slate-200 bg-slate-50 px-3.5 py-1 text-xs text-slate-500">
                  {msg.content}
                </div>
              </div>
            );
          }

          if (msg.role === "error") {
            return (
              <div key={msg.id} className="flex justify-center">
                <div className="flex items-start gap-2 rounded-2xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700 max-w-2xl">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
                  <span className="whitespace-pre-wrap">{msg.content}</span>
                </div>
              </div>
            );
          }

          // Assistant message
          return (
            <div key={msg.id} className="group flex items-start gap-3">
              <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-[11px] font-bold text-white shadow-2xs">
                C
              </div>
              <div className="min-w-0 flex-1 space-y-2">
                <OpenUiMessageRenderer
                  content={msg.content}
                  explicitOpenUi={msg.openuiResponse}
                  onAction={onOpenUiAction}
                />

                {/* Inline RAG Citations if present */}
                {msg.ragCitations && msg.ragCitations.length > 0 && (
                  <div className="mt-3 rounded-2xl border border-slate-200 bg-slate-50/70 p-3 space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Grounded Citations ({msg.ragCitations.length})
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {msg.ragCitations.map((c, idx) => (
                        <div
                          key={`${c.doc_id || "cit"}-${idx}`}
                          className="rounded-xl border border-slate-200 bg-white p-2.5 text-xs space-y-1"
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-mono text-[11px] font-semibold text-slate-800 truncate">
                              {c.doc_id || "doc"} · p.{c.page ?? 0}
                            </span>
                            <Badge variant={c.source === "web" ? "amber" : "sky"}>
                              {c.source === "web" ? "web" : "corpus"}
                            </Badge>
                          </div>
                          <p className="line-clamp-3 text-[11.5px] text-slate-600">
                            {c.text}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Compact Action Row */}
                <div
                  data-no-print="true"
                  className="flex items-center gap-1 pt-0.5 text-slate-400"
                >
                  <button
                    type="button"
                    onClick={() => handleCopy(msg.id, msg.content)}
                    className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
                  >
                    {copiedId === msg.id ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-600" />
                        <span className="text-emerald-700">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => onRegenerate(msg.id)}
                    className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Regenerate</span>
                  </button>
                </div>
              </div>
            </div>
          );
        })}

        {/* Active HITL Approval Card */}
        {pendingActions.length > 0 && (
          <HitlApprovalCard
            actions={pendingActions}
            statusLabel={hitlStatus}
            onSubmitDecisions={onSubmitHitlDecisions}
            onAbort={onAbortHitl}
          />
        )}

        {/* Thinking Indicator */}
        {isSending && (
          <div className="flex items-center gap-3">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-[11px] font-bold text-white">
              C
            </div>
            <div className="inline-flex items-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-600">
              <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-300 border-t-slate-800" />
              <span>Corbel is executing governed turn...</span>
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
