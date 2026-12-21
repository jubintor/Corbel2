"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Brain,
  Check,
  Database,
  FileText,
  Filter,
  MessageSquare,
  MoreVertical,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { JwtClaims, SkillItem, ThreadSession } from "@/lib/corbel-types";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Badge } from "@/components/ui/badge";

export type DrawerKey = "docs" | "memory" | "approvals" | "skills" | null;

interface CorbelSidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  threads: ThreadSession[];
  activeThreadId: string | null;
  onSelectThread: (threadId: string) => void;
  onNewChat: () => void;
  onRenameThread: (threadId: string, newTitle: string) => void;
  onDeleteThread: (threadId: string) => void;
  skills: SkillItem[];
  activeSkillSlug: string | null;
  onAttachSkill: (slug: string) => void;
  onOpenNewSkill: () => void;
  onOpenDrawer: (drawer: DrawerKey) => void;
  onOpenAuthModal: () => void;
  pendingApprovalsCount: number;
  indexedDocsCount: number;
  memoriesCount: number;
  claims: JwtClaims | null;
  hasToken: boolean;
}

export function CorbelSidebar({
  collapsed,
  onToggleCollapse,
  threads,
  activeThreadId,
  onSelectThread,
  onNewChat,
  onRenameThread,
  onDeleteThread,
  skills,
  activeSkillSlug,
  onAttachSkill,
  onOpenNewSkill,
  onOpenDrawer,
  onOpenAuthModal,
  pendingApprovalsCount,
  indexedDocsCount,
  memoriesCount,
  claims,
  hasToken,
}: CorbelSidebarProps) {
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [filterPendingOnly, setFilterPendingOnly] = useState(false);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const searchInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (collapsed) onToggleCollapse();
        setSearchOpen(true);
        setTimeout(() => searchInputRef.current?.focus(), 40);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [collapsed, onToggleCollapse]);

  const filteredThreads = threads.filter((t) => {
    // Hide untouched empty "New conversation" threads unless currently active or holding pending approvals
    const isEmptyDefault =
      t.messages.length === 0 &&
      t.title === "New conversation" &&
      t.pendingActions.length === 0;
    if (isEmptyDefault && t.id !== activeThreadId) return false;

    if (filterPendingOnly && t.pendingActions.length === 0) return false;
    if (!searchQuery.trim()) return true;
    const q = searchQuery.toLowerCase();
    return (
      t.title.toLowerCase().includes(q) ||
      t.id.toLowerCase().includes(q) ||
      t.messages.some((m) => m.content.toLowerCase().includes(q))
    );
  });

  const tenantId = String(claims?.tenant_id || "acme-corp");
  const rawUser = String(claims?.sub || claims?.user_id || "");
  const displayUser = rawUser
    ? rawUser === "operator-1"
      ? "Jubin Roy"
      : rawUser
    : hasToken
      ? "Authenticated"
      : "Unauthenticated";
  const scopes = Array.isArray(claims?.scopes) ? claims.scopes : [];
  const roleLabel = scopes.includes("skills:admin")
    ? "Admin"
    : scopes.includes("hitl:approve")
      ? "Approver"
      : scopes.includes("docs:write")
        ? "Operator"
        : scopes.length > 0
          ? "Analyst"
          : "No JWT";

  const avatarInitials = displayUser
    .split(/[\s-_]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() || "")
    .join("") || "CR";

  const startRename = (thread: ThreadSession) => {
    setRenamingId(thread.id);
    setRenameDraft(thread.title);
  };

  const commitRename = () => {
    if (renamingId && renameDraft.trim()) {
      onRenameThread(renamingId, renameDraft.trim());
    }
    setRenamingId(null);
  };

  if (collapsed) {
    return (
      <aside className="flex h-full w-[56px] shrink-0 flex-col items-center border-r border-slate-200/80 bg-[#F8FAFC] py-3 transition-all duration-200">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Expand sidebar"
          className="mb-3 flex h-9 w-9 items-center justify-center rounded-xl text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
        >
          <PanelLeftOpen className="h-4 w-4" />
        </button>

        <button
          type="button"
          onClick={onNewChat}
          title="New chat"
          className="mb-1.5 flex h-9 w-9 items-center justify-center rounded-xl bg-white border border-slate-200 text-slate-700 shadow-2xs transition-colors hover:bg-slate-100 cursor-pointer"
        >
          <Plus className="h-4 w-4" />
        </button>

        <button
          type="button"
          onClick={onOpenNewSkill}
          title="New skill"
          className="mb-4 flex h-9 w-9 items-center justify-center rounded-xl text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
        >
          <Sparkles className="h-4 w-4" />
        </button>

        <div className="my-1 h-px w-7 bg-slate-200" />

        <div className="mt-2 flex flex-col items-center gap-1.5">
          <button
            type="button"
            onClick={() => onOpenDrawer("docs")}
            title="Documents & RAG"
            className="flex h-9 w-9 items-center justify-center rounded-xl text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
          >
            <FileText className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => onOpenDrawer("memory")}
            title="Long-Term Memory"
            className="flex h-9 w-9 items-center justify-center rounded-xl text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
          >
            <Brain className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => onOpenDrawer("approvals")}
            title="Approvals & Audit"
            className="relative flex h-9 w-9 items-center justify-center rounded-xl text-slate-600 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
          >
            <ShieldCheck className="h-4 w-4" />
            {pendingApprovalsCount > 0 && (
              <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-amber-500 ring-2 ring-[#F8FAFC]" />
            )}
          </button>
        </div>

        <div className="mt-auto flex flex-col items-center gap-2">
          <button
            type="button"
            onClick={onOpenAuthModal}
            title={`Auth & Tenant Settings (${displayUser} · ${tenantId})`}
            className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white shadow-xs transition-opacity hover:opacity-90 cursor-pointer"
          >
            {avatarInitials}
          </button>
        </div>
      </aside>
    );
  }

  return (
    <aside className="flex h-full w-[268px] shrink-0 flex-col border-r border-slate-200/80 bg-[#F8FAFC] transition-all duration-200 select-none">
      {/* Top Header */}
      <div className="flex items-center justify-between px-3.5 pt-3.5 pb-2">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-slate-900 text-xs font-bold text-white shadow-xs">
            C
          </div>
          <div className="flex items-baseline gap-1.5">
            <span className="text-[14px] font-semibold tracking-tight text-slate-900">
              Corbel
            </span>
            <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600">
              v17
            </span>
          </div>
        </div>
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={() => {
              setSearchOpen((prev) => !prev);
              setTimeout(() => searchInputRef.current?.focus(), 40);
            }}
            title="Search threads (⌘K)"
            className={cn(
              "flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer",
              searchOpen && "bg-slate-200/80 text-slate-900"
            )}
          >
            <Search className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Collapse sidebar"
            className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer"
          >
            <PanelLeftClose className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Inline Session Search */}
      {searchOpen && (
        <div className="px-3 pb-2">
          <div className="relative flex items-center">
            <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              ref={searchInputRef}
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search sessions..."
              className="h-8 w-full rounded-lg border border-slate-200 bg-white pl-8 pr-7 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-400 focus:outline-none"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                className="absolute right-2 text-slate-400 hover:text-slate-600 cursor-pointer"
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Primary Action Buttons */}
      <div className="flex flex-col gap-1 px-2.5 py-1.5">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2.5 rounded-xl bg-white px-3 py-2 text-[13px] font-medium text-slate-800 border border-slate-200/90 shadow-2xs transition-colors hover:bg-slate-50 hover:border-slate-300 cursor-pointer"
        >
          <Plus className="h-4 w-4 text-slate-600" />
          <span>New chat</span>
        </button>
        <button
          type="button"
          onClick={onOpenNewSkill}
          className="flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-[13px] font-medium text-slate-600 transition-colors hover:bg-slate-200/60 hover:text-slate-900 cursor-pointer"
        >
          <Sparkles className="h-4 w-4 text-violet-600" />
          <span>New skill</span>
        </button>
      </div>

      {/* Scrollable Middle Area */}
      <div className="flex-1 overflow-y-auto px-2.5 py-2 space-y-4">
        {/* Pinned Skills */}
        <div>
          <div className="flex items-center justify-between px-2 pb-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Skills
            </span>
            <button
              type="button"
              onClick={() => onOpenDrawer("skills")}
              className="text-[11px] font-medium text-slate-500 hover:text-slate-900 transition-colors cursor-pointer"
            >
              Manage all
            </button>
          </div>
          {skills.length === 0 ? (
            <button
              type="button"
              onClick={onOpenNewSkill}
              className="w-full rounded-xl border border-dashed border-slate-200 px-3 py-2 text-left text-xs text-slate-500 hover:border-slate-300 hover:bg-white transition-colors cursor-pointer"
            >
              + Create your first skill playbook
            </button>
          ) : (
            <div className="flex flex-wrap gap-1.5 px-1">
              {skills.slice(0, 6).map((skill) => {
                const active = activeSkillSlug === skill.name;
                return (
                  <button
                    key={skill.skill_id}
                    type="button"
                    onClick={() => onAttachSkill(skill.name)}
                    title={skill.description}
                    className={cn(
                      "inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer",
                      active
                        ? "border-violet-300 bg-violet-100 text-violet-900"
                        : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50"
                    )}
                  >
                    <span className="font-mono text-violet-600">/</span>
                    <span className="max-w-[120px] truncate">{skill.name}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Workspace Modules */}
        <div>
          <div className="px-2 pb-1">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Workspace
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <button
              type="button"
              onClick={() => onOpenDrawer("docs")}
              className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-200/60 hover:text-slate-900 cursor-pointer"
            >
              <span className="flex items-center gap-2.5">
                <Database className="h-4 w-4 text-sky-600" />
                <span>Documents &amp; RAG</span>
              </span>
              {indexedDocsCount > 0 && (
                <span className="rounded-full bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                  {indexedDocsCount}
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={() => onOpenDrawer("memory")}
              className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-200/60 hover:text-slate-900 cursor-pointer"
            >
              <span className="flex items-center gap-2.5">
                <Brain className="h-4 w-4 text-emerald-600" />
                <span>Long-Term Memory</span>
              </span>
              {memoriesCount > 0 && (
                <span className="rounded-full bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                  {memoriesCount}
                </span>
              )}
            </button>

            <button
              type="button"
              onClick={() => onOpenDrawer("approvals")}
              className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-200/60 hover:text-slate-900 cursor-pointer"
            >
              <span className="flex items-center gap-2.5">
                <ShieldCheck className="h-4 w-4 text-amber-600" />
                <span>Approvals &amp; Audit</span>
              </span>
              {pendingApprovalsCount > 0 && (
                <Badge variant="amber" className="px-1.5 py-0 text-[10px]">
                  {pendingApprovalsCount}
                </Badge>
              )}
            </button>
          </div>
        </div>

        {/* Session History */}
        <div>
          <div className="flex items-center justify-between px-2 pb-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Threads
            </span>
            <button
              type="button"
              onClick={() => setFilterPendingOnly((prev) => !prev)}
              title={
                filterPendingOnly
                  ? "Showing threads with pending approvals"
                  : "Filter: All threads"
              }
              className={cn(
                "inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors cursor-pointer",
                filterPendingOnly
                  ? "bg-amber-100 text-amber-800"
                  : "text-slate-500 hover:bg-slate-200/70 hover:text-slate-800"
              )}
            >
              <span>{filterPendingOnly ? "Pending" : "All"}</span>
              <Filter className="h-3 w-3" />
            </button>
          </div>

          <div className="flex flex-col gap-0.5">
            {filteredThreads.length === 0 ? (
              <div className="px-2.5 py-3 text-xs text-slate-400 italic">
                No conversations yet
              </div>
            ) : (
              filteredThreads.map((thread) => {
                const isActive = thread.id === activeThreadId;
                const isRenaming = renamingId === thread.id;

                return (
                  <div
                    key={thread.id}
                    className={cn(
                      "group relative flex items-center justify-between rounded-xl px-2.5 py-2 text-[13px] transition-colors",
                      isActive
                        ? "bg-slate-200/80 font-medium text-slate-900"
                        : "text-slate-600 hover:bg-slate-200/50 hover:text-slate-900"
                    )}
                  >
                    {isRenaming ? (
                      <div className="flex flex-1 items-center gap-1">
                        <input
                          type="text"
                          value={renameDraft}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") commitRename();
                            if (e.key === "Escape") setRenamingId(null);
                          }}
                          autoFocus
                          className="h-6 flex-1 rounded border border-slate-300 bg-white px-1.5 text-xs text-slate-900 focus:outline-none"
                        />
                        <button
                          type="button"
                          onClick={commitRename}
                          className="rounded p-0.5 text-emerald-600 hover:bg-emerald-50 cursor-pointer"
                        >
                          <Check className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={() => onSelectThread(thread.id)}
                          className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                        >
                          <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                          <span className="truncate">{thread.title}</span>
                          {thread.pendingActions.length > 0 && (
                            <span
                              title="Pending HITL approval"
                              className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500"
                            />
                          )}
                        </button>

                        <DropdownMenu>
                          <DropdownMenuTrigger asChild>
                            <button
                              type="button"
                              aria-label="Thread actions"
                              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-slate-400 opacity-0 transition-opacity hover:bg-slate-300/60 hover:text-slate-700 group-hover:opacity-100 data-[state=open]:opacity-100 cursor-pointer"
                            >
                              <MoreVertical className="h-3.5 w-3.5" />
                            </button>
                          </DropdownMenuTrigger>
                          <DropdownMenuContent align="end" className="w-36">
                            <DropdownMenuItem onClick={() => startRename(thread)}>
                              <Pencil className="h-3.5 w-3.5 text-slate-500" />
                              <span>Rename</span>
                            </DropdownMenuItem>
                            <DropdownMenuItem
                              onClick={() => onDeleteThread(thread.id)}
                              className="text-red-600 focus:bg-red-50 focus:text-red-700"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              <span>Delete</span>
                            </DropdownMenuItem>
                          </DropdownMenuContent>
                        </DropdownMenu>
                      </>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* Bottom User & Tenant Footer */}
      <div className="border-t border-slate-200/80 p-2.5">
        <div className="flex items-center justify-between gap-2 rounded-xl px-2 py-1.5 transition-colors hover:bg-slate-200/60">
          <button
            type="button"
            onClick={onOpenAuthModal}
            className="flex min-w-0 flex-1 items-center gap-2.5 text-left cursor-pointer"
          >
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-900 text-xs font-semibold text-white">
              {avatarInitials}
            </div>
            <div className="min-w-0 flex-1">
              <div className="truncate text-xs font-semibold text-slate-900">
                {displayUser} · {tenantId}
              </div>
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                <span
                  className={cn(
                    "h-1.5 w-1.5 rounded-full",
                    hasToken ? "bg-emerald-500" : "bg-amber-400"
                  )}
                />
                <span className="truncate">
                  {roleLabel}
                  {scopes.length > 0 ? ` · ${scopes.length} scopes` : ""}
                </span>
              </div>
            </div>
          </button>

          <button
            type="button"
            onClick={onOpenAuthModal}
            title="Auth & Tenant Settings"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-200 hover:text-slate-900 cursor-pointer"
          >
            <Settings className="h-4 w-4" />
          </button>
        </div>
      </div>
    </aside>
  );
}
