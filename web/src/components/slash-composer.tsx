"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  FileText,
  Globe,
  MoreHorizontal,
  Paperclip,
  Plus,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";
import type { ComposerAttachment, SkillItem } from "@/lib/corbel-types";

export type RuntimeModelOption = "gpt-6-luna" | "local-fallback";

interface SlashComposerProps {
  value: string;
  onChange: (val: string) => void;
  onSend: () => void;
  disabled?: boolean;
  isSending?: boolean;
  skills: SkillItem[];
  activeSkillSlug: string | null;
  onSelectSkill: (slug: string | null) => void;
  onOpenCreateSkill: (prefillSlug?: string) => void;
  attachments: ComposerAttachment[];
  onFilesSelected: (files: FileList | File[]) => void;
  onRemoveAttachment: (id: string) => void;
  onOpenPasteModal: () => void;
  onOpenInspectChunks: () => void;
  onOpenQuickMemory: () => void;
  webSearchFallback: boolean;
  onToggleWebSearchFallback: () => void;
  selectedModel: RuntimeModelOption;
  onSelectModel: (model: RuntimeModelOption) => void;
}

export function SlashComposer({
  value,
  onChange,
  onSend,
  disabled = false,
  isSending = false,
  skills,
  activeSkillSlug,
  onSelectSkill,
  onOpenCreateSkill,
  attachments,
  onFilesSelected,
  onRemoveAttachment,
  onOpenPasteModal,
  onOpenInspectChunks,
  onOpenQuickMemory,
  webSearchFallback,
  onToggleWebSearchFallback,
  selectedModel,
  onSelectModel,
}: SlashComposerProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [plusMenuOpen, setPlusMenuOpen] = useState(false);
  const [selectedSlashIndex, setSelectedSlashIndex] = useState(0);
  const [slashDismissed, setSlashDismissed] = useState(false);

  // Detect active slash query when input starts with "/" or has trailing "/slug"
  const slashMatch = useMemo(() => {
    const match = value.match(/(?:^|\s)\/([a-zA-Z0-9_-]*)$/);
    return match ? match[1] : null;
  }, [value]);

  const isSlashOpen = slashMatch !== null && !slashDismissed;

  const filteredSkills = useMemo(() => {
    if (slashMatch === null) return [];
    const q = slashMatch.toLowerCase();
    return skills.filter(
      (s) =>
        s.name.toLowerCase().includes(q) ||
        s.description.toLowerCase().includes(q)
    );
  }, [skills, slashMatch]);

  // Total selectable items = filteredSkills + 1 ("+ Create new skill")
  const totalSlashItems = filteredSkills.length + 1;

  useEffect(() => {
    setSelectedSlashIndex(0);
    setSlashDismissed(false);
  }, [slashMatch]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  const hasChunkingFiles = attachments.some((a) => a.status === "chunking");
  const canSend =
    !disabled &&
    !isSending &&
    !hasChunkingFiles &&
    (value.trim().length > 0 || attachments.some((a) => a.status === "ready"));

  const applySlashSkill = (slug: string) => {
    onSelectSkill(slug);
    const nextValue = value.replace(/(?:^|\s)\/[a-zA-Z0-9_-]*$/, "").trimStart();
    onChange(nextValue);
    setSlashDismissed(true);
    textareaRef.current?.focus();
  };

  const triggerCreateFromSlash = () => {
    const typedSlug = (slashMatch || "").trim();
    const nextValue = value.replace(/(?:^|\s)\/[a-zA-Z0-9_-]*$/, "").trimStart();
    onChange(nextValue);
    setSlashDismissed(true);
    onOpenCreateSkill(typedSlug);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (isSlashOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedSlashIndex((prev) => (prev + 1) % totalSlashItems);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedSlashIndex(
          (prev) => (prev - 1 + totalSlashItems) % totalSlashItems
        );
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setSlashDismissed(true);
        return;
      }
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (selectedSlashIndex < filteredSkills.length) {
          applySlashSkill(filteredSkills[selectedSlashIndex].name);
        } else {
          triggerCreateFromSlash();
        }
        return;
      }
    }

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (canSend) onSend();
    }
  };

  return (
    <div
      data-no-print="true"
      className="pointer-events-none fixed bottom-0 left-0 right-0 z-20 px-4 pb-5 pt-2 md:static md:px-6 md:pb-5 md:pt-2"
    >
      <div className="pointer-events-auto relative mx-auto max-w-3xl">
        {/* Upward Floating Slash (/) Command Palette */}
        {isSlashOpen && (
          <div
            role="listbox"
            aria-label="Corbel skills command palette"
            className="absolute bottom-full left-0 right-0 mb-2.5 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl"
          >
            <div className="flex items-center justify-between border-b border-slate-100 px-3.5 py-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Skills {slashMatch ? `matching "/${slashMatch}"` : ""}
              </span>
              <span className="text-[10px] text-slate-400">
                ↑↓ navigate · Enter select · Esc close
              </span>
            </div>

            <div className="max-h-56 overflow-y-auto p-1.5 space-y-0.5">
              {filteredSkills.map((skill, idx) => {
                const highlighted = idx === selectedSlashIndex;
                return (
                  <button
                    key={skill.skill_id}
                    type="button"
                    role="option"
                    aria-selected={highlighted}
                    onMouseEnter={() => setSelectedSlashIndex(idx)}
                    onClick={() => applySlashSkill(skill.name)}
                    className={cn(
                      "flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors cursor-pointer",
                      highlighted
                        ? "bg-slate-100 text-slate-900"
                        : "text-slate-700 hover:bg-slate-50"
                    )}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs font-semibold text-violet-700">
                          /{skill.name}
                        </span>
                        <span className="rounded-full bg-slate-200/70 px-1.5 py-0.5 text-[10px] text-slate-600">
                          {skill.visibility}
                        </span>
                      </div>
                      <p className="truncate text-xs text-slate-500">
                        {skill.description}
                      </p>
                    </div>
                    {activeSkillSlug === skill.name && (
                      <Check className="h-3.5 w-3.5 shrink-0 text-violet-600" />
                    )}
                  </button>
                );
              })}

              <div className="my-1 border-t border-slate-100" />

              <button
                type="button"
                role="option"
                aria-selected={selectedSlashIndex === filteredSkills.length}
                onMouseEnter={() => setSelectedSlashIndex(filteredSkills.length)}
                onClick={triggerCreateFromSlash}
                className={cn(
                  "flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-xs font-semibold transition-colors cursor-pointer",
                  selectedSlashIndex === filteredSkills.length
                    ? "bg-violet-50 text-violet-800"
                    : "text-violet-700 hover:bg-violet-50/70"
                )}
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>
                  + Create new skill
                  {slashMatch ? ` "/${slashMatch}"` : ""}
                </span>
              </button>
            </div>
          </div>
        )}

        {/* Hidden multi-file input */}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.md,.txt,.csv,.json"
          className="hidden"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              onFilesSelected(e.target.files);
              e.target.value = "";
            }
          }}
        />

        {/* Floating Composer Card */}
        <div className="rounded-3xl border border-slate-200 bg-white px-4 py-3 shadow-md transition-shadow focus-within:border-slate-300 focus-within:shadow-lg">
          {/* Attachment & Chunking Preview Strip (Top of Composer Card, Above Input) */}
          {attachments.length > 0 && (
            <div className="mb-2.5 flex flex-wrap items-center gap-2">
              {attachments.map((att) => {
                if (att.status === "chunking") {
                  return (
                    <div
                      key={att.id}
                      title={`Chunking & indexing ${att.filename}...`}
                      className="relative flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl bg-[#EFEFEF] transition-all duration-200"
                    >
                      <span className="h-6 w-6 animate-spin rounded-full border-[2.5px] border-slate-300 border-t-slate-900" />
                    </div>
                  );
                }

                if (att.status === "error") {
                  return (
                    <div
                      key={att.id}
                      className="group relative flex items-center gap-2.5 rounded-2xl border border-red-200 bg-red-50 px-3 py-2 pr-8 transition-all duration-200"
                    >
                      <AlertCircle className="h-4 w-4 shrink-0 text-red-500" />
                      <div className="min-w-0 max-w-[190px]">
                        <div className="truncate text-xs font-medium text-red-900">
                          {att.filename}
                        </div>
                        <div className="truncate text-[11px] text-red-600">
                          {att.errorMessage || "Chunking failed"}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => onRemoveAttachment(att.id)}
                        aria-label={`Remove ${att.filename}`}
                        className="absolute right-2 top-2 rounded-full p-0.5 text-red-400 hover:bg-red-100 hover:text-red-700 cursor-pointer"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                }

                return (
                  <div
                    key={att.id}
                    className="group relative flex items-center gap-2.5 rounded-2xl border border-slate-200 bg-[#F3F4F6] px-3 py-2 pr-8 transition-all duration-200"
                  >
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-white border border-slate-200/80 text-slate-600">
                      <FileText className="h-4 w-4" />
                    </div>
                    <div className="min-w-0 max-w-[200px]">
                      <div className="truncate text-xs font-medium text-slate-900">
                        {att.filename}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {att.chunksIndexed !== undefined
                          ? `${att.chunksIndexed} chunks indexed`
                          : "Queued for indexing"}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onRemoveAttachment(att.id)}
                      aria-label={`Remove ${att.filename}`}
                      className="absolute right-2 top-2 rounded-full p-0.5 text-slate-400 transition-colors hover:bg-slate-200 hover:text-slate-700 cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          {/* Active Pills Row (/skill-slug + Web search fallback) */}
          {(activeSkillSlug || webSearchFallback) && (
            <div className="mb-2 flex flex-wrap items-center gap-1.5">
              {activeSkillSlug && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-violet-200 bg-violet-50 px-2.5 py-0.5 text-xs font-medium text-violet-800">
                  <Sparkles className="h-3 w-3 text-violet-600" />
                  <span className="font-mono">/{activeSkillSlug}</span>
                  <button
                    type="button"
                    onClick={() => onSelectSkill(null)}
                    aria-label="Remove attached skill"
                    className="ml-0.5 rounded-full p-0.5 text-violet-500 hover:bg-violet-200/60 hover:text-violet-900 cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}

              {webSearchFallback && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 text-xs font-medium text-sky-800">
                  <Globe className="h-3 w-3 text-sky-600" />
                  <span>Web search fallback</span>
                  <button
                    type="button"
                    onClick={onToggleWebSearchFallback}
                    aria-label="Disable web search fallback"
                    className="ml-0.5 rounded-full p-0.5 text-sky-500 hover:bg-sky-200/60 hover:text-sky-900 cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </span>
              )}
            </div>
          )}

          {/* Auto-resizing Input Row */}
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask Corbel or type / for skills..."
            className="w-full resize-none bg-transparent text-[14.5px] leading-6 text-slate-900 placeholder:text-slate-400 focus:outline-none"
          />

          {/* Bottom Action Row */}
          <div className="mt-2.5 flex items-center justify-between gap-2">
            {/* Left: Upward "+" Popover Menu */}
            <div className="flex items-center gap-1.5">
              <Popover open={plusMenuOpen} onOpenChange={setPlusMenuOpen}>
                <PopoverTrigger asChild>
                  <button
                    type="button"
                    aria-label="Add documents or tools"
                    className={cn(
                      "flex h-8 w-8 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer",
                      plusMenuOpen && "bg-slate-100 text-slate-900 border-slate-300"
                    )}
                  >
                    <Plus className="h-4 w-4" />
                  </button>
                </PopoverTrigger>
                <PopoverContent
                  side="top"
                  align="start"
                  sideOffset={12}
                  avoidCollisions={false}
                  className="w-64 rounded-2xl border border-slate-200 bg-white p-1.5 shadow-xl"
                >
                  {/* Group 1: Document & Chunking Actions */}
                  <div className="space-y-0.5">
                    <button
                      type="button"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        fileInputRef.current?.click();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <Paperclip className="h-4 w-4 text-slate-500" />
                      <span>Upload &amp; chunk files</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        onOpenPasteModal();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <FileText className="h-4 w-4 text-slate-500" />
                      <span>Paste text / URL to chunk</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        onOpenInspectChunks();
                      }}
                      className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <span className="flex items-center gap-2.5">
                        <MoreHorizontal className="h-4 w-4 text-slate-500" />
                        <span>Inspect indexed chunks</span>
                      </span>
                      <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
                    </button>
                  </div>

                  <div className="my-1 border-t border-slate-100" />

                  {/* Group 2: Agent & Knowledge Tools */}
                  <div className="space-y-0.5">
                    <button
                      type="button"
                      onClick={() => {
                        onToggleWebSearchFallback();
                        setPlusMenuOpen(false);
                      }}
                      className="flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <span className="flex items-center gap-2.5">
                        <Search className="h-4 w-4 text-sky-600" />
                        <span>Web search fallback</span>
                      </span>
                      {webSearchFallback && (
                        <Check className="h-3.5 w-3.5 text-sky-600" />
                      )}
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        onOpenCreateSkill("");
                      }}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <Sparkles className="h-4 w-4 text-violet-600" />
                      <span>Create new skill</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        onOpenQuickMemory();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-[13px] font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                    >
                      <Brain className="h-4 w-4 text-emerald-600" />
                      <span>Add long-term memory</span>
                    </button>
                  </div>
                </PopoverContent>
              </Popover>

              {hasChunkingFiles && (
                <span className="text-[11px] font-medium text-slate-500">
                  Chunking &amp; indexing...
                </span>
              )}
            </div>

            {/* Right: Model/Runtime Selector & Circular Send Button */}
            <div className="flex items-center gap-2">
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button
                    type="button"
                    className="inline-flex h-8 items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50/80 px-3 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 hover:text-slate-900 cursor-pointer"
                  >
                    <span className="font-mono">{selectedModel}</span>
                    <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" side="top" className="w-48">
                  <DropdownMenuItem
                    onClick={() => onSelectModel("gpt-6-luna")}
                    className="justify-between"
                  >
                    <span className="font-mono text-xs">gpt-6-luna</span>
                    {selectedModel === "gpt-6-luna" && (
                      <Check className="h-3.5 w-3.5 text-slate-900" />
                    )}
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    onClick={() => onSelectModel("local-fallback")}
                    className="justify-between"
                  >
                    <span className="font-mono text-xs">local-fallback</span>
                    {selectedModel === "local-fallback" && (
                      <Check className="h-3.5 w-3.5 text-slate-900" />
                    )}
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>

              <button
                type="button"
                disabled={!canSend}
                onClick={onSend}
                aria-label="Send message"
                title={
                  hasChunkingFiles
                    ? "Waiting for attached files to finish chunking..."
                    : "Send message"
                }
                className={cn(
                  "flex h-8 w-8 items-center justify-center rounded-full transition-all",
                  canSend
                    ? "bg-slate-900 text-white hover:bg-slate-800 shadow-xs cursor-pointer"
                    : "bg-slate-200 text-slate-400 cursor-not-allowed"
                )}
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
