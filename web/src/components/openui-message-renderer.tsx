"use client";

import React, { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Renderer } from "@openuidev/react-lang";
import { ThemeProvider } from "@openuidev/react-ui";
import { openuiLibrary } from "@openuidev/react-ui/genui-lib";

interface OpenUiSegment {
  type: "markdown" | "openui";
  content: string;
}

/**
 * Splits an assistant message into standard Markdown segments and OpenUI Lang segments.
 * Supports:
 * 1. Explicit ```openui or ```openui-lang fenced blocks
 * 2. Pure OpenUI Lang responses starting with `root = ComponentName(...)`
 */
function parseMessageSegments(text: string): OpenUiSegment[] {
  const trimmed = text.trim();
  if (!trimmed) return [];

  // Pure OpenUI Lang program (starts with root = ...)
  if (/^root\s*=\s*[A-Z][A-Za-z0-9_]*\s*\(/.test(trimmed)) {
    return [{ type: "openui", content: trimmed }];
  }

  const fenceRegex = /```(?:openui-lang|openui)\s*\n([\s\S]*?)```/gi;
  const segments: OpenUiSegment[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      const md = text.slice(lastIndex, match.index).trim();
      if (md) segments.push({ type: "markdown", content: md });
    }
    const openuiCode = match[1].trim();
    if (openuiCode) {
      segments.push({ type: "openui", content: openuiCode });
    }
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    const tail = text.slice(lastIndex).trim();
    if (tail) segments.push({ type: "markdown", content: tail });
  }

  return segments.length ? segments : [{ type: "markdown", content: text }];
}

interface OpenUiMessageRendererProps {
  content: string;
  explicitOpenUi?: string;
  onAction?: (event: unknown) => void;
}

export function OpenUiMessageRenderer({
  content,
  explicitOpenUi,
  onAction,
}: OpenUiMessageRendererProps) {
  const segments = useMemo(() => {
    const base = parseMessageSegments(content);
    if (explicitOpenUi && explicitOpenUi.trim()) {
      return [...base, { type: "openui" as const, content: explicitOpenUi.trim() }];
    }
    return base;
  }, [content, explicitOpenUi]);

  return (
    <div className="space-y-3 text-[14.5px] leading-7 text-slate-800">
      {segments.map((seg, idx) => {
        if (seg.type === "openui") {
          return (
            <div
              key={`openui-${idx}`}
              className="my-2 rounded-2xl border border-slate-200 bg-white p-4 shadow-xs"
            >
              <ThemeProvider mode="light">
                <Renderer
                  response={seg.content}
                  library={openuiLibrary}
                  isStreaming={false}
                  onAction={(ev) => onAction?.(ev)}
                />
              </ThemeProvider>
            </div>
          );
        }

        return (
          <div
            key={`md-${idx}`}
            className="prose prose-slate max-w-none text-[14.5px] leading-7 [&_p]:my-2 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_h1]:text-lg [&_h1]:font-semibold [&_h1]:mt-4 [&_h1]:mb-2 [&_h2]:text-base [&_h2]:font-semibold [&_h2]:mt-3 [&_h2]:mb-1.5 [&_h3]:text-sm [&_h3]:font-semibold [&_h3]:mt-2.5 [&_h3]:mb-1 [&_code]:rounded [&_code]:bg-slate-100 [&_code]:px-1.5 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[12.5px] [&_code]:text-slate-800 [&_pre]:my-3 [&_pre]:overflow-x-auto [&_pre]:rounded-xl [&_pre]:border [&_pre]:border-slate-200 [&_pre]:bg-slate-50 [&_pre]:p-3.5 [&_pre_code]:bg-transparent [&_pre_code]:p-0 [&_table]:my-3 [&_table]:w-full [&_table]:border-collapse [&_table]:text-xs [&_th]:border [&_th]:border-slate-200 [&_th]:bg-slate-50 [&_th]:px-3 [&_th]:py-2 [&_th]:text-left [&_th]:font-semibold [&_td]:border [&_td]:border-slate-200 [&_td]:px-3 [&_td]:py-2 [&_blockquote]:border-l-2 [&_blockquote]:border-slate-300 [&_blockquote]:pl-3 [&_blockquote]:text-slate-600"
          >
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{seg.content}</ReactMarkdown>
          </div>
        );
      })}
    </div>
  );
}
