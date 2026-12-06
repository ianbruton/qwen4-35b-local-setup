/**
 * Standalone Pi extension for KV-cache-preserving ("same-conversation") compaction.
 *
 * llama-server keeps the KV cache of the prefix it last evaluated: a request whose
 * system prompt, tools, and messages match the previous request only prefills the
 * newly appended turn, whereas a separate summarization request with a different
 * system prompt invalidates the entire KV cache.
 *
 * This extension intercepts `session_before_compact` and requests the structured
 * checkpoint summary as one more user turn of the exact same conversation (same
 * system prompt, same messages, same tool schema), falling back cleanly to Pi's
 * default compaction if the response calls a tool, errors, truncates, or is empty.
 */

import {
  type BeforeProviderRequestEvent,
  type CompactionResult,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionBeforeCompactEvent,
  type SessionProjection,
  buildSessionProjection,
  convertToLlm,
} from "@earendil-works/pi-coding-agent";
import type { Tool } from "@earendil-works/pi-ai";

const SUMMARIZATION_PROMPT = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_INSTRUCTIONS = `Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.`;

const UPDATE_SUMMARIZATION_PROMPT = `The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

${UPDATE_SUMMARIZATION_INSTRUCTIONS}`;

function summaryUserMessage(previousSummary?: string): string {
  if (!previousSummary) {
    return SUMMARIZATION_PROMPT;
  }
  return `<previous-summary>\n${previousSummary}\n</previous-summary>\n\n${UPDATE_SUMMARIZATION_PROMPT}`;
}

function extractTools(payload: unknown): Tool[] | undefined {
  if (!payload || typeof payload !== "object") {
    return undefined;
  }
  const rawTools = (payload as { tools?: unknown }).tools;
  if (!Array.isArray(rawTools)) {
    return undefined;
  }
  const tools: Tool[] = [];
  for (const t of rawTools) {
    if (!t || typeof t !== "object") {
      continue;
    }
    const openai = t as {
      type?: string;
      function?: { name?: string; description?: string; parameters?: unknown };
    };
    if (
      openai.type === "function" &&
      openai.function &&
      typeof openai.function.name === "string"
    ) {
      tools.push({
        name: openai.function.name,
        description: openai.function.description,
        parameters: openai.function.parameters,
      });
    } else {
      const pi = t as {
        name?: string;
        description?: string;
        parameters?: unknown;
      };
      if (typeof pi.name === "string") {
        tools.push({
          name: pi.name,
          description: pi.description,
          parameters: pi.parameters,
        });
      }
    }
  }
  return tools.length > 0 ? tools : undefined;
}

function warnFallback(ctx: ExtensionContext, message: string): void {
  ctx.ui.notify(message, "warning");
  console.error(message);
}

export default function (pi: ExtensionAPI) {
  let capturedTools: Tool[] | undefined;

  pi.on("before_provider_request", (event: BeforeProviderRequestEvent) => {
    capturedTools = extractTools(event.payload);
  });

  pi.on(
    "session_before_compact",
    async (event: SessionBeforeCompactEvent, ctx: ExtensionContext) => {
      if (event.signal?.aborted) {
        warnFallback(
          ctx,
          "samesum: compaction aborted; falling back to default compaction",
        );
        return;
      }
      if (!ctx.model) {
        warnFallback(
          ctx,
          "samesum: no model configured; falling back to default compaction",
        );
        return;
      }

      try {
        const projection: SessionProjection = buildSessionProjection(
          event.branchEntries,
        );
        const messages = convertToLlm(projection.messages);

        const getCallableTools = (
          ctx as unknown as { getCallableTools?: () => readonly Tool[] }
        ).getCallableTools;
        const tools = capturedTools ?? getCallableTools?.();

        messages.push({
          role: "user",
          content: summaryUserMessage(event.preparation.previousSummary),
        });

        const response = await ctx.modelRegistry.complete(
          ctx.model,
          { messages, tools },
          { signal: event.signal, cacheRetention: "none" },
        );

        if (response.content.some((block) => block.type === "toolCall")) {
          warnFallback(
            ctx,
            "samesum: summary response called a tool; falling back to default compaction",
          );
          return;
        }
        if (response.stopReason === "error") {
          warnFallback(
            ctx,
            `samesum: summary failed (${response.errorMessage || "Unknown error"}); falling back to default compaction`,
          );
          return;
        }
        if (response.stopReason === "length") {
          warnFallback(
            ctx,
            "samesum: summary hit token cap; falling back to default compaction",
          );
          return;
        }

        const text = response.content
          .filter(
            (c): c is { type: "text"; text: string } => c.type === "text",
          )
          .map((c) => c.text)
          .join("\n")
          .trim();

        if (!text) {
          warnFallback(
            ctx,
            "samesum: summary response had no text; falling back to default compaction",
          );
          return;
        }

        return {
          compaction: {
            summary: text,
            firstKeptEntryId: event.preparation.firstKeptEntryId,
            tokensBefore: event.preparation.tokensBefore,
            usage: response.usage,
          },
        } as CompactionResult;
      } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        warnFallback(
          ctx,
          `samesum: summary request failed (${msg}); falling back to default compaction`,
        );
        return;
      }
    },
  );
}
