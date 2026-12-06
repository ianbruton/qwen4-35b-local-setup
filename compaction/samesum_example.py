#!/usr/bin/env python3
"""Minimal framework-agnostic same-conversation compaction for llama-server.

Preserves llama.cpp's prefix KV cache by appending the checkpoint prompt as one
more user turn on the exact same system prompt, message history, and tool list.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

COMPACTION_PROMPT = """The messages above are a conversation to summarize. Create a concise structured checkpoint summary so work can continue cleanly.

Use this EXACT format:

## Goal
[User's objective]

## Constraints & Preferences
- [Hard requirements or "(none)"]

## Progress
### Done
- [x] [Completed items]

### In Progress
- [ ] [Active items]

### Blocked
- [Blockers or "(none)"]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered next actions]

## Critical Context
- [Exact file paths, function names, commands, and error messages]

Reply with plain text only — do not call any tools."""


def build_compaction_request(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    previous_summary: str | None = None,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Build an OpenAI-compatible request preserving the exact conversation prefix."""
    user_turn = COMPACTION_PROMPT
    if previous_summary:
        user_turn = (
            f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
            f"Incorporate the new messages above into the previous summary.\n\n"
            f"{COMPACTION_PROMPT}"
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [*messages, {"role": "user", "content": user_turn}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    if tools:
        # Keep the exact tool schema so llama-server's prompt prefix stays identical.
        payload["tools"] = tools
    return payload


def extract_valid_summary(response: dict[str, Any]) -> str | None:
    """Return summary text or None if caller should fall back to standard compaction."""
    choices = response.get("choices") or []
    if not choices:
        return None
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        return None
    msg = choice.get("message") or {}
    if msg.get("tool_calls"):
        return None
    text = (msg.get("content") or "").strip()
    return text or None


def compact_conversation(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    previous_summary: str | None = None,
    timeout: float = 120.0,
) -> str | None:
    """Request a KV-cache-preserving summary turn from llama-server."""
    payload = build_compaction_request(
        model=model,
        messages=messages,
        tools=tools,
        previous_summary=previous_summary,
    )
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return extract_valid_summary(body)


def rebuild_history_after_compaction(
    system_message: dict[str, Any],
    summary: str,
    recent_messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace older turns with the checkpoint summary while keeping recent turns."""
    return [
        system_message,
        {
            "role": "user",
            "content": f"<compacted-context>\n{summary}\n</compacted-context>",
        },
        *recent_messages,
    ]
