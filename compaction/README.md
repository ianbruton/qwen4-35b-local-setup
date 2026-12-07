# Same-Conversation KV-Cache-Preserving Compaction (`samesum`)

When running **Qwen4-35B-A3B** on a 24 GB GPU, the fastest configuration is **`24gb-49k-fast`** (`49K` context, `f16` KV cache, `MTP=2` — **171.7 tok/s** decode vs `142.0` at 128K `q8_0` and `74.1` at 256K MoE-cached).

The usual reason coding agents feel sluggish inside a 49K window is **compaction thrashing**:
- Most agent harnesses compact by sending a **separate summarization request** with a different system prompt and the whole conversation flattened into a single user message.
- On `llama-server`, changing the system prompt or tool schema invalidates the **entire prefix KV cache**, forcing a slow full-context prefill every time you compact.

## The Fix: Compact as One More Turn of the Same Conversation

Instead of building a separate summarization call, send the compaction request with:
1. The **exact same system prompt**
2. The **exact same message history**
3. The **exact same tool definitions** (byte-for-byte identical prefix!)
4. **One appended user message** asking for a structured checkpoint summary (Goal, Constraints, Progress, Key Decisions, Next Steps, Critical Context).

Because the prefix matches what `llama-server` already holds in VRAM, `llama.cpp` reuses the existing KV cache and only prefills the tiny final summary instruction turn!

- **Measured on RTX 3090 (`24gb-49k-fast`):** **93.4% KV cache reuse** across a 15-turn coding agent session with **0 fallback compactions**.

### Safety / Fallback Rules
Always fall back to your harness's default compaction if the summary turn:
- emits a tool call instead of plain text,
- stops with `length` (hit `max_tokens` / truncated) or `error`,
- returns empty text, or
- is aborted.

---

## Included Implementations

1. **[`pi-samesum.ts`](pi-samesum.ts)** — Ready-to-use extension for [Pi (`@earendil-works/pi-coding-agent`)](https://github.com/earendil-works/pi-coding-agent). Captures the exact tools from `before_provider_request` and intercepts `session_before_compact` to run the summary as one more turn of the active conversation.
2. **[`samesum_example.py`](samesum_example.py)** — Minimal stdlib-only Python reference showing how *any* OpenAI-compatible agent loop talking to `llama-server` (`http://127.0.0.1:8002/v1/chat/completions`) constructs a prefix-preserving compaction turn, validates the reply, and resets the rolling history cleanly.

---

## Generalized 3-Layer Local Agent Memory Stack

Combining prefix-warm compaction with a compact state register and an external pointer index lets a single 24 GB GPU handle multi-hour coding sessions without giant context windows:

1. **Layer 1 — Warm KV / Prefix Checkpointing (`samesum` + `--ctx-checkpoints 4 --cache-ram 0`):**
   - Keep the opening system prompt, rules, and tool schemas byte-identical across turns so `llama-server` reuses the cached prefix (`<1s` compaction prefill instead of full-context re-reads).
   - **Note for hybrid attention + recurrent models (e.g., Bonsai 2.5 / Qwen 3.8):** Recurrent running-state layers fold prior tokens into a single state, so mid-context block swaps force a full re-read. Always pin the opening prefix and cut compaction cleanly between turns.
2. **Layer 2 — In-Band Working-Memory Register ([`../subtext/`](../subtext/README.md)):**
   - Maintain a stripped `~105-word` `<subtext>` block (`INVARIANTS`, `ACTIVE_STATE`, `SUPERSEDED`) across turns and compactions so active constraints and late overrides survive resets without bloating context.
3. **Layer 3 — Lossless Local Pointer Store *(Optional Pattern for Multi-Hour Sessions)*:**
   - Summaries and `<subtext>` stay tiny, which means raw historical tool outputs eventually age out. A clean way to backstop very long runs is indexing every raw turn and tool result once into a local **SQLite full-text / pointer database**, emitting compact reference IDs in compacted summaries, and letting the agent fetch verbatim lines on demand instead of keeping 200K tokens hot in VRAM.
