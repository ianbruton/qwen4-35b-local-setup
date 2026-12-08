# Ternary Bonsai 2.5 27B (and Qwen 3.8 27B Lineage) Local Playbook

Practical, primary-source-verified `llama.cpp` (`llama-server`) settings for **PrismML Ternary Bonsai 2.5 27B** (`~5.93 GB`, 1.76-bit ternary quant of **Qwen 3.8 27B**), alongside the cross-model sampling and `reasoning_effort` reference for **Qwen4-35B-A3B** and **Qwen 3.8 27B**.

---

## Cross-Model Sampling and Reasoning Matrix

All three models share the same Qwen generation sampling pairs, with three important gotchas (`reasoning_effort` enums, `min_p`, and `preserve_thinking`):

| Setting | Qwen4-35B-A3B (Thinking) | Qwen 3.8 27B (Thinking) | Bonsai 2.5 27B (Thinking) | Non-Thinking / Instruct (All 3) |
|---|---|---|---|---|
| `temperature` | `1.0` | `1.0` (`0.6` precise coding) | `1.0` | `0.7` |
| `top_p` | `0.95` | `0.95` | `0.95` | `0.80` |
| `top_k` | `20` | `20` | `20` | `20` |
| `min_p` | `0.0` | `0.0` | `0.05` (`Bonsai-demo` 27B; HF card lists `0.0`) | `0.0` |
| `presence_penalty` | `0.0` | `0.0` | `0.0` | `1.5` |
| `repeat_penalty` | `1.0` | `1.0` | `1.0` | `1.0` |
| `reasoning_effort` values | `low`, `high` (default), `xhigh`, `none` (`off` on card) | `low`, `medium`, `xhigh` (default) | `medium`, `xhigh` (default) | Disabled (`enable_thinking: false` / `none`) |
| Unsupported effort values | `"medium"` is NOT supported | - | `"low"` is NOT supported (behaves like `xhigh`) | - |
| Recommended `max_tokens` | `>= 16384` (agents/coding) | `>= 8192` (`32768` SWE runs) | `>= 16384` (`-n 16384`) | `4096-8192` |

### Four Operational Traps to Avoid

1. **Bonsai 2.5 native `reasoning_effort="medium"` vs. hard `--reasoning-budget` chops:**
   - Bonsai 2.5 defaults to `xhigh` reasoning effort. Passing `"low"` is unsupported and silently falls back toward `xhigh`.
   - PrismML's `Bonsai-demo` explicitly recommends using the model's native `--chat-template-kwargs '{"reasoning_effort":"medium"}'` (or per-request `chat_template_kwargs`) rather than hard-chopping with `--reasoning-budget`, because `medium` shortens thinking naturally without cutting the model off mid-thought.
   - If you do use hard budgets or default `xhigh`, never cap `max_tokens` too low (e.g., `256` or `512` ends generation inside `<think>` before any final answer is emitted). Keep `max_tokens >= 16384`.
2. **`llama.cpp` default `min_p=0.05`:**
   - Stock `llama.cpp` applies `min_p=0.05` unless overridden.
   - For **Qwen4-35B-A3B** and **Qwen 3.8 27B** (and all non-thinking modes), pass `--min-p 0` explicitly.
   - For **Bonsai 2.5 27B** in thinking mode, PrismML's live `Bonsai-demo` updated the 27B recommendation to `min_p=0.05` (noting it scored at least as well as `0.0` and followed instructions more reliably) while keeping `min_p=0.0` for non-thinking mode.
3. **Qwen4 `off` vs. `none` trap:**
   - The Qwen4 model card documents `reasoning_effort="off"`, whereas vLLM and several OpenAI-compatible serving stacks expect `"none"`. An unrecognized value may be silently ignored, leaving thinking enabled. Always confirm the response has no reasoning trace when disabling thinking.
4. **`preserve_thinking` in multi-turn agents:**
   - Both Qwen4-35B-A3B and Qwen 3.8 27B enable `preserve_thinking` by default in their templates (carrying prior `<think>` traces across turns). For long multi-turn agent loops, disable `preserve_thinking` (or strip `reasoning_content` from assistant history) to avoid compounding reasoning-token bills.

---

## Choosing a Bonsai 2.5 27B GGUF Packing and Runtime

| Packing | Size | Runtime Requirement | Best Use Case |
|---|---:|---|---|
| `PTQ1_0` / `PTQ1_0-mtp` | ~5.93 GB (~6.23 GB with MTP) | **PrismML `llama.cpp` fork** (`PrismML-Eng/llama.cpp`) | Fastest CUDA decode on NVIDIA GPUs |
| `PQ2_0` | ~7.6 GB | **PrismML `llama.cpp` fork** | Recommended for Apple Metal |
| `Q2_0` | ~8.8 GB | **Stock `llama.cpp >= b11556`** | Standard upstream `llama.cpp` without a fork |

> **Critical version check for `Q2_0`:** Stock `llama.cpp` builds older than `b11556` (before Hadamard activation support) will load `Q2_0` without an error and produce garbage output. Always verify `llama-server --version`.

---

## Quickstart (`bonsai/serve-bonsai.sh`)

### 1. Download `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`

```sh
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
  Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --local-dir ./models/bonsai-2.5-27b
```

### 2. Launch `llama-server`

```sh
# 24 GB GPU (RTX 3090 / 4090): 32K f16 KV, consumer CUDA MTP preset, native effort=medium
./bonsai/serve-bonsai.sh \
  --profile 24gb-32k-f16 \
  --server /path/to/prism-llama-server \
  --model ./models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf

# 24 GB GPU: 64K context with q8_0 KV cache
./bonsai/serve-bonsai.sh \
  --profile 24gb-64k-q8 \
  --server /path/to/prism-llama-server \
  --model ./models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf

# 12-16 GB GPU: 16K context, single slot (-np 1 keeps VRAM under ~8-9 GB)
./bonsai/serve-bonsai.sh \
  --profile 12gb-16k-q8 \
  --server /path/to/prism-llama-server \
  --model ./models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf

# Preview resolved command without running
./bonsai/serve-bonsai.sh --profile 24gb-32k-f16 --dry-run
```

### Consumer CUDA MTP Notes (from PrismML `presets/llama.cpp/mtp-cuda.json`)

- Consumer RTX GPUs (`RTX 4090` / `RTX 3090` class) use `--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0` (`n_max=4` was slower on every tested GPU).
- Turn MTP off (`--no-mtp`) for long-prompt / short-answer workloads: MTP adds slight prefill overhead in released builds.
- Always pass `-np 1` on constrained GPUs (`8-16 GB`); automatic server parallelism can allocate 4 slots and multiply the KV footprint. On a 24 GB GPU (`RTX 3090/4090`), the ~5.93 GB weight footprint leaves room for multi-slot parallelism (`--slots 2` or `--slots 4`) when serving routine parallel tasks.

---

## Primary Sources

- **Qwen4-35B-A3B Usage Playbook (Dec 6, 2026):** `https://www.orcarouter.ai/blog/qwen4-35b-a3b-usage-playbook`
- **Qwen 3.8 27B Official Model Card:** `https://huggingface.co/Qwen/Qwen3.8-27B`
- **PrismML Ternary Bonsai 2.5 27B GGUF Card:** `https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF`
- **PrismML Bonsai-demo Live Runtime Guide:** `https://github.com/PrismML-Eng/Bonsai-demo`
- **PrismML Official CUDA MTP Preset:** `https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/presets/llama.cpp/mtp-cuda.json`
