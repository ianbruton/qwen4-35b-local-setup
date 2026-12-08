# Qwen4-35B-A3B Local Setup (24 GB & 32 GB GPUs)

Ready-to-run `llama.cpp` (`llama-server`) configurations for **Qwen4-35B-A3B (`UD-IQ4_XS`)** on single consumer GPUs:

- **24 GB VRAM** - RTX 3090 (bare-metal measured) & RTX 4090 (RunPod measured, same 24 GB VRAM envelope)
- **32 GB VRAM** - RTX 5090 (RunPod measured)

On a single **RTX 3090 (24 GB VRAM, 30 GiB system RAM)**, this setup achieves **3,523 tok/s prefill / 171.7 tok/s decode** at 49K context, fits **128K full-GPU** at **142.0 tok/s**, and scales to **256K context** at **74.1 tok/s** with zero OOMs. On an **RTX 5090 (32 GB)**, `32gb-128k-f16` hits **9,443 tok/s prefill / 247.2 tok/s decode** (`24.2 GiB` VRAM) and `32gb-256k-full-gpu` runs **61K+ prompt full-GPU** at **8,274 / 184.2 tok/s** (`25.8 GiB` VRAM).

---

## Why These Flags Matter

Qwen4-35B-A3B is a **35B MoE (3B active)** model with **40 MoE layers × 256 experts (top-8)**, a **20B per-layer token embedding (PLE)** table, and an embedded **Multi-Token Prediction (MTP)** head. Three `llama.cpp` flags make or break consumer-GPU performance:

1. **Keep the 20B PLE table lazy-mmapped on CPU:**
   ```sh
   -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on
   ```
   - Keeps the huge per-layer embedding table off VRAM *and* avoids loading all ~32 GB of shards eagerly into system RAM.
   - **Never pass `--load-mode none`** on a 32 GB RAM machine — eager loading will exhaust system RAM.

2. **Enable embedded MTP-2 speculative decoding:**
   ```sh
   --spec-type draft-mtp --spec-draft-n-max 2
   ```
   - Measured on RTX 3090: jumps 8K decode from **115.1 tok/s → 165.8 tok/s** (+44%) and hits **171.7 tok/s** at 38K with `f16` KV cache (`MTP=2` beat both `MTP=0` and `MTP=1` at `156.4 tok/s`).

3. **Use GPU MoE caching (`--cpu-moe --moe-cache-mib`) instead of static layer offloading when context exceeds 24 GB:**
   - Tracing live router traffic on RTX 3090 (`LLAMA_MOE_CACHE_TRACE`, 40 MoE layers × 256 experts, top-8) showed heavy routing skew:
     - Mean load-balance Gini: **0.805** (`135.5 / 256` experts/layer are cold `< 0.05%`)
     - **90% of MoE expert dispatches** hit only **~63 / 256** experts/layer (**4.0 GiB** vs 16.25 GiB full MoE — **75.4% VRAM saved**)
     - **95% of dispatches** hit **~81 / 256** experts/layer (**5.1 GiB**)
   - That sparsity is why `--cpu-moe --moe-cache-mib 12288 --fit off` lets a 24 GB GPU run **256K context** smoothly while keeping hot experts resident in VRAM.

---

## Profiles Overview

> **Measurement note:** RTX 3090 numbers were measured bare-metal on a Ryzen 7 7800X3D + NVMe (`llama.cpp b13024`, CUDA 12.8). RTX 4090 and RTX 5090 numbers were measured directly on cloud pods (`llama.cpp b13024`, CUDA 12.8, Ubuntu 24.04). Because `-ot per_layer_token_embd=CPU --lazy-mode on` faults pages from the model file on CPU, cloud FUSE-backed `/workspace` storage adds CPU page-fault latency to decode on the 4090/5090 pods; bare-metal NVMe 4090/5090 rigs will decode even faster than the cloud numbers below.

| Profile | Target GPU(s) | Context | KV Cache | MoE Placement | MTP | Peak VRAM | Speed (Prefill / Decode) | Status |
|---|---|---:|---|---|---:|---|---|---|
| `24gb-49k-fast` | RTX 3090 (24 GB) | 49,152 | `f16` | Full GPU | 2 | **21.91 GiB** | **3,523 / 171.7 tok/s** (38K) | **Measured (3090 bare-metal)** |
| `24gb-49k-fast` | RTX 4090 (24 GB) | 49,152 | `f16` | Full GPU | 2 | **21.05 GiB** | **7,674 / 151.9 tok/s** (8.7K, FUSE) | **Measured (4090 cloud)** |
| `24gb-49k-fast` | RTX 5090 (32 GB) | 49,152 | `f16` | Full GPU | 2 | **21.21 GiB** | **9,308 / 231.1 tok/s** (8.7K, FUSE) | **Measured (5090 cloud)** |
| `24gb-128k-balanced` | RTX 3090 (24 GB) | 131,072 | `q8_0` | Full GPU | 2 | **23.12 GiB** | **~3,400 / 142.0 tok/s** | **Measured (3090 bare-metal)** |
| `24gb-128k-balanced` | RTX 4090 (24 GB) | 131,072 | `q8_0` | Full GPU | 2 | **22.31 GiB** | **7,585 / 147.7 tok/s** (8.7K, FUSE) | **Measured (4090 cloud)** |
| `24gb-128k-balanced` | RTX 5090 (32 GB) | 131,072 | `q8_0` | Full GPU | 2 | **22.46 GiB** | **9,385 / 222.3 tok/s** (8.7K, FUSE) | **Measured (5090 cloud)** |
| `24gb-256k-long` | RTX 3090 / 4090 (24 GB) | 262,144 | `q8_0` | CPU + 12 GiB GPU cache | 2 | **21.23 GiB** (13.37 GiB RSS) | **1,231 / 74.1 tok/s** (151K) | **Measured (3090 bare-metal)** |
| `32gb-128k-f16` | RTX 5090 (32 GB) | 131,072 | `f16` | Full GPU | 2 | **23.65 GiB** | **9,443 / 247.2 tok/s** (26K, FUSE) | **Measured (5090 cloud)** |
| `32gb-256k-full-gpu` | RTX 5090 (32 GB) | 262,144 | `q8_0` | Full GPU (no CPU MoE!) | 2 | **25.16 GiB** | **8,274 / 184.2 tok/s** (61K, FUSE) | **Measured (5090 cloud)** |
| `32gb-256k-f16-cached` | RTX 5090 (32 GB) | 262,144 | `f16` | CPU + 14 GiB GPU cache | 2 | ~25.5 GiB | High-precision 256K KV | *Derived from 5090 envelope* |

### Speculative Decoding: Built-In `MTP-2` vs. External `DFlash-2` (`llama.cpp b13071`)
With `llama.cpp b13071+` (`--spec-type draft-dflash2`) and `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` (`dflash2-Qwen4-35B-A3B-Q8_0.gguf`, `412 MiB`), we benchmarked `plain`, built-in `mtp-2`, and `dflash2` (`n=3/4/7`) on sustained **512-token**, **1,024-token Official (`temp=1.0, reasoning_effort=low`)**, and **12K (`12,279`-token) context** workloads on a bare-metal RTX 3090:

| Config | Peak VRAM | `512` tok (`t=0`, off) Mean / Max | `1,024` tok Official (`t=1.0, low`) | `12K` Ctx (`t=0`, off) | `12K` Ctx Official (`t=1.0, low`) |
|---|---:|---:|---:|---:|---:|
| `plain` (no spec) | `21,600 MiB` | `109.6` / `110.3 tok/s` | `109.8 tok/s` | `104.8 tok/s` | `106.8 tok/s` |
| **`mtp-2`** *(built-in, zero extra file)* | `22,542 MiB` | **`163.3`** / `168.5 tok/s` | `151.3 tok/s` | `139.0 tok/s` | **`125.6 tok/s`** |
| **`dflash2-n3`** (`+122 MiB`) | `22,664 MiB` | `150.0` / `174.9 tok/s` | `160.6 tok/s` (`+9.3`) | `126.3 tok/s` | **`125.4 tok/s`** |
| **`dflash2-n4`** (`+99 MiB`) | `22,641 MiB` | `147.4` / **`191.6 tok/s`** | **`168.6 tok/s` (`+17.3`)** | **`139.4 tok/s`** | `114.3 tok/s` |
| `dflash2-n7` (`+105 MiB`) | `22,647 MiB` | `131.0` / `175.6 tok/s` | `155.5 tok/s` | `117.0 tok/s` | `92.8 tok/s` *(slower than plain)* |

- **Takeaway:** `dflash2-n4` wins sustained Official reasoning (`168.6` vs `151.3 tok/s`, peaking at `191.6 tok/s` on structured code) for just `+99 MiB` VRAM, while `dflash2-n7` regresses below `plain` at 12K stochastic context. For long-context agent loops, stick to **`mtp-2`** (zero extra drafter file) or **`dflash2-n3`** (`160.6` short / `125.4` at 12K).

### Key Measured Tradeoffs on 24 GB
- **49K `f16` KV vs `q8_0` KV:** At 38K context, `f16` KV ran **171.7 tok/s** vs **152.0 tok/s** for `q8_0` KV (**+13% faster**) at 21.91 GiB VRAM.
- **Why `128K` uses `q8_0` KV on 24 GB:** `128K` with `f16` KV OOMs a 24 GB card by **~299 MiB** — which is why **RTX 5090 (32 GB)** can run `128K` at full `f16` KV with ~7.5 GiB to spare!
- **Single slot (`-np 1`) on 24 GB:** Multi-slot serving pushes KV + compute buffers over 24 GB. On a **32 GB RTX 5090**, you have headroom to either run full-GPU `256K` (`q8_0` KV), try a higher quant (`UD-Q4_K_XL` / `Q5_K_M`), or serve `-np 2` at `64K` per slot.

---

## Quickstart

### 1. Get `llama.cpp` (`b13024` or newer, CUDA 12.8+)
Download a CUDA release or build from source (`ggml-org/llama.cpp`, `b13024` or newer so `qwen4exp`, `--lazy-mode`, `--spec-type draft-mtp`, and `--moe-cache-mib` are supported).
- **RTX 3090 / 4090:** CUDA 12.x build.
- **RTX 5090 (Blackwell / `sm_120`):** Make sure your `llama.cpp` binary is compiled with **CUDA 12.8+** and `sm_120` support.

### 2. Download the GGUF shards
Download both shards of `UD-IQ4_XS` (~32.04 GB total on disk) from Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000*-of-00002.gguf" \
  --local-dir ./models/qwen4-35b-a3b
```

*(With `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, only the active GPU weights + touched pages enter RAM/VRAM — measured peak RSS is ~7.6 GiB for full-GPU profiles and ~13.4 GiB for the 256K MoE-cached profile.)*

### 3. Launch `llama-server`

```sh
# 24 GB (RTX 3090 / 4090) — fastest coding/chat setup (49K FP16 KV + MTP2)
./serve.sh \
  --profile 24gb-49k-fast \
  --server /path/to/llama-server \
  --model ./models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# 24 GB (RTX 3090 / 4090) — 128K full GPU (Q8 KV + MTP2)
./serve.sh --profile 24gb-128k-balanced --server /path/to/llama-server --model /path/to/shard-00001.gguf

# 24 GB (RTX 3090 / 4090) — 256K context (12 GiB GPU MoE cache + Q8 KV + MTP2)
./serve.sh --profile 24gb-256k-long --server /path/to/llama-server --model /path/to/shard-00001.gguf

# 32 GB (RTX 5090) — 128K FP16 KV full GPU
./serve.sh --profile 32gb-128k-f16 --server /path/to/llama-server --model /path/to/shard-00001.gguf

# 32 GB (RTX 5090) — 256K full GPU (zero CPU MoE offload!)
./serve.sh --profile 32gb-256k-full-gpu --server /path/to/llama-server --model /path/to/shard-00001.gguf
```

Preview the exact `llama-server` command without launching it:
```sh
./serve.sh --profile 24gb-49k-fast --dry-run
```

### 4. Test the OpenAI-compatible API

```sh
./examples/request.sh
```

---

## Client & Sampling Settings

Recommended sampling defaults (applied on the server and mirrored in [`examples/openai-client.json`](examples/openai-client.json)):

| Mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `max_tokens` |
|---|---:|---:|---:|---:|---:|---:|
| **Thinking ON** (agents & coding) | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `>= 16384` |
| **Thinking OFF** (fast instruct/chat) | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `4096-8192` |

### Key Qwen4-35B-A3B Playbook Gotchas
- **`reasoning_effort` enum:** Qwen4 supports **`low`**, **`high`** (recommended default for coding & agents), and **`xhigh`** (single hard answers only; avoid in multi-turn loops). Passing `"medium"` is not supported.
- **The `off` vs. `none` trap:** The model card documents `"off"` to disable thinking, while vLLM and several OpenAI-compatible serving stacks require `"none"`. Unrecognized values may be silently ignored, so verify responses have no reasoning trace when disabling thinking.
- **Explicit `--min-p 0`:** Stock `llama.cpp` defaults to `min_p=0.05`; `serve.sh` passes `--min-p 0` explicitly to match the Qwen4 card.
- **`preserve_thinking` in multi-turn agents:** Qwen4 templates default to `preserve_thinking=true`. For long multi-turn agent loops, disable `preserve_thinking` (or omit `reasoning_content` from assistant history) to prevent compounding reasoning-token overhead.
- **Prompt specificity for coding agents:** Practitioner reports and our local tests show Qwen4's most common coding-agent failure is an under-edited ("timid") patch under open-ended prompts (`"fix the bug"`). Naming the target file, exact expected behavior, and required passing test consistently improves fix rates.

### Companion Setup: Ternary Bonsai 2.5 27B (Qwen 3.8 27B Lineage)
Running **PrismML Ternary Bonsai 2.5 27B** (`~5.93 GB`, 1.76-bit ternary quant of **Qwen 3.8 27B**) alongside Qwen4 on the same GPU? See [`bonsai/README.md`](bonsai/README.md), [`bonsai/serve-bonsai.sh`](bonsai/serve-bonsai.sh), and [`examples/bonsai-client.json`](examples/bonsai-client.json) for:
- The full cross-model sampling and `reasoning_effort` matrix (**Qwen4-35B-A3B** vs. **Qwen 3.8 27B** vs. **Bonsai 2.5 27B**)
- Why Bonsai 2.5 rejects `"low"` effort and why PrismML recommends native `chat_template_kwargs: {"reasoning_effort": "medium"}` + `max_tokens >= 16384` over hard thinking-token chops
- Packing rules (`PTQ1_0` on PrismML's fork vs. `Q2_0` on stock `llama.cpp >= b11556`) and consumer CUDA MTP presets (`--spec-draft-n-max 3 --spec-draft-p-min 0`).

---

## Making 49K Context Work for Coding Agents (`samesum` Compaction)

On a 24 GB GPU, `24gb-49k-fast` (`f16` KV + `MTP=2`) is **+13% faster** than `128K` `q8_0` KV and **2.3× faster** than `256K` MoE-cached (`171.7` vs `74.1 tok/s`). The only catch with a 49K window is **compaction thrashing**: standard agent compaction sends a new system prompt + flattened transcript, which invalidates `llama-server`'s entire prefix KV cache.

See [`compaction/README.md`](compaction/README.md) for our **same-conversation compaction (`samesum`)** pattern (asks for the checkpoint summary as one more user turn of the exact same conversation — **93.4% KV cache reuse** measured over 15 tool turns on Qwen4 49K), including:
- [`compaction/pi-samesum.ts`](compaction/pi-samesum.ts) — standalone Pi extension
- [`compaction/samesum_example.py`](compaction/samesum_example.py) — minimal stdlib Python reference for any OpenAI-compatible agent loop

### Preventing Multi-Compaction State Drift (`subtext/` Dual-Channel Register)
Across 2 to 4 compactions, even KV-preserving summaries can drop early architectural invariants or revert late parameter overrides. See [`subtext/README.md`](subtext/README.md) for our **58-run (3,248-check)** DOE across **Qwen4-35B-A3B (30 GiB 4-bit sparse MoE)** and **Ternary Bonsai 2.5 27B (5.93 GB 1.76-bit ternary)**, which uncovered a consistent **`~105-word` `<subtext>` register peak (`53/56`)**:
- **Qwen4-35B-A3B (`effort=low`):** `49/56 -> 53/56` (**`+4`**) at `102.5w` with **`-38%` tokens** and **`-36%` wall time**
- **Bonsai 2.5 27B (`B=2048` / `B=4096`):** `47/56 -> 53/56` (**`+6`**) and `42/56 -> 53/56` (**`+11`**) at `106-108w`, completely eliminating long-CoT compaction drift
- Includes [`subtext/subtext_proxy.py`](subtext/subtext_proxy.py), a zero-dependency transparent OpenAI proxy so any unmodified agent or benchmark harness can enable `<subtext>` in one command.

---

## Tuning Tips

- **CPU thread count (`--threads`):** When using `--cpu-moe` profiles (`24gb-256k-long`, `32gb-256k-f16-cached`), setting `--threads` to your physical CPU core count (e.g., `--threads 8` or `--threads 12`) often improves CPU-resident expert decode speed over leaving default thread detection.
- **RTX 4090 (24 GB):** Uses the exact same VRAM limits as the RTX 3090 profiles, with higher expected prefill and decode throughput.
- **RTX 5090 (32 GB):** If you want higher weight precision instead of 256K full-GPU context, the extra ~8 GiB VRAM over a 3090/4090 also leaves room for larger quantizations (e.g., `UD-Q4_K_XL` or `Q5_K_M`) at `49K–128K` context while keeping the exact same `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on --spec-type draft-mtp --spec-draft-n-max 2` recipe.

---

## Verification

Run the included script smoke test (checks shell syntax, all 6 profiles via `--dry-run`, and safety invariants):

```sh
./tests/test_serve.sh
```

## License

MIT — see [`LICENSE`](LICENSE). Qwen4-35B-A3B model weights are Apache-2.0.
