# Dual-Channel `<subtext>` Working-Memory Register for Multi-Compaction Agents

When running long-horizon coding agents inside a fast local context window (like `24gb-49k-fast` at **171.7 tok/s** with [`samesum`](../compaction/README.md) compaction), context resets introduce a silent failure mode: **state drift**. Across 2 to 4 compactions, models either forget early architectural invariants (`L2/L3`) or revert to superseded constants when overriding late parameters (`L1`).

We ran a **58-run (3,248-check)** Design-of-Experiments (DOE) study across two distinct model architectures and weight precisions on a single **RTX 3090 (24 GB)** (using `samesum` same-conversation KV-preserving compaction, FlashAttention, and MTP speculative drafting on both models):
- **Qwen4-35B-A3B (`UD-IQ4_XS`, 30 GiB on disk)**: 4-bit sparse 35B MoE (3B active, 256 experts, 20B PLE table), tested with `reasoning_effort=low` and `reasoning_effort=none`
- **Ternary Bonsai 2.5 27B (`PTQ1_0-mtp`, 5.93 GB on disk)**: PrismML's 1.76-bit ternary quant of Qwen 3.8 27B (hybrid attention + recurrent layers, `q8_0` KV + MTP-3), swept across **6 thinking budgets** (`B = 0, 512, 1024, 2048, 4096, ∞`)

*(Scope note: both models share Qwen lineage despite having very different architectures and precisions, 4-bit sparse MoE vs. 1.76-bit ternary dense hybrid. Testing a non-Qwen model family is the next step for full cross-family generalization. Next-stage training experiments, QLoRA SFT distillation into non-thinking Qwen4 plus a 2x2 WhiteMatter KV-graft ablation, are built and queued in our [Colab H100 availability audit](https://github.com/ianbruton/colab-h100-availability-audit) waiting for an H100 allocation.)*

---

## Key Empirical Findings

![Thinking Budget Phase Diagram and Cross-Architecture Peak](charts/thinking_budget_phase_diagram.svg)

### 1. A Consistent `~105-Word` Register Peak Across Sparse MoE and 1.76-Bit Ternary
Across **three independent peak runs** spanning both a 30 GiB 4-bit sparse 35B MoE and a 5.93 GB 1.76-bit ternary 27B model, a single-layer (`K=1`) `<subtext>` register emitting **`~103 to 108 words`** hits the **exact same peak score (`53/56`)** and the **exact same sub-score breakdown (`L2=23/24`, `L1=30/32`)**:

| Model & Thinking Budget | `control` | Best `<subtext>` (`K=1`) | Actual Words | Lift vs Control | Efficiency / Notes |
|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (`effort=low`)** | 49/56 (`L=14/20`) | **`53/56`** (`k1_w120`) | `102.5w` | **`+4`** | **-38% tokens** (`33.5K` vs `53.7K`), **-36% wall time** (`227s` vs `355s`) |
| **Bonsai 2.5 27B (`B=2048`)** | 47/56 (`M=11/18`) | **`53/56`** (`k1_w200`) | `107.7w` | **`+6`** | `S=18/18, M=17/18, L=18/20` (`len=0`, `40/40` compliance) |
| **Bonsai 2.5 27B (`B=4096`)** | 42/56 (`M=11, L=13`) | **`53/56`** (`k1_w200`) | `106.3w` | **`+11`** (+19.6pp!) | `S=18/18, M=18/18, L=17/20` (`len=0`, `40/40` compliance) |

### 2. `<subtext>` Eliminates Long-CoT Compaction Drift
As Bonsai's thinking budget increases from `1024 -> 2048 -> 4096`, unconstrained **`control` degrades steadily (`49 -> 47 -> 42/56`)** as long `<think>` traces rewrite or lose track of superseded overrides across compactions. With a compact `<subtext>` state register, accuracy stays **pinned at `52-53/56`** across the entire bounded range (`+3 -> +6 -> +11` lift over control, keeping `L1` locked at `30/32`).

### 3. The `~140-150 Word` Register Cliff (More Words Is Worse!)

![Register Width vs Accuracy Curve](charts/width_cliff_curve.svg)

A wider register is **not** better:
- All three high-thinking profiles hit a sharp drop right around **`138 to 149 words`**: **Qwen4-low** (`137.5w` -> **`37/56`**, `-16`), **Bonsai `B=2048`** (`148.8w` -> **`34/56`**, `-19`), and **Bonsai `B=4096`** (`146.5w` -> **`44/56`**, `-9`, Medium plunges `18 -> 9/18`).
- **Single-layer (`K=1`) dominates multi-layer (`K=2, K=3`)** in both reliability and token cost. Multi-layer hierarchies split capacity into sub-registers that either starve or drift under compaction.
- **Exception at tiny thinking budgets (`B=512`):** When internal reasoning is tightly capped (`512` tokens), the model benefits from a roomier register (`163.8w`, `k1_w360`: `49/56`, `+5` overall and `+7` on 4-compaction Long tasks), whereas tight `84w` registers underperform (`33/56`).
- **Prompt-only `<subtext>` requires thinking enabled (`B > 0`):** Without thinking (`qwen4-none`, `bonsai-nothink`), prompt-only `<subtext>` trails `control` overall (`48/56` vs `51/56` on Qwen4; `43/56` vs `46/56` on Bonsai, though Bonsai `k1_w360` still lifts 4-compaction Long from `10/20` to `15/20`).

---

## Complete 6-Point Bonsai Thinking-Budget Phase Table (56 Deterministic Checks)

| Profile | `control` | `k1_w120` | `k1_w200` | `k1_w360` | Best `<subtext>` Δ |
|---|---:|---:|---:|---:|---:|
| **`bonsai-nothink` (`B=0`)** | **46/56** (`L=10`) | 28/56 (`66.2w`) | 37/56 (`92.7w`) | 43/56 (`123.1w`, `L=15`) | -3 overall (**+5 Long**) |
| **`bonsai-think-b512` (`B=512`)** | 44/56 (`L=8`) | 33/56 (`83.8w`) | 43/56 (`108.8w`) | **49/56** (`163.8w`) | **+5** (**+7 Long**) |
| **`bonsai-think-b1024` (`B=1024`)** | 49/56 (`L=15`) | **52/56** (`82.9w`) | 49/56 (`106.4w`) | 50/56 (`166.7w`) | **+3** *(all 3 >= control)* |
| **`bonsai-think-b2048` (`B=2048`)** | 47/56 (`M=11`) | 46/56 (`87.8w`) | **53/56** (`107.7w`) | 34/56 (`148.8w` cliff) | **+6** *(peak)* |
| **`bonsai-think-b4096` (`B=4096`)** | 42/56 (`M=11, L=13`) | 52/56 (`86.8w`) | **53/56** (`106.3w`) | 44/56 (`146.5w` cliff) | **+11** *(peak)* |
| **`bonsai-think` (`B=∞`)** | 18/56 (`len=4`) | 18/56 (`len=5`) | - | - | 0 *(unbounded `<think>` truncation)* |
| **`qwen4-low` (`effort=low`)** *(ref)* | 49/56 (`L=14`) | **53/56** (`102.5w`) | 37/56 (`137.5w` cliff) | 49/56 (`245.7w`) | **+4** (**-38% tokens, -36% wall**) |

---

## Drop-In Transparent `<subtext>` OpenAI Proxy (`subtext_proxy.py`)

Want to test `<subtext>` with **any unmodified OpenAI-compatible agent or benchmark harness** (Pi, OpenCode, Harbor / Terminal-Bench, BFCL, custom scripts) without editing agent code?

[`subtext_proxy.py`](subtext_proxy.py) is a zero-dependency stdlib Python proxy that sits between your agent and `llama-server`:
1. Appends the `<= 120 word` `<subtext>` contract to the system prompt on incoming requests (`--mode subtext`).
2. Strips `<subtext>...</subtext>` from `choices[0].message.content` before returning to your agent/JSON parser (leaving tool calls, JSON, and code completely clean).
3. Remembers each emitted `<subtext>` block and transparently re-attaches it to prior assistant turns on subsequent requests so the model keeps reading its own private register even though the client only stored visible output.

```sh
# 1) Verify proxy roundtrip logic
python3 subtext/subtext_proxy.py --self-test

# 2) Start llama-server (from repo root) on port 8000, then launch the proxy on port 8002:
python3 subtext/subtext_proxy.py \
  --port 8002 \
  --upstream http://127.0.0.1:8000 \
  --mode subtext \
  --reasoning-effort low \
  --metrics-out /tmp/subtext_metrics.jsonl

# 3) Point your agent at http://127.0.0.1:8002/v1
```

---

## Reproducing the Charts

Raw verified DOE telemetry is stored in [`data/master_doe_report.json`](data/master_doe_report.json). Regenerate both SVG charts with:

```sh
python3 subtext/plot_results.py
```
