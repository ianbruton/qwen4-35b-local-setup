# LinkedIn Post Draft: 5.93 GB Ternary Bonsai vs. 30 GiB Qwen4 + The ~105-Word `<subtext>` Invariant

*(Attach 2x PNG exports of `subtext/charts/terminal_bench_h2h.svg` and `subtext/charts/thinking_budget_phase_diagram.svg`.)*

---

Can a 5.93 GB 1.76-bit ternary model go toe-to-toe with a 30 GiB Qwen4-35B-A3B on real Linux coding-agent tasks?

I ran 98 controlled local runs on a single RTX 3090 (a 58-run multi-compaction DOE plus 40 unmodified Terminal-Bench 2.0 Docker trials via Harbor + terminus-2) comparing PrismML's Ternary Bonsai 2.5 27B (5.93 GB, Qwen 3.8 lineage) against Qwen4-35B-A3B (30 GiB 4-bit MoE), both with and without a tiny stripped `<subtext>` working-memory register.

Three honest findings jumped straight out of the raw telemetry:

1. On all 6 Medium Terminal-Bench 2.0 tasks, the 5.93 GB ternary model tied 30 GiB Qwen4 6/6 (100%), and actually ran faster on Control (911s / 89.8K tok vs 1,032s / 97.8K tok).
Where the 5.1x larger MoE pulled cleanly ahead was the Hard tier (Qwen4 swept 2/2 Hard for 10/10 Control overall; Bonsai went 0/2 Hard for 7/10 overall). That draws a razor-sharp local routing boundary: run bread-and-butter Medium tasks on a 5.93 GB Bonsai pool (4 parallel workers in 20 GB VRAM) and escalate only Hard tasks to 30 GiB Qwen4.

2. Longer thinking chains HURT unconstrained models across compactions, while a ~105-word `<subtext>` register pins BOTH models at 53/56.
On Bonsai, scaling thinking budget 1024 -> 2048 -> 4096 made standard Control slide 49 -> 47 -> 42/56. With a single-layer ~105-word `<subtext>` register, both Qwen4 (102.5w, -38% tokens) and Bonsai (B=2048 at 107.7w, B=4096 at 106.3w, +11 checks) converged to the exact same 53/56 peak, before hitting a sharp register cliff around ~140-150 words.

3. On unmodified Terminal-Bench 2.0, stratifying by compliance revealed the real unlock.
On Qwen4's 9 matched passes, `<subtext>` cut tokens by -33.5% and wall time by -33.5% (and -61.3% tokens / -57.2% wall on the 2 Hard tasks!). Across all 4 tasks (both models) where `<subtext>` actually fired on >=50% of turns, it cut tokens -62.8% and wall time -55.4% (4 for 4). When terminus-2's JSON-only prompt suppressed `<subtext>` on Bonsai, prompt conflict added +85.9% friction.

Next up:
1. Testing terminus-2's XML parser (`parser_name=xml`) locally so strict-JSON doesn't fight `<subtext>`.
2. Training and testing BOTH learned `<subtext>` implementations (QLoRA distillation into non-thinking Qwen4 + a 2x2 architectural KV-graft ablation). Both pipelines are built, self-tested, and queued, just waiting for our paid Google Colab H100 audit to actually land an H100!

Full raw telemetry, zero-dependency transparent OpenAI proxy (`subtext_proxy.py`), and charts on GitHub:
https://github.com/ianbruton/qwen4-35b-local-setup/tree/main/subtext

#LLM #LocalAI #Qwen #AIAgents #MLOps #OpenSource
