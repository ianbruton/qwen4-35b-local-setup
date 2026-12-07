# LinkedIn Post Draft: The ~105-Word `<subtext>` Invariant

*(Attach 2x PNG exports of `subtext/charts/thinking_budget_phase_diagram.svg` and `subtext/charts/width_cliff_curve.svg`.)*

---

Longer reasoning chains can actually make coding agents WORSE across context compactions.

I just finished a 58-run (3,248-check) controlled experiment on a single local RTX 3090 testing a dead-simple idea: giving an LLM a tiny private `<subtext>` working-memory register at the end of each turn that gets stripped before the user/tool parser sees the output, and re-injected on future turns.

What surprised me wasn't just that it worked. It was how sharply the math converged across two very different architectures and precisions (Qwen4-35B-A3B 30 GiB 4-bit sparse MoE vs. Ternary Bonsai 2.5 27B 5.93 GB 1.76-bit ternary Qwen 3.8; both Qwen-lineage, so non-Qwen families are next):

1. Longer thinking budgets hurt unconstrained baselines across compactions.
On Bonsai 27B, scaling the reasoning budget from 1024 -> 2048 -> 4096 tokens caused the standard control baseline to slide from 49/56 -> 47/56 -> 42/56 (zero truncations, pure long-CoT state drift across 2-4 compactions).

2. A ~105-word `<subtext>` register pinned accuracy at 53/56 across BOTH models.
• Qwen4-35B-A3B (effort=low): 49/56 -> 53/56 (+4) at 102.5 words, while using 38% FEWER completion tokens and 36% LESS wall time.
• Bonsai 27B (budget=2048): 47/56 -> 53/56 (+6) at 107.7 words.
• Bonsai 27B (budget=4096): 42/56 -> 53/56 (+11 checks / +19.6pp) at 106.3 words.
All three hit the exact same sub-score ceiling: 23/24 early invariants, 30/32 late parameter overrides.

3. Bigger registers hit a sharp cliff around ~140-150 words.
Push the single-layer register past ~138-149 words and ALL THREE drop off a cliff (Qwen4 falls 53 -> 37/56 at 137.5w; Bonsai B=2048 falls 53 -> 34/56 at 148.8w; Bonsai B=4096 falls 53 -> 44/56 at 146.5w). Tight beat verbose every time, and 1 layer beat 2-3 layer hierarchies.

4. You don't need to modify your agent to try it.
I added a zero-dependency OpenAI-compatible proxy (`subtext_proxy.py`), full raw DOE telemetry, and strict-XML charts to my open-source local Qwen4 repo so anyone running `llama-server` can test it in one command:
https://github.com/ianbruton/qwen4-35b-local-setup/tree/main/subtext

Next up:
1. Running unmodified Terminal-Bench 2.0 (Docker + Harbor `terminus-2`) head-to-head on the 3090 (5.93 GB Bonsai 2.5 vs. 30 GiB Qwen4-35B-A3B).
2. Training and testing BOTH learned `<subtext>` implementations (QLoRA distillation into non-thinking Qwen4 + a 2x2 architectural KV-graft ablation). Both pipelines are built, self-tested, and queued, just waiting for our paid Google Colab H100 audit to actually land an H100!

#LLM #LocalAI #Qwen #AIAgents #MLOps #OpenSource
