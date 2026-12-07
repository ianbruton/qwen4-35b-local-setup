#!/usr/bin/env python3
"""Generate crisp, high-contrast, strict-XML pure-SVG charts for the Dual-Channel <subtext> study.

Designed for effortless legibility in narrow Markdown previews, GitHub READMEs, and mobile feeds:
minimum 13px typography, high-contrast labels on dark slate, generous vertical layout.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "master_doe_report.json"
CHARTS_DIR = ROOT / "charts"

FONT_SANS = "Inter, ui-sans-serif, system-ui, -apple-system, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, monospace"


def best_subtext(arms: dict[str, Any]) -> dict[str, Any]:
    cands = [v for k, v in arms.items() if k != "control"]
    return max(cands, key=lambda a: (a["checks_passed"], -a["total_predicted_tokens"]))


def render_phase_svg(report: dict[str, Any]) -> str:
    """Vertically stacked 2-panel SVG (880x680) with large, high-contrast 13px-22px typography."""
    W, H = 880, 690
    bg, panel, grid = "#0f172a", "#1e293b", "#334155"
    fg, subfg = "#ffffff", "#cbd5e1"
    cyan, green, rose, rose_hi, amber = "#38bdf8", "#34d399", "#f43f5e", "#fda4af", "#fbbf24"

    profs = report["profiles"]
    budgets = [
        ("B = 0", "bonsai-nothink"),
        ("B = 512", "bonsai-think-b512"),
        ("B = 1024", "bonsai-think-b1024"),
        ("B = 2048", "bonsai-think-b2048"),
        ("B = 4096", "bonsai-think-b4096"),
        ("B = ∞", "bonsai-think"),
    ]

    # Top panel: Bonsai B=0..inf line chart (x: 84..820, y: 140..325)
    lx0, lx1, ly0, ly1 = 84, 820, 146, 324
    lw, lh = lx1 - lx0, ly1 - ly0

    def ly(score: float) -> float:
        return ly1 - (score / 56.0) * lh

    pts_c, pts_s, dots_svg, xlabels_svg = [], [], [], []
    for idx, (blbl, pid) in enumerate(budgets):
        if pid not in profs:
            continue
        arms = profs[pid]
        sc_c = arms["control"]["checks_passed"]
        sc_s = best_subtext(arms)["checks_passed"]
        px = lx0 + (idx / max(1, len(budgets) - 1)) * lw
        yc, ys = ly(sc_c), ly(sc_s)
        pts_c.append(f"{px:.1f},{yc:.1f}")
        pts_s.append(f"{px:.1f},{ys:.1f}")
        ys_lbl = ys - 14 if sc_s >= sc_c else ys + 22
        yc_lbl = yc + 22 if sc_s >= sc_c else yc - 14
        dots_svg.append(
            f'<circle cx="{px:.1f}" cy="{yc:.1f}" r="6" fill="{rose}" stroke="{fg}" stroke-width="1.8"/>'
            f'<circle cx="{px:.1f}" cy="{ys:.1f}" r="6.5" fill="{cyan}" stroke="{fg}" stroke-width="1.8"/>'
            f'<text x="{px:.1f}" y="{ys_lbl:.1f}" text-anchor="middle" fill="{cyan}" font-family="{FONT_MONO}" font-size="14" font-weight="700">{sc_s}</text>'
            f'<text x="{px:.1f}" y="{yc_lbl:.1f}" text-anchor="middle" fill="{rose_hi}" font-family="{FONT_MONO}" font-size="14" font-weight="700">{sc_c}</text>'
        )
        delta = sc_s - sc_c
        d_col = green if delta > 0 else subfg
        d_str = f"{delta:+d}" if delta != 0 else "0"
        xlabels_svg.append(
            f'<text x="{px:.1f}" y="{ly1+24}" text-anchor="middle" fill="{fg}" font-family="{FONT_MONO}" font-size="13" font-weight="600">{blbl}</text>'
            f'<text x="{px:.1f}" y="{ly1+44}" text-anchor="middle" fill="{d_col}" font-family="{FONT_MONO}" font-size="13" font-weight="700">{d_str}</text>'
        )

    y_ticks = []
    for v in (0, 14, 28, 42, 56):
        gy = ly(v)
        y_ticks.append(
            f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx1}" y2="{gy:.1f}" stroke="{grid}" stroke-width="1.2" stroke-dasharray="4,4"/>'
            f'<text x="{lx0-12}" y="{gy+5:.1f}" text-anchor="end" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">{v}</text>'
        )

    # Bottom panel: Cross-architecture bar comparison (x: 84..820, y: 455..605)
    rx0, rx1, ry0, ry1 = 84, 820, 464, 602
    rh = ry1 - ry0
    groups = [
        ("Qwen4-35B (effort=low)", profs["qwen4-low"]["control"]["checks_passed"], profs["qwen4-low"]["k1_w120"]["checks_passed"], "102.5w  |  -38% tokens"),
        ("Bonsai 27B (B=2048)", profs["bonsai-think-b2048"]["control"]["checks_passed"], profs["bonsai-think-b2048"]["k1_w200"]["checks_passed"], "107.7w  |  +6 checks"),
        ("Bonsai 27B (B=4096)", profs["bonsai-think-b4096"]["control"]["checks_passed"], profs["bonsai-think-b4096"]["k1_w200"]["checks_passed"], "106.3w  |  +11 checks"),
    ]
    rbars = []
    for gi, (glbl, vc, vs, note) in enumerate(groups):
        gx = 136 + gi * 242
        hc = (vc / 56.0) * rh
        hs = (vs / 56.0) * rh
        rbars.append(
            f'<rect x="{gx}" y="{ry1-hc:.1f}" width="62" height="{hc:.1f}" fill="{rose}" rx="5" opacity="0.92"/>'
            f'<text x="{gx+31}" y="{ry1-hc+22:.1f}" text-anchor="middle" fill="{fg}" font-family="{FONT_MONO}" font-size="16" font-weight="800">{vc}</text>'
            f'<rect x="{gx+72}" y="{ry1-hs:.1f}" width="62" height="{hs:.1f}" fill="{cyan}" rx="5"/>'
            f'<text x="{gx+103}" y="{ry1-hs+22:.1f}" text-anchor="middle" fill="{bg}" font-family="{FONT_MONO}" font-size="16" font-weight="800">{vs}</text>'
            f'<text x="{gx+67}" y="{ry1+24}" text-anchor="middle" fill="{fg}" font-family="{FONT_SANS}" font-size="14" font-weight="700">{glbl}</text>'
            f'<text x="{gx+67}" y="{ry1+44}" text-anchor="middle" fill="{green}" font-family="{FONT_MONO}" font-size="13" font-weight="600">{note}</text>'
        )

    ceil_y = ry1 - (53.0 / 56.0) * rh
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="{bg}" rx="14"/>
  <text x="36" y="42" fill="{fg}" font-family="{FONT_SANS}" font-size="22" font-weight="800">
    Dual-Channel &lt;subtext&gt; Eliminates Long-CoT Compaction Drift
  </text>
  <text x="36" y="66" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">
    56 deterministic checks (24 early invariants + 32 late overrides) across 0, 2, and 4 compactions
  </text>

  <!-- Panel 1 -->
  <rect x="28" y="84" width="824" height="298" fill="{panel}" rx="10"/>
  <text x="48" y="114" fill="{fg}" font-family="{FONT_SANS}" font-size="16" font-weight="700">
    1. Bonsai 2.5 27B: Control Decays vs &lt;subtext&gt; Anchor (B = 0 → ∞)
  </text>
  <rect x="592" y="100" width="13" height="13" fill="{cyan}" rx="3"/>
  <text x="612" y="112" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">Best &lt;subtext&gt;</text>
  <rect x="738" y="100" width="13" height="13" fill="{rose}" rx="3"/>
  <text x="758" y="112" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">Control</text>
  {"".join(y_ticks)}
  <polyline fill="none" stroke="{rose}" stroke-width="3.2" points="{" ".join(pts_c)}"/>
  <polyline fill="none" stroke="{cyan}" stroke-width="4.0" points="{" ".join(pts_s)}"/>
  {"".join(dots_svg)}
  {"".join(xlabels_svg)}

  <!-- Panel 2 -->
  <rect x="28" y="398" width="824" height="266" fill="{panel}" rx="10"/>
  <text x="48" y="428" fill="{fg}" font-family="{FONT_SANS}" font-size="16" font-weight="700">
    2. Consistent ~105-Word Peak: 30 GiB Sparse MoE vs 5.9 GB 1.76-Bit Ternary (53/56)
  </text>
  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{grid}" stroke-width="1.5"/>
  <line x1="{rx0}" y1="{ceil_y:.1f}" x2="{rx1}" y2="{ceil_y:.1f}" stroke="{amber}" stroke-width="1.5" stroke-dasharray="5,4"/>
  <text x="{rx0}" y="{ceil_y-8:.1f}" fill="{amber}" font-family="{FONT_MONO}" font-size="13" font-weight="700">53/56 ceiling</text>
  {"".join(rbars)}
</svg>
'''
    return svg


def render_width_cliff_svg(report: dict[str, Any]) -> str:
    """High-contrast 880x480 register width vs score curve with 13px-22px typography."""
    W, H = 880, 480
    bg, panel, grid = "#0f172a", "#1e293b", "#334155"
    fg, subfg = "#ffffff", "#cbd5e1"
    profs = report["profiles"]

    series = [
        ("Qwen4-35B (effort=low)", "qwen4-low", "#38bdf8"),
        ("Bonsai 27B (B=4096)", "bonsai-think-b4096", "#34d399"),
        ("Bonsai 27B (B=2048)", "bonsai-think-b2048", "#fbbf24"),
        ("Bonsai 27B (B=1024)", "bonsai-think-b1024", "#c084fc"),
        ("Bonsai 27B (B=512)", "bonsai-think-b512", "#fb7185"),
    ]
    x0, x1, y0, y1 = 78, 822, 134, 372
    pw, ph = x1 - x0, y1 - y0
    w_min, w_max = 60.0, 260.0

    def wx(w: float) -> float:
        return x0 + ((max(w_min, min(w_max, w)) - w_min) / (w_max - w_min)) * pw

    def wy(s: float) -> float:
        return y1 - (max(28.0, min(56.0, s)) - 28.0) / (56.0 - 28.0) * ph

    sweet_x0, sweet_x1 = wx(95), wx(115)
    cliff_x0, cliff_x1 = wx(135), wx(155)

    curves_svg = []
    legend_svg = []
    # Two clean legend rows below axis so font size can be 13px bold with zero crowding
    for si, (lbl, pid, col) in enumerate(series):
        if pid not in profs:
            continue
        arms = profs[pid]
        pts_raw = []
        for aid in ("k1_w120", "k1_w200", "k1_w360"):
            if aid in arms:
                a = arms[aid]
                pts_raw.append((float(a["mean_total_words"]), float(a["checks_passed"])))
        pts_raw.sort()
        pts_str = " ".join(f"{wx(w):.1f},{wy(s):.1f}" for w, s in pts_raw)
        curves_svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="3.2" points="{pts_str}"/>')
        for w, s in pts_raw:
            curves_svg.append(
                f'<circle cx="{wx(w):.1f}" cy="{wy(s):.1f}" r="6" fill="{col}" stroke="{fg}" stroke-width="1.6"/>'
            )
        row = 0 if si < 3 else 1
        col_i = si if si < 3 else si - 3
        lx = 62 + col_i * 268
        ly_leg = 414 + row * 24
        legend_svg.append(
            f'<rect x="{lx}" y="{ly_leg-10}" width="13" height="13" fill="{col}" rx="3"/>'
            f'<text x="{lx+20}" y="{ly_leg+1}" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">{lbl}</text>'
        )

    guides = []
    for sv in (30, 35, 40, 45, 50, 55):
        gy = wy(sv)
        guides.append(
            f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="{grid}" stroke-width="1.2" stroke-dasharray="4,4"/>'
            f'<text x="{x0-12}" y="{gy+5:.1f}" text-anchor="end" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">{sv}</text>'
        )
    for wv in (80, 100, 120, 140, 160, 180, 200, 220, 240):
        gx = wx(wv)
        guides.append(
            f'<text x="{gx:.1f}" y="{y1+22}" text-anchor="middle" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">{wv}w</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="{bg}" rx="14"/>
  <text x="36" y="42" fill="{fg}" font-family="{FONT_SANS}" font-size="22" font-weight="800">
    Register Width vs Accuracy: ~105w Peak and ~140-150w Cliff
  </text>
  <text x="36" y="66" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">
    Actual emitted &lt;subtext&gt; words (K=1) vs checks passed (/56) across thinking budgets
  </text>

  <rect x="28" y="84" width="824" height="376" fill="{panel}" rx="10"/>
  <rect x="{sweet_x0:.1f}" y="{y0}" width="{sweet_x1-sweet_x0:.1f}" height="{ph}" fill="#34d399" opacity="0.16"/>
  <text x="{(sweet_x0+sweet_x1)/2:.1f}" y="{y0-12}" text-anchor="middle" fill="#34d399" font-family="{FONT_MONO}" font-size="13" font-weight="700">~105w peak (53/56)</text>
  <rect x="{cliff_x0:.1f}" y="{y0}" width="{cliff_x1-cliff_x0:.1f}" height="{ph}" fill="#fb7185" opacity="0.15"/>
  <text x="{(cliff_x0+cliff_x1)/2:.1f}" y="{y0-12}" text-anchor="middle" fill="#fda4af" font-family="{FONT_MONO}" font-size="13" font-weight="700">~140-150w cliff</text>
  {"".join(guides)}
  {"".join(curves_svg)}
  {"".join(legend_svg)}
</svg>
'''
    return svg


def render_tb2_h2h_svg(b_data: dict[str, Any], q_data: dict[str, Any]) -> str:
    """Stacked 2-panel 880x700 SVG: (1) 5.93 GB Bonsai vs 30 GiB Qwen4 by tier; (2) 4-pile <subtext> token delta."""
    W, H = 880, 700
    bg, panel, grid = "#0f172a", "#1e293b", "#334155"
    fg, subfg = "#ffffff", "#cbd5e1"
    cyan, green, rose, amber = "#38bdf8", "#34d399", "#fb7185", "#fbbf24"

    tiers = {
        "fix-git": "Easy", "overfull-hbox": "Easy",
        "regex-log": "Medium", "log-summary-date-ranges": "Medium",
        "multi-source-data-merger": "Medium", "sqlite-db-truncate": "Medium",
        "openssl-selfsigned-cert": "Medium", "nginx-request-logging": "Medium",
        "configure-git-webserver": "Hard", "cancel-async-tasks": "Hard",
    }

    def pct(d: dict[str, Any], tier: str | None, arm: str) -> tuple[int, int]:
        ts = [t for t in d["tasks"] if (tier is None or tiers[t] == tier)]
        p = sum(1 for t in ts if d["results"][t][arm]["passed"])
        return p, len(ts)

    # Panel 1: Grouped pass-rate bars (Control) across Easy / Medium / Hard / Overall
    p1_y0, p1_y1 = 154, 314
    p1_h = p1_y1 - p1_y0
    p1_groups = [
        ("Easy (2)", pct(b_data, "Easy", "control"), pct(q_data, "Easy", "control")),
        ("Medium (6)", pct(b_data, "Medium", "control"), pct(q_data, "Medium", "control")),
        ("Hard (2)", pct(b_data, "Hard", "control"), pct(q_data, "Hard", "control")),
        ("All 10 Tasks", pct(b_data, None, "control"), pct(q_data, None, "control")),
    ]
    p1_bars = []
    for gi, (lbl, (bp, bn), (qp, qn)) in enumerate(p1_groups):
        gx = 104 + gi * 184
        bh = (bp / bn) * p1_h
        qh = (qp / qn) * p1_h
        b_txt = f"{bp}/{bn}"
        q_txt = f"{qp}/{qn}"
        p1_bars.append(
            f'<rect x="{gx}" y="{p1_y1 - bh:.1f}" width="54" height="{max(4.0, bh):.1f}" fill="{amber}" rx="5"/>'
            f'<text x="{gx+27}" y="{(p1_y1 - bh + 22) if bh >= 34 else (p1_y1 - bh - 8):.1f}" text-anchor="middle" '
            f'fill="{bg if bh >= 34 else amber}" font-family="{FONT_MONO}" font-size="14" font-weight="800">{b_txt}</text>'
            f'<rect x="{gx+62}" y="{p1_y1 - qh:.1f}" width="54" height="{max(4.0, qh):.1f}" fill="{cyan}" rx="5"/>'
            f'<text x="{gx+89}" y="{(p1_y1 - qh + 22) if qh >= 34 else (p1_y1 - qh - 8):.1f}" text-anchor="middle" '
            f'fill="{bg if qh >= 34 else cyan}" font-family="{FONT_MONO}" font-size="14" font-weight="800">{q_txt}</text>'
            f'<text x="{gx+58}" y="{p1_y1+24}" text-anchor="middle" fill="{fg}" font-family="{FONT_SANS}" font-size="14" font-weight="700">{lbl}</text>'
        )
    # Callout under Medium
    p1_bars.append(
        f'<text x="346" y="{p1_y1+44}" text-anchor="middle" fill="{green}" font-family="{FONT_MONO}" font-size="12" font-weight="700">6/6 tie (Bonsai faster!)</text>'
    )

    p1_grid = []
    for pct_v in (0, 50, 100):
        gy = p1_y1 - (pct_v / 100.0) * p1_h
        p1_grid.append(
            f'<line x1="80" y1="{gy:.1f}" x2="822" y2="{gy:.1f}" stroke="{grid}" stroke-width="1.2" stroke-dasharray="4,4"/>'
            f'<text x="70" y="{gy+5:.1f}" text-anchor="end" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">{pct_v}%</text>'
        )

    # Panel 2: Stratified <subtext> completion-token delta (%) vs Control (diverging around x_zero)
    def tok_delta(d: dict[str, Any], ts: list[str]) -> tuple[float, float]:
        ct = sum(d["results"][t]["control"]["proxy_completion_tokens"] for t in ts)
        st = sum(d["results"][t]["subtext"]["proxy_completion_tokens"] for t in ts)
        cw = sum(d["results"][t]["control"]["wall_s"] for t in ts)
        sw = sum(d["results"][t]["subtext"]["wall_s"] for t in ts)
        return 100.0 * (st - ct) / max(1, ct), 100.0 * (sw - cw) / max(1e-6, cw)

    b_pass = [t for t in b_data["tasks"] if b_data["results"][t]["control"]["passed"] and b_data["results"][t]["subtext"]["passed"]]
    b_comp = [t for t in b_pass if b_data["results"][t]["subtext"]["subtext_turns"] / max(1, b_data["results"][t]["subtext"]["proxy_turns"]) >= 0.5]
    b_supp = [t for t in b_pass if t not in b_comp]
    b_fail = [t for t in b_data["tasks"] if not b_data["results"][t]["control"]["passed"] and not b_data["results"][t]["subtext"]["passed"]]
    q_pass = [t for t in q_data["tasks"] if q_data["results"][t]["control"]["passed"] and q_data["results"][t]["subtext"]["passed"]]
    q_comp = [t for t in q_pass if q_data["results"][t]["subtext"]["subtext_turns"] / max(1, q_data["results"][t]["subtext"]["proxy_turns"]) >= 0.5]
    q_hard = [t for t in q_data["tasks"] if tiers[t] == "Hard"]

    # Combined complied (>=50% turns) across both models
    ct_c = sum(b_data["results"][t]["control"]["proxy_completion_tokens"] for t in b_comp) + sum(q_data["results"][t]["control"]["proxy_completion_tokens"] for t in q_comp)
    st_c = sum(b_data["results"][t]["subtext"]["proxy_completion_tokens"] for t in b_comp) + sum(q_data["results"][t]["subtext"]["proxy_completion_tokens"] for t in q_comp)
    cw_c = sum(b_data["results"][t]["control"]["wall_s"] for t in b_comp) + sum(q_data["results"][t]["control"]["wall_s"] for t in q_comp)
    sw_c = sum(b_data["results"][t]["subtext"]["wall_s"] for t in b_comp) + sum(q_data["results"][t]["subtext"]["wall_s"] for t in q_comp)
    comb_dt = 100.0 * (st_c - ct_c) / max(1, ct_c)
    comb_dw = 100.0 * (sw_c - cw_c) / max(1e-6, cw_c)

    qh_dt, qh_dw = tok_delta(q_data, q_hard)
    qp_dt, qp_dw = tok_delta(q_data, q_pass)
    bf_dt, bf_dw = tok_delta(b_data, b_fail)
    bs_dt, bs_dw = tok_delta(b_data, b_supp)

    piles = [
        ("Complied ≥50% (Both, n=4)", comb_dt, f"{comb_dt:+.1f}% tok | {comb_dw:+.1f}% wall", green),
        ("Qwen4 Hard PASS (n=2)", qh_dt, f"{qh_dt:+.1f}% tok | {qh_dw:+.1f}% wall", green),
        ("Qwen4 Matched PASS (n=9)", qp_dt, f"{qp_dt:+.1f}% tok | {qp_dw:+.1f}% wall", cyan),
        ("Bonsai Matched FAIL (n=3)", bf_dt, f"{bf_dt:+.1f}% wasted | {bf_dw:+.1f}% wall", cyan),
        ("Bonsai Suppressed &lt;50% (n=4)", bs_dt, f"{bs_dt:+.1f}% friction | {bs_dw:+.1f}% wall", rose),
    ]

    x_zero = 530.0
    scale = 2.0  # 100% -> 200px
    p2_rows = []
    for idx, (plbl, dval, dnote, col) in enumerate(piles):
        ry = 468 + idx * 40
        bw = min(240.0, abs(dval) * scale)
        bx = x_zero - bw if dval < 0 else x_zero
        if dval < 0:
            note_x = x_zero + 10
            anchor = "start"
        else:
            note_x = x_zero - 10
            anchor = "end"
        p2_rows.append(
            f'<text x="48" y="{ry+18}" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">{plbl}</text>'
            f'<rect x="{bx:.1f}" y="{ry}" width="{bw:.1f}" height="26" fill="{col}" rx="4" opacity="0.92"/>'
            f'<text x="{note_x:.1f}" y="{ry+18}" text-anchor="{anchor}" fill="{col}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{dnote}</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="{bg}" rx="14"/>
  <text x="36" y="42" fill="{fg}" font-family="{FONT_SANS}" font-size="22" font-weight="800">
    Terminal-Bench 2.0 (40 Docker Trials): 5.93 GB Bonsai vs 30 GiB Qwen4
  </text>
  <text x="36" y="66" fill="{subfg}" font-family="{FONT_MONO}" font-size="13">
    Unmodified Harbor 0.28 + terminus-2 | Single RTX 3090 (24 GB) | Deterministic pytest grading
  </text>

  <!-- Panel 1 -->
  <rect x="28" y="84" width="824" height="294" fill="{panel}" rx="10"/>
  <text x="48" y="114" fill="{fg}" font-family="{FONT_SANS}" font-size="16" font-weight="700">
    1. Pass Rate by Difficulty Tier (Control Baseline)
  </text>
  <rect x="466" y="100" width="13" height="13" fill="{amber}" rx="3"/>
  <text x="486" y="112" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">Bonsai 2.5 (5.93 GB)</text>
  <rect x="652" y="100" width="13" height="13" fill="{cyan}" rx="3"/>
  <text x="672" y="112" fill="{fg}" font-family="{FONT_SANS}" font-size="13" font-weight="600">Qwen4-35B (30 GiB)</text>
  {"".join(p1_grid)}
  {"".join(p1_bars)}

  <!-- Panel 2 -->
  <rect x="28" y="394" width="824" height="284" fill="{panel}" rx="10"/>
  <text x="48" y="424" fill="{fg}" font-family="{FONT_SANS}" font-size="16" font-weight="700">
    2. Stratified &lt;subtext&gt; Token Efficiency vs Control (Left = Fewer Tokens)
  </text>
  <text x="48" y="446" fill="{subfg}" font-family="{FONT_MONO}" font-size="12">
    When &lt;subtext&gt; fires (&gt;=50% turns), tokens drop -62.8%; JSON-only suppression adds friction
  </text>
  <line x1="{x_zero:.1f}" y1="460" x2="{x_zero:.1f}" y2="664" stroke="{subfg}" stroke-width="1.5" stroke-dasharray="4,3"/>
  {"".join(p2_rows)}
</svg>
'''
    return svg


def main() -> int:
    report = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    s1 = render_phase_svg(report)
    s2 = render_width_cliff_svg(report)
    ET.fromstring(s1)
    ET.fromstring(s2)
    (CHARTS_DIR / "thinking_budget_phase_diagram.svg").write_text(s1, encoding="utf-8")
    (CHARTS_DIR / "width_cliff_curve.svg").write_text(s2, encoding="utf-8")
    tb_b = ROOT / "data" / "tb2_h2h10_bonsai.json"
    tb_q = ROOT / "data" / "tb2_h2h10_qwen4.json"
    if tb_b.exists() and tb_q.exists():
        s3 = render_tb2_h2h_svg(
            json.loads(tb_b.read_text(encoding="utf-8")),
            json.loads(tb_q.read_text(encoding="utf-8")),
        )
        ET.fromstring(s3)
        (CHARTS_DIR / "terminal_bench_h2h.svg").write_text(s3, encoding="utf-8")
    print("Generated crisp high-contrast SVGs in", CHARTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
