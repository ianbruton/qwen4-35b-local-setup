#!/usr/bin/env python3
"""Generate strict-XML pure-SVG charts for the Dual-Channel <subtext> DOE study.

Reads `subtext/data/master_doe_report.json` and writes:
  - subtext/charts/thinking_budget_phase_diagram.svg
  - subtext/charts/width_cliff_curve.svg
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "master_doe_report.json"
CHARTS_DIR = ROOT / "charts"


def best_subtext(arms: dict[str, Any]) -> dict[str, Any]:
    cands = [v for k, v in arms.items() if k != "control"]
    return max(cands, key=lambda a: (a["checks_passed"], -a["total_predicted_tokens"]))


def render_phase_svg(report: dict[str, Any]) -> str:
    W, H = 960, 440
    bg, panel, grid = "#0f172a", "#1e293b", "#334155"
    fg, muted = "#f8fafc", "#94a3b8"
    cyan, green, rose, amber = "#38bdf8", "#10b981", "#f43f5e", "#f59e0b"

    profs = report["profiles"]
    budgets = [
        ("B=0", "bonsai-nothink"),
        ("B=512", "bonsai-think-b512"),
        ("B=1024", "bonsai-think-b1024"),
        ("B=2048", "bonsai-think-b2048"),
        ("B=4096", "bonsai-think-b4096"),
        ("B=∞", "bonsai-think"),
    ]
    pts_c, pts_s, labels_svg, dots_svg = [], [], [], []
    lx0, lx1, ly0, ly1 = 76, 510, 120, 355
    lw, lh = lx1 - lx0, ly1 - ly0

    def ly(score: float) -> float:
        return ly1 - (score / 56.0) * lh

    for idx, (blbl, pid) in enumerate(budgets):
        if pid not in profs:
            continue
        arms = profs[pid]
        sc_c = arms["control"]["checks_passed"]
        bs = best_subtext(arms)
        sc_s = bs["checks_passed"]
        px = lx0 + (idx / max(1, len(budgets) - 1)) * lw
        yc, ys = ly(sc_c), ly(sc_s)
        pts_c.append(f"{px:.1f},{yc:.1f}")
        pts_s.append(f"{px:.1f},{ys:.1f}")
        ys_lbl = ys - 10 if sc_s >= sc_c else ys + 16
        yc_lbl = yc + 16 if sc_s >= sc_c else yc - 10
        dots_svg.append(
            f'<circle cx="{px:.1f}" cy="{yc:.1f}" r="4.5" fill="{rose}" stroke="{fg}" stroke-width="1.2"/>'
            f'<circle cx="{px:.1f}" cy="{ys:.1f}" r="5.0" fill="{cyan}" stroke="{fg}" stroke-width="1.2"/>'
            f'<text x="{px:.1f}" y="{ys_lbl:.1f}" text-anchor="middle" fill="{cyan}" font-family="ui-monospace, monospace" font-size="10" font-weight="700">{sc_s}</text>'
            f'<text x="{px:.1f}" y="{yc_lbl:.1f}" text-anchor="middle" fill="{rose}" font-family="ui-monospace, monospace" font-size="10">{sc_c}</text>'
        )
        delta = sc_s - sc_c
        d_col = green if delta > 0 else muted
        d_str = f"{delta:+d}" if delta != 0 else "0"
        labels_svg.append(
            f'<text x="{px:.1f}" y="{ly1+18}" text-anchor="middle" fill="{fg}" font-family="ui-monospace, monospace" font-size="10">{blbl}</text>'
            f'<text x="{px:.1f}" y="{ly1+32}" text-anchor="middle" fill="{d_col}" font-family="ui-monospace, monospace" font-size="10" font-weight="700">{d_str}</text>'
        )

    # Right panel: Cross-architecture peak comparison (Qwen4-low, Bonsai B=2048, Bonsai B=4096)
    rx0, rx1, ry0, ry1 = 568, 905, 130, 355
    rw, rh = rx1 - rx0, ry1 - ry0
    groups = [
        ("Qwen4-35B\n(effort=low)", profs["qwen4-low"]["control"]["checks_passed"], profs["qwen4-low"]["k1_w120"]["checks_passed"], "102.5w | -38% tok"),
        ("Bonsai 27B\n(B=2048)", profs["bonsai-think-b2048"]["control"]["checks_passed"], profs["bonsai-think-b2048"]["k1_w200"]["checks_passed"], "107.7w | +6"),
        ("Bonsai 27B\n(B=4096)", profs["bonsai-think-b4096"]["control"]["checks_passed"], profs["bonsai-think-b4096"]["k1_w200"]["checks_passed"], "106.3w | +11"),
    ]
    rbars = []
    for gi, (glbl, vc, vs, note) in enumerate(groups):
        gx = rx0 + 18 + gi * 108
        hc = (vc / 56.0) * rh
        hs = (vs / 56.0) * rh
        rbars.append(
            f'<rect x="{gx}" y="{ry1-hc:.1f}" width="34" height="{hc:.1f}" fill="{rose}" rx="3" opacity="0.88"/>'
            f'<text x="{gx+17}" y="{ry1-hc-5:.1f}" text-anchor="middle" fill="{rose}" font-family="ui-monospace, monospace" font-size="10">{vc}</text>'
            f'<rect x="{gx+40}" y="{ry1-hs:.1f}" width="34" height="{hs:.1f}" fill="{cyan}" rx="3" opacity="0.95"/>'
            f'<text x="{gx+57}" y="{ry1-hs-5:.1f}" text-anchor="middle" fill="{cyan}" font-family="ui-monospace, monospace" font-size="10" font-weight="700">{vs}</text>'
            f'<text x="{gx+37}" y="{ry1+16}" text-anchor="middle" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="10">{glbl.splitlines()[0]}</text>'
            f'<text x="{gx+37}" y="{ry1+29}" text-anchor="middle" fill="{muted}" font-family="ui-monospace, monospace" font-size="9">{glbl.splitlines()[1]}</text>'
            f'<text x="{gx+37}" y="{ry1+42}" text-anchor="middle" fill="{green}" font-family="ui-monospace, monospace" font-size="9">{note}</text>'
        )

    y_ticks_l = []
    for v in (0, 14, 28, 42, 56):
        gy = ly(v)
        y_ticks_l.append(
            f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx1}" y2="{gy:.1f}" stroke="{grid}" stroke-width="1" stroke-dasharray="3,4"/>'
            f'<text x="{lx0-8}" y="{gy+4:.1f}" text-anchor="end" fill="{muted}" font-family="ui-monospace, monospace" font-size="10">{v}</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="{bg}" rx="12"/>
  <text x="36" y="38" fill="{fg}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="20" font-weight="700">
    Dual-Channel &lt;subtext&gt; Eliminates Long-CoT Compaction Drift Across Architectures
  </text>
  <text x="36" y="58" fill="{muted}" font-family="ui-monospace, monospace" font-size="12">
    56 deterministic checks (24 early L2/L3 invariants + 32 late L1 overrides) across 0, 2, and 4 context compactions
  </text>

  <!-- Left panel -->
  <rect x="36" y="74" width="496" height="342" fill="{panel}" rx="8"/>
  <text x="52" y="96" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="13" font-weight="600">
    1. Bonsai 2.5 27B: Control Decays vs &lt;subtext&gt; Anchor (B = 0 → ∞)
  </text>
  {"".join(y_ticks_l)}
  <polyline fill="none" stroke="{rose}" stroke-width="2.5" points="{" ".join(pts_c)}"/>
  <polyline fill="none" stroke="{cyan}" stroke-width="3.0" points="{" ".join(pts_s)}"/>
  {"".join(dots_svg)}
  {"".join(labels_svg)}
  <rect x="330" y="102" width="10" height="10" fill="{cyan}" rx="2"/>
  <text x="345" y="111" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="10">Best &lt;subtext&gt;</text>
  <rect x="438" y="102" width="10" height="10" fill="{rose}" rx="2"/>
  <text x="453" y="111" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="10">Control</text>

  <!-- Right panel -->
  <rect x="546" y="74" width="378" height="342" fill="{panel}" rx="8"/>
  <text x="562" y="96" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="13" font-weight="600">
    2. Universal ~105-Word Peak (53/56)
  </text>
  <text x="562" y="112" fill="{muted}" font-family="ui-monospace, monospace" font-size="10">
    Identical L2=23/24, L1=30/32 across MoE &amp; Dense
  </text>
  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="{grid}" stroke-width="1"/>
  <line x1="{rx0}" y1="{ry1 - (53.0/56.0)*rh:.1f}" x2="{rx1}" y2="{ry1 - (53.0/56.0)*rh:.1f}" stroke="{amber}" stroke-width="1" stroke-dasharray="4,4"/>
  <text x="{rx0}" y="{ry1 - (53.0/56.0)*rh - 16:.1f}" fill="{amber}" font-family="ui-monospace, monospace" font-size="10">53/56 ceiling</text>
  {"".join(rbars)}
</svg>
'''
    return svg


def render_width_cliff_svg(report: dict[str, Any]) -> str:
    W, H = 960, 420
    bg, panel, grid = "#0f172a", "#1e293b", "#334155"
    fg, muted = "#f8fafc", "#94a3b8"
    profs = report["profiles"]

    series = [
        ("Qwen4-35B (effort=low)", "qwen4-low", "#38bdf8"),
        ("Bonsai 27B (B=4096)", "bonsai-think-b4096", "#10b981"),
        ("Bonsai 27B (B=2048)", "bonsai-think-b2048", "#f59e0b"),
        ("Bonsai 27B (B=1024)", "bonsai-think-b1024", "#a78bfa"),
        ("Bonsai 27B (B=512)", "bonsai-think-b512", "#f43f5e"),
    ]
    x0, x1, y0, y1 = 80, 905, 112, 355
    pw, ph = x1 - x0, y1 - y0
    w_min, w_max = 60.0, 260.0

    def wx(w: float) -> float:
        return x0 + ((max(w_min, min(w_max, w)) - w_min) / (w_max - w_min)) * pw

    def wy(s: float) -> float:
        return y1 - (max(25.0, min(56.0, s)) - 25.0) / (56.0 - 25.0) * ph

    # Sweet spot & cliff shading
    sweet_x0, sweet_x1 = wx(95), wx(115)
    cliff_x0, cliff_x1 = wx(135), wx(155)

    curves_svg = []
    legend_svg = []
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
        curves_svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{pts_str}"/>')
        for w, s in pts_raw:
            curves_svg.append(
                f'<circle cx="{wx(w):.1f}" cy="{wy(s):.1f}" r="4.5" fill="{col}" stroke="{fg}" stroke-width="1.2"/>'
            )
        lx = 56 + si * 176
        legend_svg.append(
            f'<rect x="{lx}" y="388" width="10" height="10" fill="{col}" rx="2"/>'
            f'<text x="{lx+15}" y="397" fill="{fg}" font-family="ui-sans-serif, sans-serif" font-size="10">{lbl}</text>'
        )

    guides = []
    for sv in (30, 35, 40, 45, 50, 55):
        gy = wy(sv)
        guides.append(
            f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="{grid}" stroke-width="1" stroke-dasharray="3,4"/>'
            f'<text x="{x0-8}" y="{gy+4:.1f}" text-anchor="end" fill="{muted}" font-family="ui-monospace, monospace" font-size="10">{sv}</text>'
        )
    for wv in (80, 100, 120, 140, 160, 180, 200, 220, 240):
        gx = wx(wv)
        guides.append(
            f'<text x="{gx:.1f}" y="{y1+16}" text-anchor="middle" fill="{muted}" font-family="ui-monospace, monospace" font-size="10">{wv}w</text>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <rect width="{W}" height="{H}" fill="{bg}" rx="12"/>
  <text x="36" y="38" fill="{fg}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="20" font-weight="700">
    Register Width vs Accuracy: The ~105-Word Sweet Spot and ~140-150w Cliff
  </text>
  <text x="36" y="58" fill="{muted}" font-family="ui-monospace, monospace" font-size="12">
    Actual emitted &lt;subtext&gt; words (single-layer K=1) vs checks passed (/56) across thinking budgets
  </text>

  <rect x="36" y="74" width="888" height="334" fill="{panel}" rx="8"/>
  <rect x="{sweet_x0:.1f}" y="{y0}" width="{sweet_x1-sweet_x0:.1f}" height="{ph}" fill="#10b981" opacity="0.14"/>
  <text x="{(sweet_x0+sweet_x1)/2:.1f}" y="{y0-8}" text-anchor="middle" fill="#10b981" font-family="ui-monospace, monospace" font-size="10" font-weight="700">~105w peak (53/56)</text>
  <rect x="{cliff_x0:.1f}" y="{y0}" width="{cliff_x1-cliff_x0:.1f}" height="{ph}" fill="#f43f5e" opacity="0.13"/>
  <text x="{(cliff_x0+cliff_x1)/2:.1f}" y="{y0-8}" text-anchor="middle" fill="#f43f5e" font-family="ui-monospace, monospace" font-size="10" font-weight="700">~140-150w cliff</text>
  {"".join(guides)}
  {"".join(curves_svg)}
  {"".join(legend_svg)}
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
    print("Generated strict-XML SVGs in", CHARTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
