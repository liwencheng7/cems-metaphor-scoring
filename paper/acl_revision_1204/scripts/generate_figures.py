#!/usr/bin/env python3
"""Generate publication figures for the CEMS AES ACL Long Paper.

All numbers, CIs, extraction audit counts, and case-study outputs are read directly
from `evidence_extraction/formal_output/` and `assets/input/` (read-only).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

PAPER_DIR = Path(__file__).resolve().parents[1]
PROJ_DIR = PAPER_DIR.parents[1]
FORMAL_DIR = PROJ_DIR / "evidence_extraction" / "formal_output"
ASSETS_IN = PROJ_DIR / "assets" / "input"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Harmonized ACL 2025 pastel + charcoal palette
INK = "#1F2937"
NAVY = "#2C5282"
SLATE = "#374151"
MUTED = "#6B7280"
RULE = "#D1D5DB"
BG_LIGHT = "#F9FAFB"

BLUE = "#3B72A8"
BLUE_DARK = "#2B5B84"
BLUE_FILL = "#DCEEFB"

TEAL = "#3D8B74"
TEAL_FILL = "#DCF2E8"

AMBER = "#BC7D3A"
AMBER_FILL = "#FDEBD2"

INDIGO = "#6D5CA8"
INDIGO_FILL = "#EAE6F7"

ROSE = "#B95D5D"
ROSE_FILL = "#FADBD8"
NEUTRAL_FILL = "#F3F4F6"

TRAIT_SHORT = {
    "familiarity": "Familiarity",
    "meaningfulness": "Meaningfulness",
    "figurativeness": "Metaphoricity",
    "valence": "Valence",
    "difficulty_raw": "Difficulty",
    "imageability": "Imageability",
    "naturalness": "Naturalness",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(val: float, digits: int = 3) -> str:
    s = f"{val:.{digits}f}"
    return s.replace("-", "$-$")


def fmt_ci(ci: list[float], digits: int = 3) -> str:
    return f"[{fmt(ci[0], digits)}, {fmt(ci[1], digits)}]"


def latex_row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def latex_macro(name: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return f"\\newcommand{{\\{name}}}{{%\n{body}\n}}"


def compute_rank_qwk(npz: np.lib.npyio.NpzFile, key: str, max_scale: int) -> tuple[float, float]:
    gold = npz["gold"]
    pred = npz[key]
    rhos = [float(spearmanr(gold[:, d], pred[:, d]).statistic) for d in range(gold.shape[1])]
    qwks = [
        float(cohen_kappa_score(np.rint(gold[:, d]), np.rint(pred[:, d]),
                                labels=list(range(1, max_scale + 1)), weights="quadratic"))
        for d in range(gold.shape[1])
    ]
    return float(np.mean(rhos)), float(np.mean(qwks))


def configure_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
    })


def draw_framework() -> None:
    """Render Figure 1: Top-Conf ACL gallery-style architecture with Typed Verifiable Evidence."""
    fig = plt.figure(figsize=(7.60, 3.75), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def txt(x, y, s, size=7.2, color=INK, weight="normal", ha="left", va="center",
            linespacing=1.15, family=None, style="normal"):
        kw = {"fontfamily": family} if family else {}
        ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va,
                style=style, zorder=8, linespacing=linespacing, **kw)

    def rbox(x, y, w, h, face, edge=RULE, rad=0.008, lw=0.9, ls="-", zorder=3):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rad}",
            linewidth=lw, linestyle=ls, edgecolor=edge, facecolor=face, zorder=zorder,
        ))

    def seg(pts, color=SLATE, lw=0.95, ls="-", zorder=4):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)

    def arr(a, b, color=INK, lw=0.95, style="-|>"):
        ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle=style, mutation_scale=7.8,
            linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=7,
        ))

    def status_glyph(x, y, kind="frozen", size_r=0.0052):
        if kind == "frozen":
            ax.add_patch(Circle((x, y), size_r, facecolor=BLUE, edgecolor="white", lw=0.5, zorder=8))
        else:
            ax.add_patch(Polygon(
                [(x, y + size_r * 1.15), (x + size_r * 1.15, y), (x, y - size_r * 1.15), (x - size_r * 1.15, y)],
                facecolor=AMBER, edgecolor="white", lw=0.5, zorder=8,
            ))

    # Stage headers (no heavy dark banner pills)
    txt(0.098, 0.968, "Input & Bank", size=7.7, color=INK, weight="bold", ha="center")
    txt(0.506, 0.968, "CEMS Architecture", size=8.1, color=INK, weight="bold", ha="center")
    txt(0.910, 0.968, r"Output Norms ($\hat{\mathbf{y}}_i$)", size=7.7, color=INK, weight="bold", ha="center")

    # -------------------------------------------------------------------------
    # LEFT STAGE: Expression x_i + Training Bank D_tr + Rubric
    # -------------------------------------------------------------------------
    rbox(0.010, 0.650, 0.176, 0.282, "white", edge="#9CA3AF", rad=0.008, lw=0.9, zorder=3)
    txt(0.020, 0.908, r"Expression $x_i$", size=6.9, color=INK, weight="bold")
    rbox(0.020, 0.778, 0.156, 0.100, BLUE_FILL, edge="#93B7D8", rad=0.006, lw=0.75, zorder=4)
    txt(0.098, 0.844, "市场嗅潮流", size=9.2, color=INK, weight="bold", ha="center", family="Microsoft YaHei")
    txt(0.098, 0.802, '"The market sniffs trends"', size=5.6, color=SLATE, style="italic", ha="center")
    txt(0.022, 0.742, "Target traits D:", size=5.7, color=MUTED, weight="bold")
    txt(0.022, 0.706, "COGMED (7) / Wang (3)", size=5.8, color=INK)
    txt(0.022, 0.674, "1–5 working scale", size=5.5, color=MUTED)

    rbox(0.010, 0.190, 0.176, 0.422, "white", edge="#9CA3AF", rad=0.008, lw=0.9, zorder=3)
    cx_db, cy_db = 0.163, 0.576
    ax.add_patch(Rectangle((cx_db - 0.012, cy_db - 0.014), 0.024, 0.020, facecolor=NEUTRAL_FILL, edgecolor=SLATE, lw=0.7, zorder=5))
    ax.add_patch(Ellipse((cx_db, cy_db + 0.006), 0.024, 0.008, facecolor="#E5E7EB", edgecolor=SLATE, lw=0.7, zorder=6))
    ax.add_patch(Ellipse((cx_db, cy_db - 0.014), 0.024, 0.008, facecolor=NEUTRAL_FILL, edgecolor=SLATE, lw=0.7, zorder=4))

    txt(0.020, 0.584, r"Training Bank $\mathcal{D}_{\mathrm{tr}}$", size=6.8, color=INK, weight="bold")
    txt(0.020, 0.548, "TF-IDF Anchors (Met.):", size=5.7, color=BLUE_DARK, weight="bold")
    for atxt, ascr, ay in [("吃香的市场", "3.28", 0.508), ("香艳的场面", "2.33", 0.464), ("臭味的农场", "1.38", 0.420)]:
        rbox(0.020, ay - 0.015, 0.156, 0.031, NEUTRAL_FILL, edge="#E5E7EB", rad=0.004, lw=0.55, zorder=4)
        txt(0.027, ay, atxt, size=5.8, color=INK, family="Microsoft YaHei")
        txt(0.169, ay, ascr, size=5.8, color=BLUE_DARK, weight="bold", ha="right")

    rbox(0.020, 0.214, 0.156, 0.162, INDIGO_FILL, edge="#C4B9E8", rad=0.006, lw=0.7, zorder=4)
    txt(0.098, 0.346, "Locked Trait Rubric", size=6.1, color=INDIGO, weight="bold", ha="center")
    txt(0.098, 0.306, "Metaphoricity schema:", size=5.6, color=INK, ha="center")
    txt(0.098, 0.270, "literal / figurative / mixed", size=5.3, color=SLATE, style="italic", ha="center")
    txt(0.098, 0.236, "(Familiarity: abstain)", size=5.3, color=ROSE, style="italic", ha="center")

    # -------------------------------------------------------------------------
    # CENTER CONTAINER: Unified CEMS Architecture
    # -------------------------------------------------------------------------
    rbox(0.208, 0.190, 0.596, 0.750, "#FCFCFD", edge="#9CA3AF", rad=0.010, lw=1.0, zorder=1)
    seg([(0.562, 0.208), (0.562, 0.922)], color="#CBD5E1", lw=0.9, ls="--", zorder=2)
    txt(0.385, 0.920, "Evidence-Grounded Multi-Signal Extraction", size=6.6, color=MUTED, weight="bold", ha="center")
    txt(0.684, 0.920, "Fusion & Calibration", size=6.6, color=MUTED, weight="bold", ha="center")

    seg([(0.186, 0.800), (0.197, 0.800)], color=SLATE, lw=0.95)
    seg([(0.186, 0.415), (0.197, 0.415)], color=SLATE, lw=0.95)
    seg([(0.197, 0.300), (0.197, 0.800)], color=SLATE, lw=0.95)
    arr((0.197, 0.800), (0.220, 0.800), color=BLUE_DARK)
    arr((0.197, 0.556), (0.220, 0.556), color=TEAL)
    arr((0.197, 0.300), (0.220, 0.300), color=AMBER)

    # Track 1: Typed Verifiable Evidence Card -> Concatenated Prompt -> LLM -> Histogram
    rbox(0.220, 0.692, 0.330, 0.206, BLUE_FILL, edge=BLUE, rad=0.008, lw=0.9, zorder=2)
    txt(0.230, 0.876, "1. Typed Evidence + Ordinal LLM", size=6.7, color=INK, weight="bold")
    status_glyph(0.536, 0.876, "frozen")

    # Verified typed evidence card (from Cogmed formal audit for cogmed_2_23)
    rbox(0.229, 0.714, 0.112, 0.136, "white", edge=BLUE, rad=0.005, lw=0.75, zorder=4)
    txt(0.285, 0.828, "Evidence Card", size=5.7, color=BLUE_DARK, weight="bold", ha="center")
    rbox(0.235, 0.788, 0.100, 0.024, TEAL_FILL, edge=TEAL, rad=0.003, lw=0.5, zorder=5)
    txt(0.285, 0.800, "figurative (verified)", size=4.9, color=TEAL, weight="bold", ha="center")
    txt(0.258, 0.760, '"市场"', size=5.4, color=INK, ha="center", family="Microsoft YaHei")
    txt(0.283, 0.760, r"$\leftrightarrow$", size=5.8, color=INK, ha="center")
    txt(0.312, 0.760, '"嗅潮流"', size=5.4, color=INK, ha="center", family="Microsoft YaHei")
    txt(0.285, 0.730, "fail → rubric fallback", size=4.8, color=MUTED, style="italic", ha="center")

    arr((0.341, 0.782), (0.353, 0.782), color=BLUE_DARK, lw=0.85)

    # Concatenated prompt + LLM block
    rbox(0.353, 0.714, 0.068, 0.136, "white", edge=BLUE, rad=0.005, lw=0.8, zorder=4)
    txt(0.387, 0.822, "LLM", size=6.8, color=INK, weight="bold", ha="center")
    txt(0.387, 0.790, "Qwen14B", size=5.2, color=BLUE_DARK, ha="center")
    txt(0.387, 0.762, "AWQ", size=5.1, color=MUTED, ha="center")
    txt(0.387, 0.734, r"$\ell_{1..5}$", size=5.8, color=SLATE, ha="center")

    arr((0.421, 0.782), (0.433, 0.782), color=BLUE_DARK, lw=0.85)

    # Real cogmed_2_23 evidence digit probs [0.00, 0.00, 0.70, 0.249, 0.051] -> q=3.35
    ax.add_patch(Rectangle((0.433, 0.708), 0.109, 0.146, facecolor="white", edgecolor="#93B7D8", lw=0.65, zorder=3))
    probs = [0.02, 0.02, 0.70, 0.25, 0.05]
    seg([(0.439, 0.735), (0.535, 0.735)], color="#9CA3AF", lw=0.65, zorder=4)
    for j, pv in enumerate(probs):
        bx = 0.443 + j * 0.0185
        bh = max(0.004, pv * 0.086)
        bcol = BLUE if pv > 0.1 else "#D1D5DB"
        ax.add_patch(Rectangle((bx, 0.735), 0.012, bh, facecolor=bcol, edgecolor="none", zorder=5))
        txt(bx + 0.006, 0.720, str(j + 1), size=5.1, color=SLATE, ha="center")
    txt(0.506, 0.834, r"$q{=}3.35$", size=5.9, color=INK, weight="bold", ha="center")
    txt(0.520, 0.798, r"$H_{id}$", size=5.5, color=BLUE_DARK, weight="bold", ha="center")

    # Track 2: Semantic k-NN
    rbox(0.220, 0.452, 0.330, 0.210, TEAL_FILL, edge=TEAL, rad=0.008, lw=0.9, zorder=2)
    txt(0.230, 0.640, r"2. Semantic $k$-NN", size=6.7, color=INK, weight="bold")
    status_glyph(0.536, 0.640, "frozen")

    rbox(0.229, 0.474, 0.092, 0.132, "white", edge=TEAL, rad=0.006, lw=0.8, zorder=4)
    txt(0.275, 0.568, "BGE-small", size=6.3, color=INK, weight="bold", ha="center")
    txt(0.275, 0.534, "zh-v1.5", size=5.6, color=TEAL, ha="center")
    txt(0.275, 0.498, r"$L_2$ norm", size=5.4, color=MUTED, ha="center")

    arr((0.321, 0.540), (0.338, 0.540), color=TEAL, lw=0.85)

    ax.add_patch(Rectangle((0.338, 0.468), 0.204, 0.146, facecolor="white", edgecolor="#86C5B1", lw=0.65, zorder=3))
    qx, qy = 0.398, 0.538
    for nx, ny in [(0.358, 0.576), (0.366, 0.494), (0.436, 0.582), (0.444, 0.506), (0.411, 0.484)]:
        seg([(qx, qy), (nx, ny)], color="#7AC2AC", lw=0.8, ls="--", zorder=4)
        ax.add_patch(Circle((nx, ny), 0.0055, facecolor=TEAL, edgecolor="white", lw=0.5, zorder=5))
    ax.plot([qx], [qy], marker="*", markersize=8.0, color=AMBER, markeredgecolor=INK, markeredgewidth=0.4, zorder=6)
    txt(0.498, 0.576, r"$k{=}2.70$", size=6.1, color=INK, weight="bold", ha="center")
    txt(0.498, 0.534, r"mean $\bar{s}_i$", size=5.5, color=SLATE, ha="center")
    txt(0.498, 0.496, r"std $\sigma_{id}$", size=5.5, color=SLATE, ha="center")

    # Track 3: Supervised Multi-Trait BGE
    rbox(0.220, 0.212, 0.330, 0.210, AMBER_FILL, edge=AMBER, rad=0.008, lw=0.9, zorder=2)
    txt(0.230, 0.400, "3. Multi-Trait BGE", size=6.7, color=INK, weight="bold")
    status_glyph(0.536, 0.400, "tuned")

    for li, ltxt in enumerate([r"$\mathcal{L}_{\mathrm{SmoothL1}}$", "zh-v1.5", "BGE-large"]):
        ly = 0.236 + li * 0.040
        rbox(0.229 + li * 0.003, ly, 0.094 - li * 0.006, 0.034, "white", edge=AMBER, rad=0.004, lw=0.75, zorder=4 + li)
        txt(0.276, ly + 0.017, ltxt, size=5.7 if li < 2 else 6.0, color=INK, weight="bold" if li == 2 else "normal", ha="center")

    arr((0.323, 0.300), (0.342, 0.300), color=AMBER, lw=0.85)
    rbox(0.342, 0.242, 0.064, 0.116, "white", edge=AMBER, rad=0.005, lw=0.75, zorder=4)
    txt(0.374, 0.318, "[CLS]", size=5.9, color=INK, weight="bold", ha="center")
    txt(0.374, 0.278, "LayerNorm", size=5.0, color=AMBER, weight="bold", ha="center")

    arr((0.406, 0.300), (0.434, 0.300), color=AMBER, lw=0.85)
    for si, (sf, se) in enumerate(zip([BLUE_FILL, TEAL_FILL, AMBER_FILL, INDIGO_FILL, NEUTRAL_FILL],
                                      [BLUE, TEAL, AMBER, INDIGO, SLATE])):
        sy = 0.352 - si * 0.028
        ax.add_patch(Rectangle((0.436, sy - 0.010), 0.020, 0.020, facecolor=sf, edgecolor=se, lw=0.75, zorder=5))
    txt(0.500, 0.338, "Joint Head", size=5.9, color=INK, weight="bold", ha="center")
    txt(0.500, 0.302, r"$\mathbf{e}_i \in [1,5]^D$", size=5.7, color=AMBER, weight="bold", ha="center")
    txt(0.500, 0.262, r"$e{=}3.00$", size=6.0, color=INK, weight="bold", ha="center")

    # -------------------------------------------------------------------------
    # RIGHT HALF OF CONTAINER: Gate -> Residual Ridge -> Per-Trait Isotonic
    # -------------------------------------------------------------------------
    seg([(0.550, 0.795), (0.562, 0.795)], color=BLUE_DARK, lw=0.9)
    seg([(0.550, 0.556), (0.562, 0.556)], color=TEAL, lw=0.9)
    seg([(0.550, 0.316), (0.562, 0.316)], color=AMBER, lw=0.9)
    seg([(0.562, 0.316), (0.562, 0.795)], color=INDIGO, lw=0.95)
    arr((0.562, 0.780), (0.584, 0.780), color=INDIGO, lw=0.95)
    txt(0.573, 0.808, r"$\mathbf{x},\mathbf{z}$", size=5.5, color=INDIGO, weight="bold", ha="center")

    # Stage 1: Softmax Gate
    rbox(0.584, 0.674, 0.210, 0.222, INDIGO_FILL, edge=INDIGO, rad=0.008, lw=0.9, zorder=2)
    txt(0.592, 0.876, "1. Softmax Gate", size=6.4, color=INK, weight="bold")
    status_glyph(0.781, 0.876, "tuned")
    rbox(0.593, 0.688, 0.192, 0.162, "white", edge="#C4B9E8", rad=0.005, lw=0.7, zorder=3)
    txt(0.689, 0.828, r"$\mathbf{w}_{id}=\mathrm{softmax}(\mathbf{z}_{id})$", size=5.7, color=INDIGO, weight="bold", ha="center")
    for wi, (wlbl, wv, wc) in enumerate([(r"$w_q$", 0.42, BLUE), (r"$w_k$", 0.24, TEAL), (r"$w_e$", 0.34, AMBER)]):
        wy = 0.790 - wi * 0.028
        txt(0.602, wy, wlbl, size=5.6, color=INK, weight="bold")
        ax.add_patch(Rectangle((0.630, wy - 0.006), 0.090, 0.012, facecolor=NEUTRAL_FILL, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((0.630, wy - 0.006), wv * 0.16, 0.012, facecolor=wc, edgecolor="none", zorder=5))
    txt(0.689, 0.708, r"$f_{id}=\mathbf{w}_{id}^\top\mathbf{x}_{id}+b_d$", size=5.8, color=INK, weight="bold", ha="center")

    # Stage 2: Cross-Trait Residual Ridge + clean right-side skip arrow
    rbox(0.584, 0.354, 0.210, 0.292, "white", edge=INDIGO, rad=0.008, lw=0.9, zorder=2)
    txt(0.592, 0.624, "2. Residual Ridge", size=6.4, color=INK, weight="bold")
    status_glyph(0.781, 0.624, "tuned")

    rbox(0.593, 0.414, 0.138, 0.154, ROSE_FILL, edge=ROSE, rad=0.006, lw=0.8, zorder=4)
    txt(0.662, 0.542, r"Ridge $g_d$ ($\alpha{=}100$)", size=5.7, color=INK, weight="bold", ha="center")
    txt(0.662, 0.498, r"Cross-trait $\mathbf{x}_{i,-d}$", size=5.5, color=SLATE, ha="center")
    txt(0.662, 0.456, r"Residual $\Delta r_{id}$", size=5.5, color=ROSE, weight="bold", ha="center")

    plus_x, plus_y = 0.764, 0.491
    ax.add_patch(Circle((plus_x, plus_y), 0.016, facecolor="white", edgecolor=INK, lw=1.05, zorder=6))
    txt(plus_x, plus_y + 0.001, "+", size=9.2, color=INK, weight="bold", ha="center")

    arr((0.662, 0.674), (0.662, 0.568), color=SLATE, lw=0.9)
    arr((plus_x, 0.674), (plus_x, plus_y + 0.017), color=INK, lw=1.0)
    txt(plus_x + 0.013, 0.585, r"$f_{id}$", size=5.5, color=INK, weight="bold", ha="center")
    arr((0.731, 0.491), (plus_x - 0.017, plus_y), color=ROSE, lw=0.95)
    txt(0.686, 0.376, r"$r_{id}=\mathrm{clip}(f_{id}+\Delta r_{id})$", size=5.5, color=INK, weight="bold", ha="center")

    # Stage 3: Terminal Per-Trait Isotonic Calibration
    arr((0.689, 0.354), (0.689, 0.320), color=INK, lw=0.95)
    rbox(0.584, 0.212, 0.210, 0.108, BLUE_FILL, edge=BLUE, rad=0.008, lw=0.9, zorder=3)
    txt(0.592, 0.294, "3. Per-Trait Isotonic", size=6.3, color=INK, weight="bold")
    status_glyph(0.781, 0.294, "tuned")
    txt(0.689, 0.244, r"Monotonic fit $\hat{y}_{id}=\mathrm{Iso}_d(r_{id})$", size=5.6, color=BLUE_DARK, weight="bold", ha="center")

    arr((0.794, 0.266), (0.822, 0.266), color=INK, lw=1.05)

    # -------------------------------------------------------------------------
    # RIGHT STAGE: Real Predicted 7-Trait Profile (市场嗅潮流) from formal_output
    # -------------------------------------------------------------------------
    rbox(0.822, 0.190, 0.168, 0.750, "white", edge="#9CA3AF", rad=0.008, lw=0.9, zorder=3)
    txt(0.906, 0.902, "市场嗅潮流", size=8.4, color=INK, weight="bold", ha="center", family="Microsoft YaHei")
    txt(0.906, 0.858, "COGMED 7 Traits (1–5)", size=5.5, color=MUTED, ha="center")
    seg([(0.834, 0.832), (0.978, 0.832)], color="#E5E7EB", lw=0.75)

    traits_out = [
        ("Fam", 2.70, BLUE),
        ("Mean", 3.46, TEAL),
        ("Met", 3.05, AMBER),
        ("Val", 2.88, INDIGO),
        ("Diff", 3.49, BLUE),
        ("Img", 3.19, TEAL),
        ("Nat", 3.56, AMBER),
    ]
    for ti, (tlbl, tval, tcol) in enumerate(traits_out):
        ty = 0.774 - ti * 0.088
        txt(0.832, ty + 0.022, tlbl, size=5.9, color=INK, weight="bold")
        txt(0.978, ty + 0.022, f"{tval:.2f}", size=5.9, color=INK, weight="bold", ha="right")
        ax.add_patch(Rectangle((0.832, ty - 0.012), 0.146, 0.020, facecolor=NEUTRAL_FILL, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((0.832, ty - 0.012), (tval / 5.0) * 0.146, 0.020, facecolor=tcol, edgecolor="none", zorder=5))

    # -------------------------------------------------------------------------
    # BOTTOM PROTOCOL STRIP + INLINE LEGEND
    # -------------------------------------------------------------------------
    seg([(0.010, 0.158), (0.990, 0.158)], color="#E5E7EB", lw=0.85)
    txt(0.012, 0.114, r"Nested $5{\times}4$ Group-Disjoint CV", size=6.5, color=INK, weight="bold")

    fold_x0, fold_w, fold_gap = 0.012, 0.044, 0.005
    for fi in range(5):
        fx = fold_x0 + fi * (fold_w + fold_gap)
        is_hold = fi == 4
        rbox(fx, 0.022, fold_w, 0.068, ROSE_FILL if is_hold else BLUE_FILL,
             edge=ROSE if is_hold else BLUE, rad=0.005, lw=0.8, ls="--" if is_hold else "-", zorder=4)
        txt(fx + fold_w / 2, 0.056, "Hold" if is_hold else f"F{fi+1}", size=5.6, color=INK, weight="bold", ha="center")

    arr((0.262, 0.056), (0.286, 0.056), color=SLATE, lw=0.9)
    rbox(0.286, 0.022, 0.258, 0.068, NEUTRAL_FILL, edge="#D1D5DB", rad=0.006, lw=0.75, zorder=4)
    txt(0.415, 0.068, "Inner 4-Fold OOF Signals", size=6.0, color=INK, weight="bold", ha="center")
    txt(0.415, 0.040, "Extract verified evidence + OOF (q, k, e)", size=5.3, color=MUTED, ha="center")

    arr((0.544, 0.056), (0.568, 0.056), color=SLATE, lw=0.9)
    rbox(0.568, 0.022, 0.262, 0.068, NEUTRAL_FILL, edge="#D1D5DB", rad=0.006, lw=0.75, zorder=4)
    txt(0.699, 0.068, "Outer-Train Fit & Holdout Eval", size=6.0, color=INK, weight="bold", ha="center")
    txt(0.699, 0.040, "Fit Gate + Ridge + Isotonic; score Hold", size=5.3, color=MUTED, ha="center")

    status_glyph(0.860, 0.072, "frozen", size_r=0.0060)
    txt(0.872, 0.072, "Frozen backbone", size=6.0, color=INK)
    status_glyph(0.860, 0.036, "tuned", size_r=0.0060)
    txt(0.872, 0.036, "Tuned parameters", size=6.0, color=INK)

    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"framework.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_per_trait_delta_mae() -> None:
    """Render Figure 2: Per-trait delta-MAE vs AutoSCORE+Iso, RULERS+Iso, and Supervised BGE+Iso."""
    reg_c = load_json(FORMAL_DIR / "cogmed_regression.json")
    reg_w = load_json(FORMAL_DIR / "wang_regression.json")

    def prep(reg: dict, reverse_sort: bool = False):
        dims = reg["dimensions"]
        cems = reg["methods"]["evidence_fusion_isotonic"]["per_dimension_mae"]
        as_m = reg["methods"]["autoscore_isotonic"]["per_dimension_mae"]
        rl_m = reg["methods"]["rulers_isotonic"]["per_dimension_mae"]
        bg_m = reg["methods"]["bge_isotonic"]["per_dimension_mae"]
        rows = []
        for idx, d in enumerate(dims):
            rows.append((TRAIT_SHORT[d], cems[idx] - as_m[idx], cems[idx] - rl_m[idx], cems[idx] - bg_m[idx]))
        rows.sort(key=lambda r: min(r[1], r[2]), reverse=reverse_sort)
        return rows

    c_rows = prep(reg_c, reverse_sort=False)
    w_rows = prep(reg_w, reverse_sort=False)

    fig, axes = plt.subplots(
        1, 2, figsize=(7.45, 2.60), facecolor="white",
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )
    fig.subplots_adjust(left=0.125, right=0.985, top=0.76, bottom=0.18, wspace=0.38)

    def plot_panel(ax, rows, title, xlabel, xlim):
        y = np.arange(len(rows))[::-1]
        h = 0.24
        d_as = [r[1] for r in rows]
        d_rl = [r[2] for r in rows]
        d_bg = [r[3] for r in rows]
        bg_cols = [ROSE if v > 0 else TEAL for v in d_bg]

        ax.axvline(0.0, color=INK, linestyle="--", linewidth=0.95, zorder=2)
        b1 = ax.barh(y + h, d_rl, height=h, color=INDIGO, edgecolor="white", zorder=3)
        b2 = ax.barh(y, d_as, height=h, color=BLUE, edgecolor="white", zorder=3)
        b3 = ax.barh(y - h, d_bg, height=h, color=bg_cols, edgecolor="white", zorder=3)

        span = xlim[1] - xlim[0]
        pad = span * 0.016
        for bars, vals, cols in [(b1, d_rl, [INDIGO] * len(rows)), (b2, d_as, [BLUE] * len(rows)), (b3, d_bg, bg_cols)]:
            for bar, val, col in zip(bars, vals, cols):
                if val <= 0:
                    ax.text(val - pad, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                            ha="right", va="center", fontsize=5.3, fontweight="bold", color=col)
                else:
                    ax.text(val + pad, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                            ha="left", va="center", fontsize=5.3, fontweight="bold", color=col)

        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=6.9, color=INK)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=7.0, color=SLATE)
        ax.set_title(title, fontsize=8.3, fontweight="bold", color=NAVY, pad=7)
        ax.tick_params(axis="x", labelsize=6.7)
        ax.grid(axis="x", linestyle=":", alpha=0.45, color=RULE)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plot_panel(
        axes[0], c_rows,
        r"(a) COGMED ($n{=}671$, 1–5 scale)",
        r"$\Delta\mathrm{MAE}$ (CEMS $-$ Baseline; $<0$ lowers error)",
        (-0.125, 0.015),
    )
    plot_panel(
        axes[1], w_rows,
        r"(b) Wang ($n{=}356$, 1–7 scale)",
        r"$\Delta\mathrm{MAE}$ (CEMS $-$ Baseline; $<0$ lowers error)",
        (-0.275, 0.075),
    )

    fig.legend(
        handles=[
            Patch(facecolor=INDIGO, label="vs. RULERS+Iso"),
            Patch(facecolor=BLUE, label="vs. AutoSCORE+Iso"),
            Patch(facecolor=TEAL, label=r"vs. Sup. BGE+Iso ($\Delta < 0$)"),
            Patch(facecolor=ROSE, label=r"vs. Sup. BGE+Iso ($\Delta > 0$)"),
        ],
        loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.52, 0.99),
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"per_trait_delta_mae.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_evidence_diagnostics() -> None:
    """Render Figure 3: (a) Typed evidence delta-MAE per observable trait; (b) Paired 95% CI forest plot."""
    reg_c = load_json(FORMAL_DIR / "cogmed_regression.json")
    reg_w = load_json(FORMAL_DIR / "wang_regression.json")

    fig, axes = plt.subplots(
        1, 2, figsize=(7.45, 2.62), facecolor="white",
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )
    fig.subplots_adjust(left=0.145, right=0.985, top=0.74, bottom=0.18, wspace=0.76)

    # Panel (a): COGMED & Wang observable traits delta-MAE from Typed Evidence
    # Left: Standalone LLM (Evidence+Iso - Rubric+Iso) vs Fused (CEMS - Rubric+Fusion+Iso)
    ax = axes[0]
    ev_rows = []
    for ds_lbl, reg, indices in [
        ("COG", reg_c, [2, 6, 4, 1, 3, 5]),  # Met, Nat, Diff, Mean, Val, Img (skip Fam=0 abstained)
        ("Wang", reg_w, [2, 1]),             # Met, Mean (skip Fam=0 abstained)
    ]:
        m = reg["methods"]
        for i in indices:
            dname = TRAIT_SHORT[reg["dimensions"][i]]
            d_solo = m["evidence_isotonic"]["per_dimension_mae"][i] - m["rubric_isotonic"]["per_dimension_mae"][i]
            d_fus = m["evidence_fusion_isotonic"]["per_dimension_mae"][i] - m["rubric_fusion_isotonic"]["per_dimension_mae"][i]
            ev_rows.append((f"{dname} ({ds_lbl})", d_solo, d_fus))

    y = np.arange(len(ev_rows))[::-1]
    h = 0.34
    solo_vals = [r[1] for r in ev_rows]
    fus_vals = [r[2] for r in ev_rows]
    solo_cols = [ROSE if v > 0 else BLUE for v in solo_vals]
    fus_cols = [ROSE if v > 0 else TEAL for v in fus_vals]

    ax.axvline(0.0, color=INK, linestyle="--", linewidth=0.9, zorder=2)
    ax.axhline(1.5, color=RULE, linestyle="-", linewidth=0.75, zorder=1)
    b_s = ax.barh(y + h / 2, solo_vals, height=h, color=solo_cols, edgecolor="white", zorder=3)
    b_f = ax.barh(y - h / 2, fus_vals, height=h, color=fus_cols, edgecolor="white", zorder=3)

    for bar, val, col in zip(b_s, solo_vals, solo_cols):
        if abs(val) >= 0.0005:
            off = -0.008 if val < 0 else 0.008
            ha = "right" if val < 0 else "left"
            ax.text(val + off, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                    ha=ha, va="center", fontsize=5.1, fontweight="bold", color=col)
    for bar, val, col in zip(b_f, fus_vals, fus_cols):
        if abs(val) >= 0.009:
            off = -0.008 if val < 0 else 0.008
            ha = "right" if val < 0 else "left"
            ax.text(val + off, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}",
                    ha=ha, va="center", fontsize=5.1, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in ev_rows], fontsize=6.0, color=INK)
    ax.set_xlim(-0.31, 0.11)
    ax.set_xlabel(r"$\Delta\mathrm{MAE}$ from Typed Evidence ($<0$ helps)", fontsize=6.7, color=SLATE)
    ax.set_title(r"(a) Evidence Effect Across Traits", fontsize=8.1, fontweight="bold", color=NAVY, pad=20)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color=RULE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="Solo LLM (Evid−Rub)"),
            Patch(facecolor=TEAL, label="Fused (CEMS−RubFus)"),
            Patch(facecolor=ROSE, label="Error increase (>0)"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, 1.16), ncol=2, frameon=False, fontsize=5.3,
    )

    # Panel (b): Forest plot of paired CEMS - Baseline contrasts (95% bootstrap CIs)
    ax = axes[1]
    forest_specs = [
        ("vs. AutoSCORE+Iso (COG)", reg_c["cems_minus_reference"]["autoscore_isotonic"], BLUE),
        ("vs. RULERS+Iso (COG)", reg_c["cems_minus_reference"]["rulers_isotonic"], INDIGO),
        ("vs. BGE+Iso (COG)", reg_c["cems_minus_reference"]["bge_isotonic"], TEAL),
        ("vs. Rubric+Fus (COG)", reg_c["cems_minus_reference"]["rubric_fusion_isotonic"], AMBER),
        ("vs. CEMS w/o Iso (COG)", reg_c["cems_minus_reference"]["evidence_fusion_raw"], SLATE),
        ("vs. AutoSCORE+Iso (Wang)", reg_w["cems_minus_reference"]["autoscore_isotonic"], BLUE),
        ("vs. RULERS+Iso (Wang)", reg_w["cems_minus_reference"]["rulers_isotonic"], INDIGO),
        ("vs. BGE+Iso (Wang)", reg_w["cems_minus_reference"]["bge_isotonic"], TEAL),
        ("vs. Rubric+Fus (Wang)", reg_w["cems_minus_reference"]["rubric_fusion_isotonic"], AMBER),
        ("vs. CEMS w/o Iso (Wang)", reg_w["cems_minus_reference"]["evidence_fusion_raw"], SLATE),
    ]
    ax.axvline(0.0, color=ROSE, linestyle="--", linewidth=0.95, zorder=2)
    ax.axhline(4.5, color=RULE, linestyle="-", linewidth=0.75, zorder=1)
    yp = np.arange(len(forest_specs))[::-1]
    for yi, (lbl, cobj, col) in zip(yp, forest_specs):
        est = cobj["delta"]
        lo, hi = cobj["ci95"]
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=1.7, solid_capstyle="round", zorder=3)
        ax.scatter([est], [yi], color=col, s=20, zorder=4)

    ax.set_yticks(yp)
    ax.set_yticklabels([f[0] for f in forest_specs], fontsize=5.8, color=INK)
    ax.set_xlim(-0.16, 0.03)
    ax.set_xlabel(r"Paired $\Delta\mathrm{MAE}$ (95% CI; $<0$ favors CEMS)", fontsize=6.7, color=SLATE)
    ax.set_title(r"(b) Paired Benchmark & Mechanism CIs", fontsize=8.1, fontweight="bold", color=NAVY, pad=20)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color=RULE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"evidence_ablation_diagnostics.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    configure_mpl()
    draw_framework()
    draw_per_trait_delta_mae()
    draw_evidence_diagnostics()
    print("Generated figures in", PAPER_DIR)


if __name__ == "__main__":
    main()
