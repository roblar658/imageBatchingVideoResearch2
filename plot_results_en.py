#!/usr/bin/env python3
"""
Generates 7 publication-ready English dark-theme figures (210 DPI) in
results/charts_en/ for the two-column IEEEtran technical report
(dch_quadtree_ieee_paper.tex).

  fig01_architecture_protocol.png   -- Quadtree + Batch-DCH pipeline & 52-byte DHVQ packet
  fig02_qt_vs_flat_compression.png  -- 2x2 shared-y ratio bars: Flat vs Skip vs Dual vs tol=+-2
  fig03_skip_decay_and_inversion.png-- SKIP% motion-trail decay, optimal-k inversion & nature mean
  fig04_min_block_crossover.png     -- 2x2 all 64 min_block sweep runs (2x2..16x16) & crossovers
  fig05_corpus_wire_and_tables.png  -- Corpus stacked wire breakdown & 64-bit table collapse (-97.8%)
  fig06_visual_qt_scrubber.png      -- Real rendered quadtree overlays, dQuadtree & depth maps
  fig07_traces_and_fps.png          -- Live TCP FPS throughput + Dynamic/Sunset temporal traces
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from codec.quadtree import (
    render_frame_with_qt_overlay_ppm,
    render_qt_change_map_ppm,
    render_qt_depth_map_ppm,
)
from network.stream_nodes import run_quad_stream
from video.generator import create_preset_source

JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts_en")
os.makedirs(CHART_DIR, exist_ok=True)

# Consistent dark palette matching the companion Batch-DCH IEEE report
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"     # 8-bit  (sky blue)
C_16 = "#10b981"    # 16-bit (emerald)
C_32 = "#f59e0b"    # 32-bit (amber)
C_64 = "#f43f5e"    # 64-bit (rose)
C_PURP = "#a78bfa"  # violet
C_CYAN = "#22d3ee"  # cyan
C_YEL = "#facc15"   # yellow

BIT_COLORS = {8: C_8, 16: C_16, 32: C_32, 64: C_64}
BIT_WIDTHS = [8, 16, 32, 64]

PRESET_ORDER = [
    "natur_nordlys",
    "natur_fossefall",
    "natur_solnedgang",
    "dynamisk",
    "rolig",
    "stress",
]
PRESET_SHORT = {
    "natur_nordlys": "Aurora\n(nature)",
    "natur_fossefall": "Waterfall\n(nature)",
    "natur_solnedgang": "Sunset\n(nature)",
    "dynamisk": "Dynamic\n(synth.)",
    "rolig": "Calm\n(synth.)",
    "stress": "Stress\n(synth.)",
}

plt.rcParams.update({
    "figure.facecolor": BG_ROOT,
    "axes.facecolor": BG_CARD,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": FG_TEXT,
    "axes.titlecolor": FG_TEXT,
    "xtick.color": FG_MUTED,
    "ytick.color": FG_MUTED,
    "text.color": FG_TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.4,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": BG_ROOT,
    "savefig.dpi": 210,
})


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="--", alpha=0.35, color=BORDER)
    ax.tick_params(colors=FG_MUTED, labelsize=8.1)


def index_rows(summary: List[dict]) -> Dict[tuple, dict]:
    return {(r["variant"], r["preset"], r["bit_width"]): r for r in summary}


def ppm_to_rgb(ppm: bytes) -> np.ndarray:
    """Decodes binary PPM P6 payload produced by codec.quadtree into (H, W, 3) uint8."""
    idx1 = ppm.index(b"\n")
    idx2 = ppm.index(b"\n", idx1 + 1)
    idx3 = ppm.index(b"\n", idx2 + 1)
    w_s, h_s = ppm[idx1 + 1 : idx2].decode("ascii").split()
    w, h = int(w_s), int(h_s)
    return np.frombuffer(ppm[idx3 + 1 :], dtype=np.uint8).reshape(h, w, 3)


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float,
         fc: str, ec: str, title: str, lines: List[str],
         title_col: str = FG_TEXT, lw: float = 1.4, fs_t: float = 8.4, fs_b: float = 6.9) -> None:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="top",
            fontsize=fs_t, fontweight="bold", color=title_col)
    if lines:
        body = "\n".join(lines)
        ax.text(x + w / 2, y + (h - 0.09) / 2, body, ha="center", va="center",
                fontsize=fs_b, color=FG_TEXT, linespacing=1.32)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, col: str = FG_MUTED, lw: float = 1.5) -> None:
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.3", color=col, lw=lw),
    )


def fig01_architecture_protocol() -> None:
    fig = plt.figure(figsize=(15.4, 6.2))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.48, 0.92], hspace=0.22,
                           left=0.018, right=0.982, top=0.88, bottom=0.03)

    # --- Top Panel: Pipeline ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.set_facecolor(BG_ROOT)

    # Outer frame
    ax.add_patch(FancyBboxPatch((0.005, 0.03), 0.99, 0.93,
                                boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor=BG_CARD, edgecolor=BORDER, lw=1.0))
    ax.text(0.022, 0.945, "A. Closed-Loop Temporal Quadtree + Multi-Width Batch-DCH Encoder Pipeline",
            fontsize=9.3, fontweight="bold", color=C_CYAN, va="top")

    # Stage 1: Input batch
    _box(ax, 0.020, 0.23, 0.145, 0.52, BG_PANEL, C_8,
         "1. Frame Batch B_n",
         ["m ≤ k = W / 8 frames",
          "W ∈ {8, 16, 32, 64} bit",
          "128×96 RGB (36,864 B)",
          "Partial tail: 0x00 pad",
          "Prev recon: F̂_{t−1}"],
         title_col=C_8)

    # Stage 2: Closed-loop residual & dual-norm tree_mag
    _box(ax, 0.195, 0.23, 0.175, 0.52, BG_PANEL, C_PURP,
         "2. Closed-Loop Norms",
         ["ΔF_0 = (F_t − F̂_{t−1}) mod 256",
          "ΔF_j = (F_{t+j} − F_{t+j−1}) mod 256",
          "drift_max = max|F_{t+j} − F̂_{t−1}|",
          "step_max  = max|ΔF_{t+j}|_s",
          "SKIP iff drift_max ≤ tol"],
         title_col=C_PURP, fs_b=6.55)

    # Stage 3: Temporal Quadtree
    _box(ax, 0.400, 0.23, 0.178, 0.52, BG_PANEL, C_16,
         "3. Temporal Quadtree",
         ["r = 32×32 → 4×3 = 12 roots",
          "d: 0(32)→1(16)→2(8)→3(4)→4(2)",
          "Bottom-up same-class collapse",
          "Bin: 0=SK, 10=SP, 11=ACT",
          "Tri: 0=SK, 10=SP, 110=C, 111=A"],
         title_col=C_16, fs_b=6.55)

    # Stage 4: Three-way class routing
    _box(ax, 0.612, 0.61, 0.170, 0.18, "#0f2922", C_16,
         "SKIP Leaves (0 bits!)",
         ["Copy F̂_{t−1} to all m frames"],
         title_col=C_16, fs_t=7.7, fs_b=6.45)

    _box(ax, 0.612, 0.37, 0.170, 0.195, "#0f2538", C_CYAN,
         "CALM Stream (|ΔF| ≤ 2)",
         ["W-bit byte-lane packing", "|Σ_calm| ≤ 5^k (e.g. 25 at 16b)"],
         title_col=C_CYAN, fs_t=7.7, fs_b=6.4)

    _box(ax, 0.612, 0.125, 0.170, 0.195, "#2f1b24", C_64,
         "ACTIVE Stream (|ΔF| > 2)",
         ["Dual/Skip: W-bit (+escape)", "Hybrid: 8-bit seq. (|Σ| ≤ 256)"],
         title_col=C_64, fs_t=7.7, fs_b=6.4)

    # Tree delta serialization box underneath stage 3
    _box(ax, 0.400, 0.060, 0.178, 0.125, "#192638", C_YEL,
         "Δ-Tree Serializer",
         ["min(KEEP 0B, RAW, XOR+RLE)"],
         title_col=C_YEL, fs_t=7.3, fs_b=6.25)

    # Stage 5: Adaptive Huffman & DHVQ TCP
    _box(ax, 0.815, 0.21, 0.162, 0.56, BG_PANEL, C_32,
         "4. Adaptive DCH + TCP",
         ["EMA α = 0.35 blending",
          "Canonical code (Kraft ≤ 1)",
          "min(KEEP, DELTA, FULL) tbl",
          "Singleton escape (cnt < 2)",
          "52 B DHVQ + recon CRC32",
          "TCP_NODELAY loopback"],
         title_col=C_32, fs_b=6.55)

    # Arrows
    _arrow(ax, 0.165, 0.49, 0.195, 0.49, C_8)
    _arrow(ax, 0.370, 0.49, 0.400, 0.49, C_PURP)
    _arrow(ax, 0.489, 0.23, 0.489, 0.185, C_YEL)
    _arrow(ax, 0.578, 0.64, 0.612, 0.70, C_16)
    _arrow(ax, 0.578, 0.49, 0.612, 0.468, C_CYAN)
    _arrow(ax, 0.578, 0.34, 0.612, 0.222, C_64)
    _arrow(ax, 0.782, 0.70, 0.815, 0.64, C_16)
    _arrow(ax, 0.782, 0.468, 0.815, 0.49, C_CYAN)
    _arrow(ax, 0.782, 0.222, 0.815, 0.34, C_64)
    # Tree delta straight to TCP
    ax.annotate(
        "", xy=(0.896, 0.21), xytext=(0.578, 0.10),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28",
                        color=C_YEL, lw=1.25, ls="--",
                        connectionstyle="angle,angleA=0,angleB=90,rad=6"),
    )
    # Orthogonal closed-loop feedback path cleanly along top corridor y=0.835
    ax.plot([0.697, 0.697, 0.092], [0.802, 0.838, 0.838],
            color=C_16, lw=1.25, ls=":", solid_capstyle="round")
    _arrow(ax, 0.092, 0.838, 0.092, 0.762, C_16, lw=1.25)
    ax.text(0.395, 0.858,
            "Closed-loop exact server reconstruction F̂_{t+m−1}   (|F_t − F̂_t| ≤ tol, zero temporal drift)",
            ha="center", va="bottom", fontsize=6.45, color=C_16, fontweight="bold")

    # --- Bottom Panel: 52-byte DHVQ binary header + variable payload ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_facecolor(BG_ROOT)

    ax2.add_patch(FancyBboxPatch((0.005, 0.04), 0.99, 0.92,
                                 boxstyle="round,pad=0.008,rounding_size=0.015",
                                 facecolor=BG_CARD, edgecolor=BORDER, lw=1.0))
    ax2.text(0.022, 0.90,
             "B. Binary TCP Wire Framing: Fixed 52-Byte Big-Endian DHVQ Header (>4sIHHBBBBBBBBIIIIIIII) + Variable Payloads",
             fontsize=9.1, fontweight="bold", color=C_32, va="top")

    fields = [
        (0.068, C_8,    "magic\n4 B",       "0..3\nb'DHVQ'"),
        (0.068, C_8,    "batch_id\n4 B",    "4..7\nuint32"),
        (0.072, C_PURP, "W, H\n2+2 B",      "8..11\nuint16×2"),
        (0.056, C_16,   "C, W_b\n1+1 B",    "12..13\nch, bits"),
        (0.060, C_16,   "m, mode\n1+1 B",   "14..15\nact, qt"),
        (0.068, C_16,   "mb, r, tol\n3 B",  "16..18\nuint8×3"),
        (0.064, C_YEL,  "flags\n1 B",       "19\nupd/tree/esc"),
        (0.072, C_64,   "recon_crc\n4 B",   "20..23\nCRC32"),
        (0.060, C_YEL,  "tree_len\n4 B",    "24..27\nuint32"),
        (0.095, C_CYAN, "calm_{tbl,bits,dat}\n12 B", "28..39\nuint32×3"),
        (0.095, C_64,   "act_{tbl,bits,dat}\n12 B",  "40..51\nuint32×3"),
    ]
    cx = 0.020
    for fw, col, top_t, bot_t in fields:
        ax2.add_patch(FancyBboxPatch((cx, 0.36), fw - 0.004, 0.39,
                                     boxstyle="round,pad=0.002,rounding_size=0.008",
                                     facecolor=BG_PANEL, edgecolor=col, lw=1.2))
        ax2.text(cx + (fw - 0.004) / 2, 0.61, top_t, ha="center", va="center",
                 fontsize=6.4, fontweight="bold", color=col)
        ax2.text(cx + (fw - 0.004) / 2, 0.44, bot_t, ha="center", va="center",
                 fontsize=5.55, color=FG_MUTED)
        cx += fw

    # Variable payload chunks
    payloads = [
        (0.044, C_YEL,  "Δ-Tree"),
        (0.036, C_CYAN, "C.Tbl"),
        (0.036, C_CYAN, "C.Data"),
        (0.036, C_64,   "A.Tbl"),
        (0.044, C_64,   "A.Data"),
    ]
    cx += 0.006
    for fw, col, lbl in payloads:
        ax2.add_patch(FancyBboxPatch((cx, 0.36), fw - 0.003, 0.39,
                                     boxstyle="round,pad=0.002,rounding_size=0.006",
                                     facecolor="#172033", edgecolor=col, lw=1.0, ls="--"))
        ax2.text(cx + (fw - 0.003) / 2, 0.555, lbl, ha="center", va="center",
                 fontsize=5.7, fontweight="bold", color=col, rotation=90)
        cx += fw

    # Flags breakdown bar at bottom
    ax2.text(0.022, 0.21,
             "flags byte [bit 7..0]:   bit 7 = escape_singletons   |   bit 6 = temporal_diff   |   "
             "bits 5..4 = tree_ser (0:KEEP, 1:RAW, 2:XOR_RLE)   |   bits 3..2 = calm_upd   |   "
             "bits 1..0 = act_upd (0:KEEP, 1:DELTA, 2:FULL)",
             fontsize=6.5, color=FG_TEXT, va="center", family="DejaVu Sans Mono")
    ax2.text(0.022, 0.105,
             "Note: Header overhead is 52 B per batch = 0.0113 b/B (8-bit, k=1) down to 0.0014 b/B (64-bit, k=8). "
             "When a class has 0 leaves, its table and payload lengths are 0 B.",
             fontsize=6.3, color=FG_MUTED, va="center")

    fig.suptitle(
        "Temporal Quadtree + Byte-Lane Batch-DCH Architecture and 52-Byte DHVQ TCP Framing",
        fontsize=13.0, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig01_architecture_protocol.png"), bbox_inches="tight")
    plt.close(fig)


def fig02_qt_vs_flat_compression(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(14.6, 8.2))
    gs = gridspec.GridSpec(2, 2, wspace=0.16, hspace=0.33,
                           left=0.055, right=0.985, top=0.88, bottom=0.08)

    panels = [
        ("flat_esc",    "A. Flat Escape-DCH (baseline, NO quadtree) — 100% lossless"),
        ("qt_skip_esc", "B. QT-Skip Escape (2-class SKIP / ACTIVE, min 4×4) — 100% lossless"),
        ("qt_dual_esc", "C. QT-Dual Escape (3-class SKIP / CALM / ACTIVE, min 4×4) — 100% lossless"),
        ("qt_tol2_esc", "D. QT-Skip tol = ±2 (closed-loop near-lossless, 52.5–68.1 dB on nature)"),
    ]
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    shared_max = max(idx[(v, pk, bw)]["ratio_wire"] for v, _ in panels for bw in BIT_WIDTHS for pk in PRESET_ORDER)

    for pi, (var, title) in enumerate(panels):
        ax = fig.add_subplot(gs[pi // 2, pi % 2])
        style_ax(ax)
        for bw, off in zip(BIT_WIDTHS, offsets):
            vals = [idx[(var, pk, bw)]["ratio_wire"] for pk in PRESET_ORDER]
            bars = ax.bar(x + off, vals, width=w * 0.92, color=BIT_COLORS[bw],
                          edgecolor=BG_ROOT, alpha=0.93, label=f"{bw}-bit (k={bw//8})")
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2, v + shared_max * 0.015,
                    f"{v:.1f}×" if v >= 10 else f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                    color=BIT_COLORS[bw], rotation=90,
                )
        ax.axhline(1.0, color=FG_MUTED, lw=0.9, ls=":", label="1.0× (raw)")
        ax.set_xticks(x)
        ax.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.9, color=FG_TEXT)
        ax.set_ylim(0, shared_max * 1.29)
        if pi % 2 == 0:
            ax.set_ylabel("Total TCP wire ratio (raw / wire) [×]", fontsize=8.5)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=9)
        ax.legend(loc="upper left", fontsize=6.9, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"End-to-End TCP Compression Ratio: Flat vs. Quadtree Batch-DCH across 8–64 Bit ({frames} frames, 128×96 RGB, 0 CRC32 errors)",
        fontsize=12.4, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig02_qt_vs_flat_compression.png"), bbox_inches="tight")
    plt.close(fig)


def fig03_skip_decay_and_inversion(idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.4, 5.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.052, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Motion-trail SKIP% decay
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    series = [
        ("qt_skip_pure", "rolig",            C_16,   "o", "-",  "Calm (lossless, tol=0)"),
        ("qt_skip_pure", "dynamisk",         C_8,    "s", "-",  "Dynamic (lossless, tol=0)"),
        ("qt_skip_pure", "stress",           C_YEL,  "D", "-",  "Stress (lossless, tol=0)"),
        ("qt_skip_pure", "natur_nordlys",    C_PURP, "^", "-",  "Aurora (lossless, tol=0)"),
        ("qt_tol2_esc",  "natur_fossefall",  C_32,   "v", "--", "Waterfall (tol=±2)"),
        ("qt_tol2_esc",  "natur_solnedgang", C_64,   "P", "--", "Sunset (tol=±2)"),
    ]
    for var, pk, col, mk, ls, lbl in series:
        ys = [idx[(var, pk, bw)]["avg_skip_pct"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=1.9, markersize=5.6, color=col, label=lbl)
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax1.set_ylim(-2, 102)
    ax1.set_ylabel("Mean quadtree SKIP area [%]", fontsize=8.5)
    ax1.set_title("A. Motion-Trail Law:\nSKIP % decays monotonically with k", fontsize=9.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Optimal batch-width inversion (Calm vs Dynamic)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    for pk, col, nm in [("rolig", C_16, "Calm"), ("dynamisk", C_8, "Dynamic")]:
        y_flat = [idx[("flat_pure", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS]
        y_qt = [idx[("qt_skip_pure", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS]
        ax2.plot(BIT_WIDTHS, y_flat, "--o", color=col, lw=1.55, alpha=0.82, label=f"{nm}: Flat DCH")
        ax2.plot(BIT_WIDTHS, y_qt,   "-s",  color=col, lw=2.25, markersize=6.0, label=f"{nm}: QT-Skip (lossless)")
        for bw, v in zip(BIT_WIDTHS, y_qt):
            ax2.text(bw, v + 0.48, f"{v:.2f}×" if bw in (8, 64) else f"{v:.1f}×",
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)
    # Highlight inversion arrow on Calm
    ax2.annotate("8b winner\n(+20.9% ratio)", xy=(8, 20.05), xytext=(22, 20.95),
                 fontsize=6.1, color=C_16, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_16, lw=1.0))
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax2.set_ylim(4.4, 22.8)
    ax2.set_ylabel("Total TCP wire ratio [×]", fontsize=8.5)
    ax2.set_title("B. Optimal Batch-Width Inversion:\nFlat wants 64b — QT-Skip wants 8b on Calm", fontsize=9.1, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=6.5, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Mean across 3 natural videos
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    var_specs = [
        ("flat_esc",       C_PURP, "o", "--", "Flat Escape (lossless)"),
        ("qt_skip_esc",    C_8,    "s", "-",  "QT-Skip Escape (lossless)"),
        ("qt_dual_esc",    C_16,   "^", "-",  "QT-Dual Escape (lossless)"),
        ("qt_hybrid_pure", C_32,   "D", "-",  "QT-Hybrid (CALM=Wb, ACT=8b)"),
        ("qt_tol2_esc",    C_64,   "P", ":",  "QT-Skip tol=±2 (near-lossless)"),
    ]
    nat_keys = ("natur_nordlys", "natur_fossefall", "natur_solnedgang")
    for var, col, mk, ls, lbl in var_specs:
        ys = [float(np.mean([idx[(var, pk, bw)]["ratio_wire"] for pk in nat_keys])) for bw in BIT_WIDTHS]
        ax3.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=1.95, markersize=5.6, color=col, label=lbl)
    ax3.text(16, 2.742, "2.70× (dual)\n2.72× (tol=2)", ha="center", va="bottom",
             fontsize=5.9, color=C_16, fontweight="bold")
    ax3.text(64, 2.425, "2.40×", ha="center", va="bottom",
             fontsize=6.2, color=C_32, fontweight="bold")
    ax3.set_xticks(BIT_WIDTHS)
    ax3.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax3.set_ylim(1.78, 2.90)
    ax3.set_ylabel("Mean TCP ratio (3 natural videos) [×]", fontsize=8.5)
    ax3.set_title("C. Natural Video Comparison:\nDual peaks at 16b; Hybrid holds at 64b", fontsize=9.1, fontweight="bold", pad=10)
    ax3.legend(loc="lower left", fontsize=6.1, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Coupling Between Temporal Quadtree Partitioning and Batch Bit-Width (k = 1, 2, 4, 8)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig03_skip_decay_and_inversion.png"), bbox_inches="tight")
    plt.close(fig)


def fig04_min_block_crossover(data: dict) -> None:
    fig = plt.figure(figsize=(14.4, 8.0))
    gs = gridspec.GridSpec(2, 2, wspace=0.20, hspace=0.33,
                           left=0.06, right=0.985, top=0.88, bottom=0.08)
    sweep = data["min_block_sweep"]
    mbs = [2, 4, 8, 16]

    specs = [
        ("rolig",            "skip",   0, "A. Calm (rolig) — QT-Skip, tol=0 (100% lossless)",         True,  (6.0, 19.35), "Crossover\n4×4 → 8×8"),
        ("dynamisk",         "skip",   0, "B. Dynamic (dynamisk) — QT-Skip, tol=0 (100% lossless)",   False, None,         ""),
        ("natur_fossefall",  "hybrid", 0, "C. Waterfall — QT-Hybrid, tol=0 (100% lossless)",          False, None,         ""),
        ("natur_fossefall",  "skip",   2, "D. Waterfall — QT-Skip, tol=±2 (closed-loop near-lossless)", True, (6.0, 2.99), "Crossover\n4×4 → 8×8"),
    ]

    for pi, (preset, qm, tol, title, mark_x, x_xy, x_lbl) in enumerate(specs):
        ax = fig.add_subplot(gs[pi // 2, pi % 2])
        style_ax(ax)
        all_y = []
        for bw in BIT_WIDTHS:
            ys = [
                [r["ratio_wire"] for r in sweep
                 if r["preset"] == preset and r["qt_mode"] == qm and r["tol"] == tol
                 and r["min_block"] == mb and r["bit_width"] == bw][0]
                for mb in mbs
            ]
            all_y.extend(ys)
            ax.plot(mbs, ys, "-o", lw=2.0, markersize=5.8, color=BIT_COLORS[bw],
                    label=f"{bw}-bit (k={bw//8})")
            # Annotate endpoints cleanly (mb=2 peak & mb=16)
            if bw in (8, 64) or (pi == 2 and bw == 16):
                dy = 0.025 * (max(ys) - min(ys) + 0.5)
                if pi == 1 and bw == 64:
                    ax.text(2.15, ys[0] + 0.18, f"{ys[0]:.2f}×", fontsize=6.4, color=BIT_COLORS[bw], fontweight="bold")
                elif pi == 0 and bw == 8:
                    ax.text(2.18, ys[0] + 0.15, f"{ys[0]:.2f}×", fontsize=6.6, color=BIT_COLORS[bw], fontweight="bold")
                elif pi == 0 and bw == 64:
                    ax.text(15.7, ys[-1] + 0.35, f"{ys[-1]:.2f}×", ha="right", fontsize=6.4, color=BIT_COLORS[bw], fontweight="bold")
                elif pi == 2 and bw == 16:
                    ax.text(2.18, ys[0] + 0.015, f"{ys[0]:.2f}×", fontsize=6.5, color=BIT_COLORS[bw], fontweight="bold")
                elif pi == 3 and bw == 8:
                    ax.text(2.18, ys[0] + 0.015, f"{ys[0]:.2f}×", fontsize=6.6, color=BIT_COLORS[bw], fontweight="bold")
                elif pi == 3 and bw == 64:
                    ax.text(15.7, ys[-1] + 0.03, f"{ys[-1]:.2f}×", ha="right", fontsize=6.2, color=BIT_COLORS[bw], fontweight="bold")
        if mark_x and x_xy is not None:
            ax.axvspan(4, 8, color=C_YEL, alpha=0.07, lw=0)
            ax.text(6.0, x_xy[1], x_lbl, ha="center", va="bottom",
                    fontsize=6.5, color=C_YEL, fontweight="bold")
        yr = max(all_y) - min(all_y)
        ax.set_ylim(min(all_y) - yr * 0.10, max(all_y) + yr * 0.16)
        ax.set_xticks(mbs)
        ax.set_xticklabels([f"{m}×{m}" for m in mbs], fontsize=8.3, color=FG_TEXT)
        ax.set_xlabel("Minimum allowed leaf block size (min_block)", fontsize=8.4)
        if pi % 2 == 0:
            ax.set_ylabel("Total TCP wire ratio [×]", fontsize=8.5)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=9)
        leg_loc = "lower left" if pi == 1 else "upper right"
        ax.legend(loc=leg_loc, fontsize=7.0, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Complete min_block Granularity Sweep (64 Live TCP Runs, 2×2 to 16×16 Leaves, 0 CRC32 Errors)",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig04_min_block_crossover.png"), bbox_inches="tight")
    plt.close(fig)


def fig05_corpus_wire_and_tables(idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.0, 5.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22,
                           left=0.055, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Stacked corpus wire breakdown at best fixed bit-width
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    var_order = [
        ("flat_pure",      "Flat\npure"),
        ("flat_esc",       "Flat\nesc"),
        ("qt_skip_pure",   "QT-Skip\npure"),
        ("qt_skip_esc",    "QT-Skip\nesc"),
        ("qt_dual_esc",    "QT-Dual\nesc"),
        ("qt_hybrid_pure", "QT-Hyb\npure"),
        ("qt_tol2_esc",    "QT-Tol2\nesc"),
    ]
    raw_mb = sum(idx[("flat_pure", pk, 8)]["raw_bytes"] for pk in PRESET_ORDER) / 1048576.0
    labels, d_mb, t_mb, tr_mb, h_mb = [], [], [], [], []
    for vk, vlbl in var_order:
        best_bw = min(BIT_WIDTHS, key=lambda bw: sum(idx[(vk, pk, bw)]["wire_bytes"] for pk in PRESET_ORDER))
        labels.append(f"{vlbl}\n({best_bw}b)")
        d_mb.append(sum(idx[(vk, pk, best_bw)]["data_bytes"] for pk in PRESET_ORDER) / 1048576.0)
        t_mb.append(sum(idx[(vk, pk, best_bw)]["table_bytes"] for pk in PRESET_ORDER) / 1048576.0)
        tr_mb.append(sum(idx[(vk, pk, best_bw)]["tree_bytes"] for pk in PRESET_ORDER) / 1048576.0)
        h_mb.append(sum(idx[(vk, pk, best_bw)]["header_bytes"] for pk in PRESET_ORDER) / 1048576.0)

    xc = np.arange(len(labels))
    ad, at, atr, ah = map(np.array, (d_mb, t_mb, tr_mb, h_mb))
    ax1.bar(xc, ad, color=C_8, edgecolor=BG_ROOT, label="Huffman payload")
    ax1.bar(xc, at, bottom=ad, color=C_32, edgecolor=BG_ROOT, label="Codebook table / Δ")
    ax1.bar(xc, atr, bottom=ad + at, color=C_16, edgecolor=BG_ROOT, label="Quadtree Δ-tree")
    ax1.bar(xc, ah, bottom=ad + at + atr, color=C_PURP, edgecolor=BG_ROOT, label="DHVQ headers (52 B)")
    tot = ad + at + atr + ah
    for xi, tv in zip(xc, tot):
        ax1.text(xi, tv + 0.11, f"{tv:.2f} MiB\n({raw_mb/tv:.2f}×)", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold", color=FG_TEXT)
    # Oracle per-video lossless line
    ll_vars = ("qt_skip_pure", "qt_skip_esc", "qt_dual_esc", "qt_hybrid_pure")
    oracle_mb = sum(min(idx[(v, pk, bw)]["wire_bytes"] for v in ll_vars for bw in BIT_WIDTHS)
                    for pk in PRESET_ORDER) / 1048576.0
    ax1.axhline(oracle_mb, color=C_YEL, lw=1.1, ls="--",
                label=f"Oracle QT lossless ({oracle_mb:.2f} MiB, {raw_mb/oracle_mb:.2f}×)")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(labels, fontsize=7.6, color=FG_TEXT)
    ax1.set_ylim(0, tot.max() * 1.32)
    ax1.set_ylabel("Total TCP wire volume (all 6 videos) [MiB]", fontsize=8.5)
    ax1.set_title(f"A. Full-Corpus Wire Composition (528 frames = {raw_mb:.2f} MiB raw)\nBest fixed bit-width per variant",
                  fontsize=9.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.4, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Table overhead explosion vs. QT-Hybrid collapse across 8..64 bit
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    tbl_specs = [
        ("flat_pure",      C_64,   "o", "-",  "Flat pure (unbounded W-bit dict)"),
        ("qt_skip_pure",   C_PURP, "s", "--", "QT-Skip pure (ACTIVE W-bit)"),
        ("qt_dual_esc",    C_8,    "^", "-",  "QT-Dual esc (singleton escape)"),
        ("qt_hybrid_pure", C_16,   "D", "-",  "QT-Hybrid pure (CALM=Wb, ACT=8b)"),
    ]
    for vk, col, mk, ls, lbl in tbl_specs:
        ys = [sum(idx[(vk, pk, bw)]["table_bytes"] for pk in PRESET_ORDER) / 1048576.0 for bw in BIT_WIDTHS]
        ax2.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=2.0, markersize=5.8, color=col, label=lbl)
    ax2.annotate("3.96 MiB\n(61.5% of wire!)", xy=(64, 3.958), xytext=(44, 3.55),
                 fontsize=6.5, color=C_64, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_64, lw=1.0))
    ax2.annotate("0.50 MiB\n(Dual esc)", xy=(64, 0.50), xytext=(45.5, 0.92),
                 fontsize=6.3, color=C_8, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_8, lw=1.0))
    ax2.annotate("0.087 MiB\n(−97.8% vs Flat!)", xy=(64, 0.087), xytext=(38.8, 0.235),
                 fontsize=6.4, color=C_16, fontweight="bold", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_16, lw=1.0))
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax2.set_ylim(-0.18, 4.45)
    ax2.set_ylabel("Total Huffman codebook table volume [MiB]", fontsize=8.5)
    ax2.set_title("B. Dictionary Overhead vs. Bit-Width:\nMixed-Width QT-Hybrid Kills 64-Bit Explosion",
                  fontsize=9.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=6.5, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Corpus-Wide Wire Breakdown (528 Frames, 18.56 MiB Raw) and Codebook Overhead Collapse",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig05_corpus_wire_and_tables.png"), bbox_inches="tight")
    plt.close(fig)


def fig06_visual_qt_scrubber() -> None:
    """Renders real quadtree overlays, ΔQuadtree transition maps, and depth maps from actual presets."""
    w, h, c = 128, 96, 3

    # Row 1: Calm (rolig), frame t=24 -> compare 8-bit (k=1) vs 64-bit (k=8) motion trail!
    src_calm = create_preset_source("rolig", w, h, c)
    src_calm.reset()
    calm_frames = [src_calm.next_frame()[0] for _ in range(32)]
    rep_c8 = run_quad_stream(calm_frames, w, h, c, bit_width=8, qt_mode="skip", min_block=4, keep_grids=True)
    rep_c64 = run_quad_stream(calm_frames, w, h, c, bit_width=64, qt_mode="skip", min_block=4, keep_grids=True)

    f_c = calm_frames[24]
    b_c8 = 24       # covers frame 24
    b_c64 = 3       # covers frames 24..31
    assert rep_c8.grids is not None and rep_c64.grids is not None
    c8_ov = ppm_to_rgb(render_frame_with_qt_overlay_ppm(f_c, w, h, c, rep_c8.grids[b_c8], rep_c8.grids[b_c8 - 1], zoom=3))
    c64_ov = ppm_to_rgb(render_frame_with_qt_overlay_ppm(f_c, w, h, c, rep_c64.grids[b_c64], rep_c64.grids[b_c64 - 1], zoom=3))
    c64_chg = ppm_to_rgb(render_qt_change_map_ppm(f_c, w, h, c, rep_c64.grids[b_c64], rep_c64.grids[b_c64 - 1], zoom=3))
    c64_dep = ppm_to_rgb(render_qt_depth_map_ppm(w, h, rep_c64.grids[b_c64], zoom=3))

    sk8 = rep_c8.batches[b_c8].qt_stats.skip_pct
    lf8 = rep_c8.batches[b_c8].qt_stats.leaf_count
    sk64 = rep_c64.batches[b_c64].qt_stats.skip_pct
    lf64 = rep_c64.batches[b_c64].qt_stats.leaf_count

    # Row 2: Sunset (natur_solnedgang), lossless QT-Dual 16-bit around lightning flash f=54
    src_sun = create_preset_source("natur_solnedgang", w, h, c)
    src_sun.reset()
    sun_frames = [src_sun.next_frame()[0] for _ in range(60)]
    rep_s16 = run_quad_stream(sun_frames, w, h, c, bit_width=16, qt_mode="dual", min_block=4,
                              escape_singletons=True, keep_grids=True)
    assert rep_s16.grids is not None
    b_pre = 25   # frames 50..51 (pre-flash)
    b_fla = 27   # frames 54..55 (lightning flash!)
    s_pre_ov = ppm_to_rgb(render_frame_with_qt_overlay_ppm(sun_frames[50], w, h, c, rep_s16.grids[b_pre], rep_s16.grids[b_pre - 1], zoom=3))
    s_fla_ov = ppm_to_rgb(render_frame_with_qt_overlay_ppm(sun_frames[54], w, h, c, rep_s16.grids[b_fla], rep_s16.grids[b_fla - 1], zoom=3))
    s_fla_chg = ppm_to_rgb(render_qt_change_map_ppm(sun_frames[54], w, h, c, rep_s16.grids[b_fla], rep_s16.grids[b_fla - 1], zoom=3))
    s_fla_dep = ppm_to_rgb(render_qt_depth_map_ppm(w, h, rep_s16.grids[b_fla], zoom=3))

    act_pre = rep_s16.batches[b_pre].qt_stats.active_pct
    calm_pre = rep_s16.batches[b_pre].qt_stats.calm_pct
    act_fla = rep_s16.batches[b_fla].qt_stats.active_pct
    chg_fla = rep_s16.batches[b_fla].qt_stats.structural_change_pct

    fig = plt.figure(figsize=(15.4, 7.1))
    gs = gridspec.GridSpec(2, 4, wspace=0.07, hspace=0.24,
                           left=0.02, right=0.98, top=0.86, bottom=0.11)

    tiles = [
        (0, 0, c8_ov,     f"A. Calm (t=24) — 8-bit (k=1) QT-Skip\nSKIP = {sk8:.1f}%  |  {lf8} leaves (tight trail)"),
        (0, 1, c64_ov,    f"B. Calm (t=24..31) — 64-bit (k=8) QT-Skip\nSKIP = {sk64:.1f}%  |  {lf64} leaves (swept 8-frame trail!)"),
        (0, 2, c64_chg,   "C. Calm 64-bit ΔQuadtree Map\nBatch 3 vs. Batch 2 (split / merge / shift)"),
        (0, 3, c64_dep,   "D. Calm 64-bit Depth Map\nLeaf block sizes (32×32 → 4×4)"),
        (1, 0, s_pre_ov,  f"E. Sunset (t=50..51) — 16b QT-Dual pre-flash\nCALM = {calm_pre:.1f}%  |  ACTIVE = {act_pre:.1f}%"),
        (1, 1, s_fla_ov,  f"F. Sunset (t=54..55) — Lightning Flash!\nACTIVE surges to {act_fla:.1f}% (tol=0 lossless)"),
        (1, 2, s_fla_chg, f"G. Sunset 16b ΔQuadtree at Flash\nΔQT structural change = {chg_fla:.1f}%"),
        (1, 3, s_fla_dep, "H. Sunset 16b Depth Map at Flash\nAdaptive refinement around flash regions"),
    ]
    for r, col_i, img, ttl in tiles:
        ax = fig.add_subplot(gs[r, col_i])
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(BORDER)
            sp.set_linewidth(1.1)
        ax.set_title(ttl, fontsize=7.9, fontweight="bold", pad=6, color=FG_TEXT)

    # Bottom dual color legends
    chg_handles = [
        mpatches.Patch(color="#0b1120", ec=BORDER, label="STAY_SKIP"),
        mpatches.Patch(color="#0e7490", label="STAY_CALM"),
        mpatches.Patch(color="#b45309", label="STAY_ACTIVE"),
        mpatches.Patch(color="#facc15", label="NEW_SPLIT (Δd>0)"),
        mpatches.Patch(color="#818cf8", label="MERGED (Δd<0)"),
        mpatches.Patch(color="#f43f5e", label="ESCALATED (Δc>0)"),
        mpatches.Patch(color="#10b981", label="CALMED (Δc<0)"),
    ]
    dep_handles = [
        mpatches.Patch(color="#0f1f3d", ec=BORDER, label="32×32 (d=0)"),
        mpatches.Patch(color="#0284c7", label="16×16 (d=1)"),
        mpatches.Patch(color="#10b981", label="8×8 (d=2)"),
        mpatches.Patch(color="#f59e0b", label="4×4 (d=3)"),
        mpatches.Patch(color="#f43f5e", label="2×2 (d=4)"),
    ]
    leg1 = fig.legend(handles=chg_handles, loc="lower left", bbox_to_anchor=(0.02, 0.015),
                      ncol=7, fontsize=6.6, frameon=True, facecolor=BG_PANEL, edgecolor=BORDER,
                      title="ΔQuadtree Transition Map (Panels C, G)", title_fontsize=6.9)
    leg1.get_title().set_color(C_YEL)
    leg2 = fig.legend(handles=dep_handles, loc="lower right", bbox_to_anchor=(0.98, 0.015),
                      ncol=5, fontsize=6.6, frameon=True, facecolor=BG_PANEL, edgecolor=BORDER,
                      title="Depth Map Palette (Panels D, H)", title_fontsize=6.9)
    leg2.get_title().set_color(C_CYAN)

    fig.suptitle(
        "Interactive Scrubber Visualizations: Real Rendered Quadtree Overlays, 7-Class ΔQuadtree Maps, and Depth Maps",
        fontsize=12.6, fontweight="bold", y=0.955, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig06_visual_qt_scrubber.png"), bbox_inches="tight")
    plt.close(fig)


def fig07_traces_and_fps(data: dict, idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.4, 5.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.052, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Live loopback TCP throughput [FPS]
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_f = max(idx[(v, pk, bw)]["effective_fps"]
                for v in ("qt_skip_pure", "qt_dual_esc", "qt_hybrid_pure")
                for pk in PRESET_ORDER for bw in BIT_WIDTHS)
    for bw, off in zip(BIT_WIDTHS, [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]):
        vs = [idx[("qt_skip_pure", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        vd = [idx[("qt_dual_esc", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        vh = [idx[("qt_hybrid_pure", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        ax1.bar(x + off, vs, width=w * 0.88, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.88,
                label=f"{bw}b QT-Skip")
        ax1.scatter(x + off, vh, marker="^", s=28, color="#ffffff", edgecolor=BIT_COLORS[bw],
                    linewidths=1.0, zorder=6, label="QT-Hybrid (▲)" if bw == 8 else None)
        ax1.scatter(x + off, vd, marker="o", s=18, color=BG_ROOT, edgecolor="#facc15",
                    linewidths=0.9, zorder=5, label="QT-Dual esc (○)" if bw == 8 else None)
    ax1.axhline(15.0, color=C_YEL, lw=1.0, ls="--", label="Target 15 FPS")
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.4, color=FG_TEXT)
    ax1.set_ylim(0, max_f * 1.24)
    ax1.set_ylabel("Effective live TCP speed [FPS]", fontsize=8.5)
    ax1.set_title("A. Live TCP Throughput (frames/sec)\nBars: QT-Skip  |  ○: QT-Dual  |  ▲: QT-Hybrid",
                  fontsize=9.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=6.0, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Dynamic SKIP% temporal trace (scene cuts f=30, 60)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    tr_dyn = data["traces"]["qt_skip_pure:dynamisk"]
    for bw in BIT_WIDTHS:
        xs, ys = [], []
        for r in tr_dyn[str(bw)]:
            xs.extend([r["f_start"], r["f_end"] + 1])
            ys.extend([r["skip_pct"], r["skip_pct"]])
        ax2.plot(xs, ys, lw=1.6 if bw in (8, 64) else 1.2, color=BIT_COLORS[bw], label=f"{bw}b (k={bw//8})")
    for fm in (30, 60):
        ax2.axvline(fm, color=C_YEL, lw=1.0, ls=":")
        ax2.text(fm + 1.3, 95, f"Cut f={fm}", fontsize=6.5, color=C_YEL, fontweight="bold")
    ax2.set_xlim(0, data["meta"]["frames"])
    ax2.set_ylim(-2, 105)
    ax2.set_xlabel("Frame index t", fontsize=8.4)
    ax2.set_ylabel("Quadtree SKIP area [%]", fontsize=8.4)
    ax2.set_title("B. Dynamic (QT-Skip): SKIP % Trace\nCollapses to 0% at scene cuts f=30, 60",
                  fontsize=9.1, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Sunset ACTIVE% trace (lightning flash f=54)
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    tr_sol = data["traces"]["qt_dual_esc:natur_solnedgang"]
    for bw in BIT_WIDTHS:
        xs, ys = [], []
        for r in tr_sol[str(bw)]:
            xs.extend([r["f_start"], r["f_end"] + 1])
            ys.extend([r["active_pct"], r["active_pct"]])
        ax3.plot(xs, ys, lw=1.6 if bw in (8, 64) else 1.2, color=BIT_COLORS[bw], label=f"{bw}b (k={bw//8})")
    ax3.axvline(54, color=C_YEL, lw=1.0, ls=":")
    ax3.text(55.4, 93, "Flash f=54", fontsize=6.5, color=C_YEL, fontweight="bold")
    ax3.set_xlim(0, data["meta"]["frames"])
    ax3.set_ylim(0, 105)
    ax3.set_xlabel("Frame index t", fontsize=8.4)
    ax3.set_ylabel("ACTIVE leaf area (|ΔF| > 2) [%]", fontsize=8.4)
    ax3.set_title("C. Sunset (lossless QT-Dual): ACTIVE %\nLightning flash f=54 triggers split burst",
                  fontsize=9.1, fontweight="bold", pad=10)
    ax3.legend(loc="lower right", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Real-Time Loopback TCP Throughput (FPS) and Temporal Quadtree Scrubber Traces (8–64 Bit)",
        fontsize=12.6, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "fig07_traces_and_fps.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    idx = index_rows(data["summary"])
    frames = data["meta"]["frames"]
    fig01_architecture_protocol()
    fig02_qt_vs_flat_compression(idx, frames)
    fig03_skip_decay_and_inversion(idx)
    fig04_min_block_crossover(data)
    fig05_corpus_wire_and_tables(idx)
    fig06_visual_qt_scrubber()
    fig07_traces_and_fps(data, idx)
    print("Generated 7 English IEEE figures (210 DPI) in:", CHART_DIR)


if __name__ == "__main__":
    main()
