#!/usr/bin/env python3
"""
Genererer 4 mørke analysediagrammer i results/charts/ fra results/experiment_results.json:
  01_qt_vs_flat_compression.png       — Beste tapsfrie QT vs. Flat (8/16/32/64b) + nær-tapsfri tol=2
  02_skip_decay_and_best_batch.png    — Hvordan SKIP % synker med k (8->64b) & optimalt k skifter!
  03_min_block_and_wire_breakdown.png — min_block-sveip (2/4/8/16) & wire-fordeling (tre + tabell + data)
  04_qt_scrubber_traces_and_fps.png   — Tidsserier for ΔQuadtree (dynamisk & solnedgang) + TCP FPS
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(ROOT, "results", "experiment_results.json")
CHART_DIR = os.path.join(ROOT, "results", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"
C_16 = "#10b981"
C_32 = "#f59e0b"
C_64 = "#f43f5e"
C_PURP = "#a78bfa"
C_CYAN = "#22d3ee"
C_YEL = "#facc15"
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
    "natur_nordlys": "Nordlys\n(natur)",
    "natur_fossefall": "Fossefall\n(natur)",
    "natur_solnedgang": "Solnedgang\n(natur)",
    "dynamisk": "Dynamisk\n(synt.)",
    "rolig": "Rolig\n(synt.)",
    "stress": "Stress\n(synt.)",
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
    "savefig.facecolor": BG_ROOT,
    "savefig.dpi": 195,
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


def plot_01_qt_vs_flat(idx: Dict[tuple, dict], frames: int) -> None:
    fig = plt.figure(figsize=(15.6, 5.8))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.985, top=0.81, bottom=0.14)

    panels = [
        ("flat_esc", "A. Flat Escape-DCH (UTEN quadtree)\nTotal TCP-rate (100% tapsfri)"),
        ("qt_skip_pure", "B. QT-Skip (100% tapsfri, min 4×4)\nEkstrem gevinst på rolige scener!"),
        ("qt_tol2_esc", "C. QT-Skip tol=±2 (nær-tapsfri)\nBryter AI-støy på naturvideo (52.5–68.1 dB)"),
    ]
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    shared_max_v = max(idx[(var, pk, bw)]["ratio_wire"] for var, _ in panels for bw in BIT_WIDTHS for pk in PRESET_ORDER)

    for pi, (var, title) in enumerate(panels):
        ax = fig.add_subplot(gs[pi])
        style_ax(ax)
        max_v = shared_max_v
        for bw, off in zip(BIT_WIDTHS, offsets):
            vals = [idx[(var, pk, bw)]["ratio_wire"] for pk in PRESET_ORDER]
            bars = ax.bar(x + off, vals, width=w * 0.92, color=BIT_COLORS[bw],
                          edgecolor=BG_ROOT, alpha=0.92, label=f"{bw}-bit (k={bw//8})")
            for rect, v in zip(bars, vals):
                ax.text(
                    rect.get_x() + rect.get_width() / 2, v + max_v * 0.015,
                    f"{v:.1f}×" if v >= 10 else f"{v:.2f}×",
                    ha="center", va="bottom", fontsize=5.7, fontweight="bold",
                    color=BIT_COLORS[bw], rotation=90,
                )
        ax.axhline(1.0, color=FG_MUTED, lw=0.9, ls=":", label="1.0× (rå)")
        ax.set_xticks(x)
        ax.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.5, color=FG_TEXT)
        ax.set_ylim(0, max_v * 1.29)
        if pi == 0:
            ax.set_ylabel("Total TCP kompresjonsrate (rå / sendt)", fontsize=8.6)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=10)
        ax.legend(loc="upper left", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    fig.suptitle(
        f"Quadtree + Batch-DCH vs. Flat Batch-DCH på 8, 16, 32 og 64 bit ({frames} bilder, 128×96 RGB, 0 CRC-feil)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "01_qt_vs_flat_compression.png"), bbox_inches="tight")
    plt.close(fig)


def plot_02_skip_decay_and_best_batch(idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.6, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.26, left=0.055, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Hvordan SKIP % synker med batch-størrelse k (bevegelsesspor!)
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    series = [
        ("qt_skip_pure", "rolig", C_16, "o", "-", "Rolig (tapsfri tol=0)"),
        ("qt_skip_pure", "dynamisk", C_8, "s", "-", "Dynamisk (tapsfri tol=0)"),
        ("qt_skip_pure", "stress", C_YEL, "D", "-", "Stress (tapsfri tol=0)"),
        ("qt_skip_pure", "natur_nordlys", C_PURP, "^", "-", "Nordlys (tapsfri tol=0)"),
        ("qt_tol2_esc", "natur_fossefall", C_32, "v", "--", "Fossefall (tol=±2)"),
        ("qt_tol2_esc", "natur_solnedgang", C_64, "P", "--", "Solnedgang (tol=±2)"),
    ]
    for var, pk, col, mk, ls, lbl in series:
        ys = [idx[(var, pk, bw)]["avg_skip_pct"] for bw in BIT_WIDTHS]
        ax1.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=1.85, markersize=5.5, color=col, label=lbl)
    ax1.set_xticks(BIT_WIDTHS)
    ax1.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax1.set_ylim(-2, 102)
    ax1.set_ylabel("Gjennomsnittlig Quadtree SKIP-andel [%]", fontsize=8.5)
    ax1.set_title("A. Bevegelsesspor-effekten:\nSKIP % faller når k øker (8 → 64 bit)", fontsize=9.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=6.3, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel B: Hvorfor optimalt k skifter på Rolig & Dynamisk (Flat vs QT-Skip)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    for pk, col, nm in [("rolig", C_16, "Rolig"), ("dynamisk", C_8, "Dynamisk")]:
        y_flat = [idx[("flat_pure", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS]
        y_qt = [idx[("qt_skip_pure", pk, bw)]["ratio_wire"] for bw in BIT_WIDTHS]
        ax2.plot(BIT_WIDTHS, y_flat, "--o", color=col, lw=1.5, alpha=0.8, label=f"{nm}: Flat DCH")
        ax2.plot(BIT_WIDTHS, y_qt, "-s", color=col, lw=2.2, markersize=6.0, label=f"{nm}: QT-Skip (tapsfri)")
        for bw, v in zip(BIT_WIDTHS, y_qt):
            ax2.text(bw, v + 0.45, f"{v:.1f}×", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col)
    ax2.set_xticks(BIT_WIDTHS)
    ax2.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax2.set_ylim(4.5, 21.8)
    ax2.set_ylabel("Total TCP kompresjonsrate [×]", fontsize=8.5)
    ax2.set_title("B. Skift i optimalt batch-vindu:\nFlat vil ha 64b — QT-Skip vil ha lavere k!", fontsize=9.2, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Naturvideo (tapsfri): Flat vs QT-Skip vs QT-Dual vs QT-Hybrid
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    var_specs = [
        ("flat_esc", C_PURP, "o", "--", "Flat Escape"),
        ("qt_skip_esc", C_8, "s", "-", "QT-Skip Esc"),
        ("qt_dual_esc", C_16, "^", "-", "QT-Dual Esc (CALM/ACT)"),
        ("qt_hybrid_pure", C_32, "D", "-", "QT-Hybrid (CALM=Wb, ACT=8b)"),
        ("qt_tol2_esc", C_64, "P", ":", "QT-Skip tol=±2"),
    ]
    for var, col, mk, ls, lbl in var_specs:
        # Snitt over de 3 naturvideoene
        ys = [
            float(np.mean([idx[(var, pk, bw)]["ratio_wire"] for pk in ("natur_nordlys", "natur_fossefall", "natur_solnedgang")]))
            for bw in BIT_WIDTHS
        ]
        ax3.plot(BIT_WIDTHS, ys, ls=ls, marker=mk, lw=1.9, markersize=5.5, color=col, label=lbl)
    ax3.set_xticks(BIT_WIDTHS)
    ax3.set_xticklabels(["8b\n(k=1)", "16b\n(k=2)", "32b\n(k=4)", "64b\n(k=8)"], fontsize=8.0)
    ax3.set_ylabel("Snitt total TCP-rate (3 naturvideoer)", fontsize=8.5)
    ax3.set_title("C. Naturvideo: Tapsfrie QT-varianter\nvs. Flat Escape og tol=±2", fontsize=9.2, fontweight="bold", pad=10)
    ax3.legend(loc="best", fontsize=6.2, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Samspill mellom Quadtree-partisjonering og Batch-bredde (k = 1, 2, 4, 8)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "02_skip_decay_and_best_batch.png"), bbox_inches="tight")
    plt.close(fig)


def plot_03_min_block_and_breakdown(data: dict, idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.6, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.26,
                           left=0.055, right=0.985, top=0.81, bottom=0.14)
    sweep = data["min_block_sweep"]
    mbs = [2, 4, 8, 16]

    def draw_sweep(ax: plt.Axes, preset: str, qm: str, tol: int, title: str) -> None:
        style_ax(ax)
        for bw in BIT_WIDTHS:
            ys = [
                [r["ratio_wire"] for r in sweep if r["preset"] == preset and r["qt_mode"] == qm and r["tol"] == tol and r["min_block"] == mb and r["bit_width"] == bw][0]
                for mb in mbs
            ]
            ax.plot(mbs, ys, "-o", lw=1.9, markersize=5.5, color=BIT_COLORS[bw], label=f"{bw}-bit (k={bw//8})")
        ax.set_xticks(mbs)
        ax.set_xticklabels([f"{m}×{m}" for m in mbs], fontsize=8.1)
        ax.set_xlabel("Minste tillatte bladstørrelse (min_block)", fontsize=8.4)
        ax.set_ylabel("Total TCP kompresjonsrate [×]", fontsize=8.4)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=10)
        ax.legend(loc="best", fontsize=6.8, facecolor=BG_PANEL, edgecolor=BORDER)

    draw_sweep(fig.add_subplot(gs[0]), "rolig", "skip", 0, "A. min_block-sveip: Rolig\n(QT-Skip, 100% tapsfri)")
    draw_sweep(fig.add_subplot(gs[1]), "natur_fossefall", "skip", 2, "B. min_block-sveip: Fossefall\n(QT-Skip, nær-tapsfri tol=±2)")

    # Panel C: Samlet korpus-wire (MiB) over alle 6 videoer (528 bilder = 18.56 MiB rå)
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    var_order = [
        ("flat_pure", "Flat\npure"),
        ("flat_esc", "Flat\nesc"),
        ("qt_skip_pure", "QT-Skip\npure"),
        ("qt_skip_esc", "QT-Skip\nesc"),
        ("qt_dual_esc", "QT-Dual\nesc"),
        ("qt_hybrid_pure", "QT-Hyb\npure"),
        ("qt_tol2_esc", "QT-Tol2\nesc"),
    ]
    # Vis beste faste bit-bredde per variant + stablet fordeling (data / tabell / tre / header)
    labels, d_mb, t_mb, tr_mb, h_mb, best_bws = [], [], [], [], [], []
    for vk, vlbl in var_order:
        best_bw = min(BIT_WIDTHS, key=lambda bw: sum(idx[(vk, pk, bw)]["wire_bytes"] for pk in PRESET_ORDER))
        best_bws.append(best_bw)
        labels.append(f"{vlbl}\n({best_bw}b)")
        d_mb.append(sum(idx[(vk, pk, best_bw)]["data_bytes"] for pk in PRESET_ORDER) / (1024 * 1024))
        t_mb.append(sum(idx[(vk, pk, best_bw)]["table_bytes"] for pk in PRESET_ORDER) / (1024 * 1024))
        tr_mb.append(sum(idx[(vk, pk, best_bw)]["tree_bytes"] for pk in PRESET_ORDER) / (1024 * 1024))
        h_mb.append(sum(idx[(vk, pk, best_bw)]["header_bytes"] for pk in PRESET_ORDER) / (1024 * 1024))

    xc = np.arange(len(labels))
    ad, at, atr, ah = np.array(d_mb), np.array(t_mb), np.array(tr_mb), np.array(h_mb)
    ax3.bar(xc, ad, color=C_8, edgecolor=BG_ROOT, label="Bildedata (Huffman)")
    ax3.bar(xc, at, bottom=ad, color=C_32, edgecolor=BG_ROOT, label="Huffman-tabell / Δ")
    ax3.bar(xc, atr, bottom=ad + at, color=C_16, edgecolor=BG_ROOT, label="Quadtree-tre (Δ)")
    ax3.bar(xc, ah, bottom=ad + at + atr, color=C_PURP, edgecolor=BG_ROOT, label="DHVQ-headere")
    tot = ad + at + atr + ah
    raw_mb = 6 * idx[("flat_pure", "rolig", 8)]["raw_bytes"] / (1024 * 1024)
    for xi, tv in zip(xc, tot):
        ax3.text(xi, tv + 0.12, f"{tv:.2f}\n({raw_mb/tv:.2f}×)", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=FG_TEXT)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels, fontsize=6.9, color=FG_TEXT)
    ax3.set_ylim(0, tot.max() * 1.28)
    ax3.set_ylabel("Total TCP-wire for alle 6 videoer [MiB]", fontsize=8.4)
    ax3.set_title(f"C. Korpus-total (528 bilder = {raw_mb:.1f} MiB rå)\nBeste faste bit-bredde per variant", fontsize=9.1, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", fontsize=6.2, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Optimal Minste Blokkstørrelse (min_block) og Samlet Wire-Fordeling (Data + Tabell + Tre)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "03_min_block_and_wire_breakdown.png"), bbox_inches="tight")
    plt.close(fig)


def plot_04_traces_and_fps(data: dict, idx: Dict[tuple, dict]) -> None:
    fig = plt.figure(figsize=(15.4, 5.7))
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.055, right=0.985, top=0.81, bottom=0.14)

    # Panel A: Effektiv TCP FPS for qt_skip_esc vs qt_hybrid_pure
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    x = np.arange(len(PRESET_ORDER))
    w = 0.20
    max_f = max(idx[(v, pk, bw)]["effective_fps"] for v in ("qt_skip_pure", "qt_hybrid_pure") for pk in PRESET_ORDER for bw in BIT_WIDTHS)
    for bw, off in zip(BIT_WIDTHS, [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]):
        vs = [idx[("qt_skip_pure", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        vh = [idx[("qt_hybrid_pure", pk, bw)]["effective_fps"] for pk in PRESET_ORDER]
        ax1.bar(x + off, vs, width=w * 0.90, color=BIT_COLORS[bw], edgecolor=BG_ROOT, alpha=0.9, label=f"{bw}b QT-Skip")
        ax1.scatter(x + off, vh, marker="^", s=26, color="#ffffff", edgecolor=BIT_COLORS[bw], linewidths=1.0,
                    zorder=5, label="QT-Hybrid (▲)" if bw == 8 else None)
    ax1.axhline(15.0, color=C_YEL, lw=1.0, ls="--", label="Mål-FPS (15)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([PRESET_SHORT[p] for p in PRESET_ORDER], fontsize=7.3, color=FG_TEXT)
    ax1.set_ylim(0, max_f * 1.22)
    ax1.set_ylabel("Effektiv TCP-hastighet [FPS]", fontsize=8.5)
    ax1.set_title("A. Live TCP-hastighet (bilder/sek)\nSøyler: QT-Skip  |  ▲: QT-Hybrid", fontsize=9.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=6.1, facecolor=BG_PANEL, edgecolor=BORDER, ncol=2)

    # Panel B: Dynamisk SKIP % over tid for 8/16/32/64 bit (viser scenskift f=30, 60!)
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    tr_dyn = data["traces"]["qt_skip_pure:dynamisk"]
    for bw in BIT_WIDTHS:
        xs, ys = [], []
        for r in tr_dyn[str(bw)]:
            xs.extend([r["f_start"], r["f_end"] + 1])
            ys.extend([r["skip_pct"], r["skip_pct"]])
        ax2.plot(xs, ys, lw=1.55 if bw in (8, 64) else 1.2, color=BIT_COLORS[bw], label=f"{bw}b (k={bw//8})")
    for fm in (30, 60):
        ax2.axvline(fm, color=C_YEL, lw=1.0, ls=":")
        ax2.text(fm + 1.2, 95, f"f={fm}", fontsize=6.7, color=C_YEL, fontweight="bold")
    ax2.set_xlim(0, data["meta"]["frames"])
    ax2.set_ylim(-2, 104)
    ax2.set_xlabel("Bildenummer t", fontsize=8.4)
    ax2.set_ylabel("Quadtree SKIP-andel [%]", fontsize=8.4)
    ax2.set_title("B. Dynamisk: SKIP % ved spoling\n(kollapser til 0% ved sceneskift f=30, 60)", fontsize=9.1, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER)

    # Panel C: Solnedgang lynblink f=54 — ΔQuadtree strukturell endring (QT-Dual tol=0)
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    tr_sol = data["traces"]["qt_dual_esc:natur_solnedgang"]
    for bw in BIT_WIDTHS:
        xs, ys = [], []
        for r in tr_sol[str(bw)]:
            xs.extend([r["f_start"], r["f_end"] + 1])
            ys.extend([r["active_pct"], r["active_pct"]])
        ax3.plot(xs, ys, lw=1.55 if bw in (8, 64) else 1.2, color=BIT_COLORS[bw], label=f"{bw}b (k={bw//8})")
    ax3.axvline(54, color=C_YEL, lw=1.0, ls=":")
    ax3.text(55.5, 93, "Lyn f=54", fontsize=6.7, color=C_YEL, fontweight="bold")
    ax3.set_xlim(0, data["meta"]["frames"])
    ax3.set_ylim(0, 105)
    ax3.set_xlabel("Bildenummer t", fontsize=8.4)
    ax3.set_ylabel("ACTIVE-andel (|ΔF| > 2) [%]", fontsize=8.4)
    ax3.set_title("C. Solnedgang (tapsfri QT-Dual):\nLynblink f=54 utløser massiv QT-splitt!", fontsize=9.1, fontweight="bold", pad=10)
    ax3.legend(loc="lower right", fontsize=6.6, facecolor=BG_PANEL, edgecolor=BORDER)

    fig.suptitle(
        "Gjennomstrømming (FPS) og Tidsforløp for Quadtree-Endringer under Spoling (8–64 bit)",
        fontsize=12.8, fontweight="bold", y=0.96, color=FG_TEXT,
    )
    fig.savefig(os.path.join(CHART_DIR, "04_qt_scrubber_traces_and_fps.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    with open(JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    idx = index_rows(data["summary"])
    frames = data["meta"]["frames"]
    plot_01_qt_vs_flat(idx, frames)
    plot_02_skip_decay_and_best_batch(idx)
    plot_03_min_block_and_breakdown(data, idx)
    plot_04_traces_and_fps(data, idx)
    print("Lagret 4 quadtree-diagrammer i:", CHART_DIR)


if __name__ == "__main__":
    main()
