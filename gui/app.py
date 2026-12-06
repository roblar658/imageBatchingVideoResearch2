"""
To-fase Tkinter GUI & Interaktivt Quadtree-Spolingsstudio for
Temporal Quadtree + Batch Delta-Kanonisk Huffman (8, 16, 32 og 64 bit).

  FASE 1 — LIVE TCP-VIDEO:
      Strømmer videoen i batches på k = bit_width // 8 bilder over ekte lokal
      TCP (127.0.0.1). Valgfri live quadtree-overlay underveis.

  FASE 2 — SLUTT-OPPSUMMERING & INTERAKTIV QUADTREE-SPOLING:
      * Tidslinje-spoler (slider) + Spill/Pause (Space) + hastighet (0.25x..2x)
        + hopp mellom endrings-spikes + klikk i alle 3 grafer + piltaster.
      * Venstre bilde: Original/dekodet med fargekodet quadtree-rutenett.
      * Høyre bilde: Velg mellom ΔQuadtree (splitt/merge/eskalering/roet),
        Dybdekart (32→16→8→4→2), Piksel-diff (ΔF) og Klient dekodet (CRC32).
      * Klikkbare byte-lanes (F0..Fk-1 + 0x00 padding på delvise slutt-batches).
      * Live blokkstørrelses-fordeling (32/16/8/4/2) som oppdateres mens du spoler!
      * Synkronisert 4-bilders spolevindu ("🔍 Spol 8/16/32/64"): ÉN felles
        slider som flytter 8-, 16-, 32- og 64-bits quadtree samtidig!
      * Live QT vs. Flat TCP-sammenligning ("⚡ Sammenlign QT vs Flat").
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple

from codec.batch_huffman import (
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from codec.quadtree import (
    DEFAULT_CALM_THRESH,
    QT_MODE_LABELS,
    QuadtreeGrid,
    SUPPORTED_MIN_BLOCKS,
    TREE_SER_KEEP,
    TREE_SER_RAW,
    TREE_SER_XOR_RLE,
    render_frame_with_qt_overlay_ppm,
    render_qt_change_map_ppm,
    render_qt_depth_map_ppm,
)
from network.stream_nodes import (
    QuadBatchChangeEvent,
    QuadBatchReport,
    QuadBatchStreamSession,
    QuadBatchTelemetry,
    detect_quad_change_events,
    run_quad_stream,
)
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
    frames_diff_to_ppm,
    frames_to_ppm,
)

# Mørkt fargetema (konsistent med delta_huffman_video_natur / _batch)
BG_ROOT = "#0b1120"
BG_CARD = "#131c31"
BG_PANEL = "#1b2742"
BG_INPUT = "#243252"
BORDER = "#2d3f63"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"

C_8 = "#38bdf8"      # 8-bit (himmelblå)
C_16 = "#10b981"     # 16-bit (smaragd)
C_32 = "#f59e0b"     # 32-bit (rav/oransje)
C_64 = "#f43f5e"     # 64-bit (rødrosa)
C_PURP = "#a78bfa"   # lilla
C_CYAN = "#22d3ee"   # cyan
C_YEL = "#facc15"    # gul (splitt / aktiv markør)
C_INDIGO = "#818cf8" # indigo (sammenslått)
BG_SPIKE = "#331424"
BG_BATCH = "#2b2a14"

BIT_COLORS = {8: C_8, 16: C_16, 32: C_32, 64: C_64}
LANE_COLORS = [
    "#0ea5e9", "#10b981", "#f59e0b", "#f43f5e",
    "#a78bfa", "#22d3ee", "#fb923c", "#e879f9",
]

BIT_OPTIONS = ["8-bit (k=1)", "16-bit (k=2)", "32-bit (k=4)", "64-bit (k=8)"]
BIT_LBL_TO_INT = dict(zip(BIT_OPTIONS, SUPPORTED_BIT_WIDTHS))
BIT_INT_TO_LBL = dict(zip(SUPPORTED_BIT_WIDTHS, BIT_OPTIONS))

QT_KEYS = ["dual", "hybrid", "skip", "flat"]
QT_OPTIONS = [QT_MODE_LABELS[k] for k in QT_KEYS]
QT_LBL_TO_KEY = {QT_MODE_LABELS[k]: k for k in QT_KEYS}

MIN_BLK_OPTIONS = [f"{b}×{b}" for b in SUPPORTED_MIN_BLOCKS]
MIN_BLK_LBL_TO_INT = dict(zip(MIN_BLK_OPTIONS, SUPPORTED_MIN_BLOCKS))
MIN_BLK_INT_TO_LBL = dict(zip(SUPPORTED_MIN_BLOCKS, MIN_BLK_OPTIONS))

TOL_OPTIONS = ["0 (tapsfri)", "1 (±1)", "2 (±2)", "4 (±4)", "8 (±8)"]
TOL_VALS = [0, 1, 2, 4, 8]
TOL_LBL_TO_INT = dict(zip(TOL_OPTIONS, TOL_VALS))
TOL_INT_TO_LBL = dict(zip(TOL_VALS, TOL_OPTIONS))

RIGHT_VIEW_OPTIONS = [
    "ΔQuadtree (splitt/merge)",
    "Dybdekart (32→2)",
    "Piksel-diff (ΔF)",
    "Klient dekodet (CRC32)",
]
SPEED_OPTIONS = ["0.25×", "0.5×", "1×", "2×"]
SPEED_MAP = {"0.25×": 0.25, "0.5×": 0.5, "1×": 1.0, "2×": 2.0}


def _fmt_bytes(n: float) -> str:
    if abs(n) >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{int(round(n))} B"


@dataclass
class QuadGuiRunReport:
    report: QuadBatchReport
    tcp_port: int
    video_path: Optional[str]
    server_frames: List[bytes]
    client_frames: List[bytes]
    grids: List[QuadtreeGrid]
    frame_to_batch: List[int]
    frame_to_lane: List[int]
    spike_batch_indices: List[int]
    spike_events: List[QuadBatchChangeEvent]

    @property
    def frame_count(self) -> int:
        return len(self.server_frames)


def _build_gui_report(
    batches: List[QuadBatchTelemetry],
    server_frames: List[bytes],
    client_frames: List[bytes],
    grids: List[QuadtreeGrid],
    wall_ms: float,
    source_name: str,
    preset_key: str,
    video_path: Optional[str],
    width: int,
    height: int,
    channels: int,
    bit_width: int,
    qt_mode: str,
    min_block: int,
    calm_thresh: int,
    tol: int,
    temporal_diff: bool,
    escape_singletons: bool,
    stability: float,
    tcp_port: int,
) -> QuadGuiRunReport:
    act_modes = {MODE_KEEP_PREV: 0, MODE_DELTA_UPDATE: 0, MODE_FULL_TABLE: 0}
    tree_modes = {TREE_SER_KEEP: 0, TREE_SER_RAW: 0, TREE_SER_XOR_RLE: 0}
    for b in batches:
        act_modes[b.act_update_mode] = act_modes.get(b.act_update_mode, 0) + 1
        tree_modes[b.tree_ser_mode] = tree_modes.get(b.tree_ser_mode, 0) + 1

    exact_all = all(b.exact_lossless for b in batches)
    fin_psnr = [b.psnr_db for b in batches if math.isfinite(b.psnr_db)]
    avg_psnr = float("inf") if exact_all else (sum(fin_psnr) / len(fin_psnr) if fin_psnr else float("inf"))
    avg_mae = sum(b.mae * b.actual_frames for b in batches) / max(1, len(server_frames))
    events = detect_quad_change_events(batches)

    rep = QuadBatchReport(
        preset_key=preset_key,
        source_name=source_name,
        bit_width=bit_width,
        frames_per_batch=bit_width // 8,
        qt_mode_name=qt_mode,
        min_block=min_block,
        calm_thresh=calm_thresh,
        tol=tol,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
        stability=stability,
        width=width,
        height=height,
        channels=channels,
        total_frames=len(server_frames),
        batches=batches,
        wall_time_ms=wall_ms,
        total_encode_ms=sum(b.server_encode_ms for b in batches),
        total_decode_ms=sum(b.client_decode_ms for b in batches),
        total_raw_bytes=sum(b.raw_bytes for b in batches),
        total_header_bytes=sum(b.header_bytes for b in batches),
        total_tree_bytes=sum(b.tree_bytes for b in batches),
        total_table_bytes=sum(b.total_table_bytes for b in batches),
        total_data_bytes=sum(b.total_data_bytes for b in batches),
        total_wire_bytes=sum(b.total_wire_bytes for b in batches),
        crc_failures=sum(1 for b in batches if not b.crc_ok),
        exact_lossless_all=exact_all,
        avg_psnr_db=avg_psnr,
        avg_mae=avg_mae,
        act_mode_counts=act_modes,
        tree_mode_counts=tree_modes,
        change_events=events,
        grids=grids,
    )

    f2b: List[int] = []
    f2l: List[int] = []
    for bi, b in enumerate(batches):
        for lane in range(b.actual_frames):
            f2b.append(bi)
            f2l.append(lane)

    spk_idxs = sorted({e.batch_idx for e in events})
    return QuadGuiRunReport(
        report=rep,
        tcp_port=tcp_port,
        video_path=video_path,
        server_frames=server_frames,
        client_frames=client_frames,
        grids=grids,
        frame_to_batch=f2b,
        frame_to_lane=f2l,
        spike_batch_indices=spk_idxs,
        spike_events=events,
    )


class QuadtreeVideoStudioApp:
    PLAY_ZOOM = 3     # 384 x 288 i Fase 1
    INSPECT_ZOOM = 2  # 256 x 192 i Fase 2

    def __init__(
        self,
        root: tk.Tk,
        preset: str = DEFAULT_PRESET,
        video_path: Optional[str] = None,
        bit_width: int = 16,
        qt_mode: str = "dual",
        min_block: int = 4,
        calm_thresh: int = DEFAULT_CALM_THRESH,
        tol: int = 0,
        num_frames: int = 88,
        width: int = 128,
        height: int = 96,
        channels: int = 3,
        temporal_diff: bool = True,
        escape_singletons: bool = True,
        stability: float = 0.35,
        target_fps: float = 15.0,
        auto_start: bool = True,
    ) -> None:
        self.root = root
        self.preset = preset if preset in SCENE_PRESETS else DEFAULT_PRESET
        self.video_path = video_path
        self.bit_width = bit_width if bit_width in SUPPORTED_BIT_WIDTHS else 16
        self.qt_mode = qt_mode if qt_mode in QT_KEYS else "dual"
        self.min_block = min_block if min_block in SUPPORTED_MIN_BLOCKS else 4
        self.calm_thresh = max(1, min(16, int(calm_thresh)))
        self.tol = tol if tol in TOL_VALS else 0
        self.num_frames = num_frames
        self.width = width
        self.height = height
        self.channels = channels
        self.temporal_diff = temporal_diff
        self.escape_singletons = escape_singletons
        self.stability = stability
        self.target_fps = max(1.0, target_fps)

        self.closing = False
        self._cancel_run = False
        self._running = False
        self._gui_report: Optional[QuadGuiRunReport] = None
        self._selected_idx = 0
        self._scrub_playing = False
        self._scrub_job: Optional[str] = None
        self._updating_scale = False

        self._spike_batch_set: Set[int] = set()
        self._spike_event_map: Dict[int, QuadBatchChangeEvent] = {}
        self._top_event_lookup: Dict[str, int] = {}
        self._batch_to_top_label: Dict[int, str] = {}
        self._chart_bounds: Dict[str, Tuple[float, float]] = {
            "bytes": (54.0, 260.0),
            "qt": (44.0, 260.0),
            "ratio": (46.0, 260.0),
        }

        self._video_queue: "queue.Queue[Tuple]" = queue.Queue(maxsize=2)
        self._done_report: Optional[QuadGuiRunReport] = None
        self._run_error: Optional[str] = None

        self._srv_photo: Optional[tk.PhotoImage] = None
        self._cli_photo: Optional[tk.PhotoImage] = None
        self._sum_left_photo: Optional[tk.PhotoImage] = None
        self._sum_right_photo: Optional[tk.PhotoImage] = None
        self._lane_buttons: List[tk.Button] = []

        self.root.title("Quadtree + Batch Delta-Huffman Studio")
        self.root.configure(bg=BG_ROOT)
        self.root.geometry("1460x950")
        self.root.minsize(1200, 780)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_styles()

        self.frame_video_phase = tk.Frame(self.root, bg=BG_ROOT)
        self.frame_summary_phase = tk.Frame(self.root, bg=BG_ROOT)
        self._build_video_phase_ui()
        self._build_summary_phase_ui()

        if auto_start:
            self._start_video_run()
        self.root.after(20, self._poll_playback)

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_PANEL,
            foreground=FG_TEXT,
            arrowcolor=FG_TEXT,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT)],
            foreground=[("readonly", FG_TEXT)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", FG_TEXT)],
        )
        style.configure(
            "Video.Horizontal.TProgressbar",
            troughcolor=BG_PANEL,
            background=C_8,
            bordercolor=BG_ROOT,
            lightcolor=C_8,
            darkcolor=C_8,
            thickness=8,
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG_TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0284c7")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # =====================================================================
    # FASE 1: LIVE TCP-VIDEO
    # =====================================================================
    def _build_video_phase_ui(self) -> None:
        wrap = tk.Frame(self.frame_video_phase, bg=BG_ROOT)
        wrap.place(relx=0.5, rely=0.5, anchor="center")

        self.lbl_play_header = tk.Label(
            wrap, text="Kjører video...", bg=BG_ROOT, fg=FG_TEXT, font=("Segoe UI", 13, "bold")
        )
        self.lbl_play_header.pack(pady=(0, 3))
        self.lbl_play_sub = tk.Label(
            wrap, text="", bg=BG_ROOT, fg=C_16, font=("Consolas", 9, "bold")
        )
        self.lbl_play_sub.pack(pady=(0, 12))

        vrow = tk.Frame(wrap, bg=BG_ROOT)
        vrow.pack()

        scol = tk.Frame(vrow, bg=BG_ROOT)
        scol.pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(
            scol, text="SERVER (Original video)", bg=BG_ROOT, fg=C_8, font=("Segoe UI", 10, "bold")
        ).pack(pady=(0, 6))
        sb = tk.Frame(scol, bg="#020617", highlightbackground=C_8, highlightthickness=2)
        sb.pack()
        self.lbl_play_srv = tk.Label(
            sb, bg="#020617", width=self.width * self.PLAY_ZOOM, height=self.height * self.PLAY_ZOOM
        )
        self.lbl_play_srv.pack()

        ccol = tk.Frame(vrow, bg=BG_ROOT)
        ccol.pack(side=tk.LEFT, padx=(20, 0))
        tk.Label(
            ccol, text="KLIENT (Dekodet Quadtree-batch over TCP)",
            bg=BG_ROOT, fg=C_16, font=("Segoe UI", 10, "bold"),
        ).pack(pady=(0, 6))
        cb = tk.Frame(ccol, bg="#020617", highlightbackground=C_16, highlightthickness=2)
        cb.pack()
        self.lbl_play_cli = tk.Label(
            cb, bg="#020617", width=self.width * self.PLAY_ZOOM, height=self.height * self.PLAY_ZOOM
        )
        self.lbl_play_cli.pack()

        prow = tk.Frame(wrap, bg=BG_ROOT)
        prow.pack(fill=tk.X, pady=(16, 0))
        self.pb_video = ttk.Progressbar(
            prow, orient=tk.HORIZONTAL, mode="determinate", style="Video.Horizontal.TProgressbar"
        )
        self.pb_video.pack(fill=tk.X, pady=(0, 8))

        bot = tk.Frame(prow, bg=BG_ROOT)
        bot.pack(fill=tk.X)
        self.lbl_play_progress = tk.Label(
            bot, text="Starter...", bg=BG_ROOT, fg=FG_MUTED, font=("Consolas", 10)
        )
        self.lbl_play_progress.pack(side=tk.LEFT)

        self.var_live_qt = tk.BooleanVar(value=True)
        tk.Checkbutton(
            bot,
            text="Vis live quadtree-rutenett på klient",
            variable=self.var_live_qt,
            bg=BG_ROOT,
            fg=C_YEL,
            selectcolor=BG_INPUT,
            activebackground=BG_ROOT,
            activeforeground=C_YEL,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

    # =====================================================================
    # FASE 2: OPPSUMMERING & INTERAKTIV QUADTREE-SPOLING
    # =====================================================================
    def _build_kv_row(self, parent: tk.Frame, label_text: str, value_color: str) -> tk.Label:
        r = tk.Frame(parent, bg=BG_CARD)
        r.pack(fill=tk.X, padx=9, pady=1)
        r.columnconfigure(0, weight=1)
        tk.Label(r, text=label_text, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8), anchor="w").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        val = tk.Label(r, text="-", bg=BG_CARD, fg=value_color, font=("Consolas", 8, "bold"), anchor="e")
        val.grid(row=0, column=1, sticky="e")
        return val

    def _build_summary_phase_ui(self) -> None:
        # 1. Toppbar + 2 kompakte kontrollrader
        top = tk.Frame(
            self.frame_summary_phase, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        top.pack(fill=tk.X, padx=10, pady=(7, 5))

        tr = tk.Frame(top, bg=BG_CARD)
        tr.pack(fill=tk.X, padx=10, pady=(5, 2))
        tk.Label(
            tr,
            text="QUADTREE + BATCH DELTA-HUFFMAN STUDIO (8 / 16 / 32 / 64 BIT · INTERAKTIV SPOLING)",
            bg=BG_CARD,
            fg=C_8,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        self.lbl_sum_badge = tk.Label(
            tr, text="FERDIG", bg="#064e3b", fg="#6ee7b7",
            font=("Consolas", 8, "bold"), padx=9, pady=2,
        )
        self.lbl_sum_badge.pack(side=tk.RIGHT)

        # Kontrollrad 1
        c1 = tk.Frame(top, bg=BG_CARD)
        c1.pack(fill=tk.X, padx=10, pady=(2, 2))

        tk.Label(c1, text="Video:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 3))
        self.preset_var = tk.StringVar(value=SCENE_PRESETS[self.preset])
        self._preset_rev = {v: k for k, v in SCENE_PRESETS.items()}
        self.cmb_scene = ttk.Combobox(
            c1, textvariable=self.preset_var, values=list(SCENE_PRESETS.values()),
            state="readonly", width=31, style="Dark.TCombobox",
        )
        self.cmb_scene.pack(side=tk.LEFT, padx=(0, 4))
        self.cmb_scene.bind("<<ComboboxSelected>>", lambda _e: setattr(self, "video_path", None))

        tk.Button(
            c1, text="📂 Fil", command=self._choose_video_file,
            bg=BG_PANEL, fg=FG_TEXT, activebackground=BG_INPUT, activeforeground=FG_TEXT,
            relief=tk.FLAT, font=("Segoe UI", 8), padx=6, pady=2, cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 7))

        tk.Label(c1, text="Bit:", bg=BG_CARD, fg=C_YEL, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.var_bit_lbl = tk.StringVar(value=BIT_INT_TO_LBL[self.bit_width])
        ttk.Combobox(
            c1, textvariable=self.var_bit_lbl, values=BIT_OPTIONS,
            state="readonly", width=11, style="Dark.TCombobox",
        ).pack(side=tk.LEFT, padx=(0, 7))

        tk.Label(c1, text="QT:", bg=BG_CARD, fg=C_CYAN, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        self.var_qt_lbl = tk.StringVar(value=QT_MODE_LABELS[self.qt_mode])
        ttk.Combobox(
            c1, textvariable=self.var_qt_lbl, values=QT_OPTIONS,
            state="readonly", width=24, style="Dark.TCombobox",
        ).pack(side=tk.LEFT, padx=(0, 7))

        tk.Label(c1, text="Bilder:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 2))
        self.var_num_frames = tk.IntVar(value=self.num_frames)
        tk.Spinbox(
            c1, from_=1, to=600, increment=8, textvariable=self.var_num_frames, width=4,
            bg=BG_INPUT, fg=FG_TEXT, buttonbackground=BG_PANEL, insertbackground=FG_TEXT,
            relief=tk.FLAT, font=("Consolas", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            c1, text="▶ Kjør", command=self._rerun,
            bg="#0284c7", fg="#ffffff", activebackground="#0369a1", activeforeground="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=11, pady=3, cursor="hand2",
        ).pack(side=tk.RIGHT)

        tk.Button(
            c1, text="⚡ QT vs Flat", command=self._open_compare_dialog,
            bg="#4338ca", fg="#ffffff", activebackground="#3730a3", activeforeground="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=9, pady=3, cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(0, 5))

        tk.Button(
            c1, text="🔍 Spol 8/16/32/64", command=self._open_4up_scrubber,
            bg="#0f766e", fg="#ffffff", activebackground="#115e59", activeforeground="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=9, pady=3, cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(0, 5))

        # Kontrollrad 2
        c2 = tk.Frame(top, bg=BG_CARD)
        c2.pack(fill=tk.X, padx=10, pady=(1, 5))

        tk.Label(c2, text="Min blokk:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 3))
        self.var_mb_lbl = tk.StringVar(value=MIN_BLK_INT_TO_LBL[self.min_block])
        ttk.Combobox(
            c2, textvariable=self.var_mb_lbl, values=MIN_BLK_OPTIONS,
            state="readonly", width=6, style="Dark.TCombobox",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(c2, text="Terskel (tol):", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 3))
        self.var_tol_lbl = tk.StringVar(value=TOL_INT_TO_LBL.get(self.tol, "0 (tapsfri)"))
        ttk.Combobox(
            c2, textvariable=self.var_tol_lbl, values=TOL_OPTIONS,
            state="readonly", width=11, style="Dark.TCombobox",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(c2, text="Calm ≤:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(0, 2))
        self.var_calm = tk.IntVar(value=self.calm_thresh)
        tk.Spinbox(
            c2, from_=1, to=12, textvariable=self.var_calm, width=3,
            bg=BG_INPUT, fg=C_CYAN, buttonbackground=BG_PANEL, insertbackground=FG_TEXT,
            relief=tk.FLAT, font=("Consolas", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.var_escape = tk.BooleanVar(value=self.escape_singletons)
        tk.Checkbutton(
            c2, text="Escape singletons", variable=self.var_escape,
            bg=BG_CARD, fg=C_16, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=C_16, font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.var_gray = tk.BooleanVar(value=(self.channels == 1))
        tk.Checkbutton(
            c2, text="Gråtone", variable=self.var_gray,
            bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_INPUT,
            activebackground=BG_CARD, activeforeground=FG_TEXT, font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(c2, text="α:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self.var_stab = tk.DoubleVar(value=self.stability)
        self.lbl_stab = tk.Label(
            c2, text=f"{self.stability:.2f}", bg=BG_CARD, fg=C_32, font=("Consolas", 8, "bold"), width=4
        )
        tk.Scale(
            c2, from_=0.0, to=0.90, resolution=0.05, orient=tk.HORIZONTAL,
            variable=self.var_stab, command=lambda v: self.lbl_stab.configure(text=f"{float(v):.2f}"),
            showvalue=False, length=68, bg=BG_CARD, fg=FG_TEXT, troughcolor=BG_INPUT, highlightthickness=0,
        ).pack(side=tk.LEFT, padx=(2, 1))
        self.lbl_stab.pack(side=tk.LEFT)

        tk.Label(
            c2, text="Space = Spill/Pause · ←/→ = ±1 bilde · Dra slider for å spole QT-endringer",
            bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 7),
        ).pack(side=tk.RIGHT)

        # 2. Rad med 6 KPI-kort
        kpi = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        kpi.pack(fill=tk.X, padx=10, pady=(0, 5))
        self.kpi_cards: Dict[str, Tuple[tk.Label, tk.Label]] = {}
        defs = [
            ("ratio", "TOTAL KOMPRESJON (TCP)", C_16),
            ("wire", "RÅ → TCP SENDT", C_8),
            ("skip", "QUADTREE SKIP / CALM", C_CYAN),
            ("overhead", "TRE + HUFFMAN-TABELL", C_32),
            ("qtchg", "QUADTREE-ENDRINGER", C_64),
            ("crc", "KVALITET / CRC32", C_16),
        ]
        for i, (k, title, col) in enumerate(defs):
            kpi.columnconfigure(i, weight=1, uniform="qkpi")
            card = tk.Frame(kpi, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 5, 0))
            tk.Label(card, text=title, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 7, "bold")).pack(
                anchor="w", padx=8, pady=(4, 1)
            )
            big = tk.Label(card, text="-", bg=BG_CARD, fg=col, font=("Consolas", 12, "bold"))
            big.pack(anchor="w", padx=8)
            sub = tk.Label(card, text="-", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 7))
            sub.pack(anchor="w", padx=8, pady=(1, 4))
            self.kpi_cards[k] = (big, sub)

        # 3. Midtrad (5 : 7)
        mid = tk.Frame(self.frame_summary_phase, bg=BG_ROOT)
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 5))
        mid.columnconfigure(0, weight=5, uniform="qmid")
        mid.columnconfigure(1, weight=7, uniform="qmid")
        mid.rowconfigure(0, weight=1)

        # Venstre: Oppsummering + live blokkstørrelser
        left_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            left_card, text="SAMLET OPPSUMMERING & LIVE BLOKKFORDELING",
            bg=BG_PANEL, fg=C_8, font=("Segoe UI", 8, "bold"), anchor="w", padx=9, pady=4,
        ).pack(fill=tk.X)

        self.kv = {
            "cfg": self._build_kv_row(left_card, "Modus / Bit / Min-blokk:", C_YEL),
            "classes": self._build_kv_row(left_card, "Skip / Calm / Aktiv (snitt):", C_CYAN),
            "leaves": self._build_kv_row(left_card, "QT-blader snitt · ΔQT %:", C_32),
            "tree": self._build_kv_row(left_card, "Tre-modus (KEEP/XOR/RAW):", C_16),
            "huff": self._build_kv_row(left_card, "Aktiv Huff (KEEP/Δ/FULL):", C_PURP),
            "speed": self._build_kv_row(left_card, "Kodek-tid (enc / dec · FPS):", C_8),
            "ent": self._build_kv_row(left_card, "L̄/k vs H/k (b/B) · Unike:", FG_TEXT),
            "qual": self._build_kv_row(left_card, "PSNR / MAE / CRC32:", C_16),
        }

        self.canvas_left = tk.Canvas(left_card, bg=BG_ROOT, height=190, highlightthickness=0)
        self.canvas_left.pack(fill=tk.BOTH, expand=True, padx=8, pady=(5, 7))
        self.canvas_left.bind("<Configure>", lambda _e: self._draw_left_canvas())

        # Høyre: Interaktiv Quadtree-spoling
        right_card = tk.Frame(mid, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        rh = tk.Frame(right_card, bg=BG_PANEL)
        rh.pack(fill=tk.X)
        tk.Label(
            rh, text="INTERAKTIV QUADTREE-SPOLING",
            bg=BG_PANEL, fg=C_YEL, font=("Segoe UI", 8, "bold"), padx=9, pady=4,
        ).pack(side=tk.LEFT)

        self.var_right_view = tk.StringVar(value=RIGHT_VIEW_OPTIONS[0])
        cmb_rv = ttk.Combobox(
            rh, textvariable=self.var_right_view, values=RIGHT_VIEW_OPTIONS,
            state="readonly", width=23, style="Dark.TCombobox",
        )
        cmb_rv.pack(side=tk.RIGHT, padx=(4, 8), pady=2)
        cmb_rv.bind("<<ComboboxSelected>>", lambda _e: self._refresh_selected_frame())
        tk.Label(rh, text="Høyre:", bg=BG_PANEL, fg=FG_MUTED, font=("Segoe UI", 8)).pack(side=tk.RIGHT)

        self.var_tint_chg = tk.BooleanVar(value=True)
        tk.Checkbutton(
            rh, text="Farg Δ", variable=self.var_tint_chg, command=self._refresh_selected_frame,
            bg=BG_PANEL, fg=C_YEL, selectcolor=BG_INPUT,
            activebackground=BG_PANEL, activeforeground=C_YEL, font=("Segoe UI", 7),
        ).pack(side=tk.RIGHT, padx=(0, 4))

        self.var_show_grid = tk.BooleanVar(value=True)
        tk.Checkbutton(
            rh, text="QT-rutenett", variable=self.var_show_grid, command=self._refresh_selected_frame,
            bg=BG_PANEL, fg=FG_TEXT, selectcolor=BG_INPUT,
            activebackground=BG_PANEL, activeforeground=FG_TEXT, font=("Segoe UI", 7),
        ).pack(side=tk.RIGHT, padx=(0, 2))

        # Spole-knapper + Topp-rullegardin
        nav = tk.Frame(right_card, bg=BG_CARD)
        nav.pack(fill=tk.X, padx=9, pady=(5, 2))

        self.btn_play = tk.Button(
            nav, text="▶ Spill", command=self._toggle_scrub_play,
            bg="#059669", fg="#ffffff", activebackground="#047857", activeforeground="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=8, pady=2, cursor="hand2",
        )
        self.btn_play.pack(side=tk.LEFT, padx=(0, 4))

        self.var_speed = tk.StringVar(value="1×")
        ttk.Combobox(
            nav, textvariable=self.var_speed, values=SPEED_OPTIONS,
            state="readonly", width=5, style="Dark.TCombobox",
        ).pack(side=tk.LEFT, padx=(0, 5))

        tk.Button(
            nav, text="◀◀", command=lambda: self._jump_spike(-1),
            bg="#4c1d34", fg="#fda4af", relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
            padx=5, pady=2, cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 2))
        tk.Button(
            nav, text="◀", command=lambda: self._select_frame(self._selected_idx - 1),
            bg=BG_PANEL, fg=FG_TEXT, relief=tk.FLAT, font=("Segoe UI", 8),
            padx=5, pady=2, cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 2))
        tk.Button(
            nav, text="▶", command=lambda: self._select_frame(self._selected_idx + 1),
            bg=BG_PANEL, fg=FG_TEXT, relief=tk.FLAT, font=("Segoe UI", 8),
            padx=5, pady=2, cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 2))
        tk.Button(
            nav, text="▶▶", command=lambda: self._jump_spike(1),
            bg="#4c1d34", fg="#fda4af", relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
            padx=5, pady=2, cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        top_dd = tk.Frame(nav, bg=BG_CARD)
        top_dd.pack(side=tk.RIGHT)
        self.top_ev_var = tk.StringVar(value="Ingen endringer")
        self.cmb_top = ttk.Combobox(
            top_dd, textvariable=self.top_ev_var, values=[],
            state="readonly", width=33, style="Dark.TCombobox",
        )
        self.cmb_top.pack(side=tk.RIGHT)
        self.cmb_top.bind("<<ComboboxSelected>>", self._on_top_selected)
        tk.Label(top_dd, text="Topp:", bg=BG_CARD, fg=C_32, font=("Segoe UI", 8, "bold")).pack(
            side=tk.RIGHT, padx=(0, 4)
        )

        # Full-bredde SPOLE-SLIDER!
        scrub_row = tk.Frame(right_card, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1)
        scrub_row.pack(fill=tk.X, padx=9, pady=(2, 2))
        tk.Label(
            scrub_row, text="SPOL:", bg=BG_ROOT, fg=C_YEL, font=("Consolas", 8, "bold"), padx=6
        ).pack(side=tk.LEFT)
        self.var_scrub = tk.IntVar(value=0)
        self.scl_scrub = tk.Scale(
            scrub_row, from_=0, to=87, orient=tk.HORIZONTAL, variable=self.var_scrub,
            command=self._on_scrub_drag, showvalue=False,
            bg=BG_ROOT, fg=FG_TEXT, troughcolor=BG_INPUT, activebackground=C_YEL,
            highlightthickness=0, sliderrelief=tk.FLAT, sliderlength=18,
        )
        self.scl_scrub.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=2)
        self.lbl_scrub_pos = tk.Label(
            scrub_row, text="f#0 / 87 (B#0)", bg=BG_ROOT, fg=C_YEL,
            font=("Consolas", 8, "bold"), width=18, anchor="e", padx=6,
        )
        self.lbl_scrub_pos.pack(side=tk.RIGHT)

        # Klikkbar byte-lane-stripe
        self.lane_frame = tk.Frame(right_card, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1)
        self.lane_frame.pack(fill=tk.X, padx=9, pady=(1, 3))
        self.lbl_lane_hdr = tk.Label(
            self.lane_frame, text="B#0:", bg=BG_ROOT, fg=FG_MUTED,
            font=("Consolas", 7, "bold"), padx=6, pady=3,
        )
        self.lbl_lane_hdr.pack(side=tk.LEFT)
        self.lane_wrap = tk.Frame(self.lane_frame, bg=BG_ROOT)
        self.lane_wrap.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=2)

        # To bilder side om side
        pics = tk.Frame(right_card, bg=BG_CARD)
        pics.pack(expand=True, pady=(2, 1))

        lc = tk.Frame(pics, bg=BG_CARD)
        lc.pack(side=tk.LEFT, padx=(6, 10))
        self.lbl_left_pic_title = tk.Label(
            lc, text="VIDEO + QUADTREE", bg=BG_CARD, fg=C_8, font=("Segoe UI", 8, "bold")
        )
        self.lbl_left_pic_title.pack(pady=(0, 2))
        lb = tk.Frame(lc, bg="#020617", highlightbackground=C_8, highlightthickness=1)
        lb.pack()
        self.lbl_left_img = tk.Label(
            lb, bg="#020617", width=self.width * self.INSPECT_ZOOM, height=self.height * self.INSPECT_ZOOM
        )
        self.lbl_left_img.pack()

        rc = tk.Frame(pics, bg=BG_CARD)
        rc.pack(side=tk.LEFT, padx=(10, 6))
        self.lbl_right_pic_title = tk.Label(
            rc, text="ΔQUADTREE (SPLITT / MERGE)", bg=BG_CARD, fg=C_YEL, font=("Segoe UI", 8, "bold")
        )
        self.lbl_right_pic_title.pack(pady=(0, 2))
        rb = tk.Frame(rc, bg="#020617", highlightbackground=C_YEL, highlightthickness=1)
        rb.pack()
        self.lbl_right_img = tk.Label(
            rb, bg="#020617", width=self.width * self.INSPECT_ZOOM, height=self.height * self.INSPECT_ZOOM
        )
        self.lbl_right_img.pack()

        # Fargeforklaring for ΔQuadtree
        leg = tk.Frame(right_card, bg=BG_CARD)
        leg.pack(fill=tk.X, padx=10, pady=(1, 1))
        for txt, col in [
            ("■ Ny splitt", C_YEL),
            ("■ Eskalert", C_64),
            ("■ Sammenslått", C_INDIGO),
            ("■ Roet ned", C_16),
            ("■ Calm", C_CYAN),
            ("■ Aktiv", C_32),
            ("■ Skip", "#475569"),
        ]:
            tk.Label(leg, text=txt, bg=BG_CARD, fg=col, font=("Consolas", 7, "bold")).pack(
                side=tk.LEFT, padx=(0, 8)
            )

        # Faktastripe nederst
        info = tk.Frame(right_card, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
        info.pack(fill=tk.X, padx=9, pady=(2, 6))
        self.lbl_sel_badge = tk.Label(
            info, text="B#0/f#0", bg="#4c1d34", fg="#fecdd3",
            font=("Consolas", 7, "bold"), padx=6, pady=3,
        )
        self.lbl_sel_badge.pack(side=tk.LEFT)
        self.lbl_sel_facts = tk.Label(
            info, text="-", bg=BG_PANEL, fg=FG_TEXT, font=("Consolas", 7), padx=6, pady=3, anchor="w"
        )
        self.lbl_sel_facts.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 4. Bunnrad: 3 klikkbare highlight-grafer
        bot = tk.Frame(
            self.frame_summary_phase, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, height=245
        )
        bot.pack(fill=tk.X, padx=10, pady=(0, 8))
        bot.pack_propagate(False)

        bh = tk.Frame(bot, bg=BG_CARD)
        bh.pack(fill=tk.X, padx=10, pady=(4, 1))
        tk.Label(
            bh,
            text="TELEMETRI- & QUADTREE-ENDRINGSGRAFER (RØDT = ANOMALI · GULT = VALGT BATCH · KLIKK FOR Å SPOLE)",
            bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        ch_wrap = tk.Frame(bot, bg=BG_CARD)
        ch_wrap.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 6))
        for ci in range(3):
            ch_wrap.columnconfigure(ci, weight=1, uniform="qch")
        ch_wrap.rowconfigure(0, weight=1)

        self.cv_bytes = tk.Canvas(ch_wrap, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2")
        self.cv_bytes.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.cv_qt = tk.Canvas(ch_wrap, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2")
        self.cv_qt.grid(row=0, column=1, sticky="nsew", padx=4)
        self.cv_ratio = tk.Canvas(ch_wrap, bg=BG_ROOT, highlightbackground=BORDER, highlightthickness=1, cursor="hand2")
        self.cv_ratio.grid(row=0, column=2, sticky="nsew", padx=(4, 0))

        for cv, key in [(self.cv_bytes, "bytes"), (self.cv_qt, "qt"), (self.cv_ratio, "ratio")]:
            cv.bind("<Configure>", lambda _e: self._draw_bottom_charts())
            cv.bind("<Button-1>", lambda e, k=key: self._on_chart_click(e.x, k))

        self.root.bind("<Left>", lambda _e: self._select_frame(self._selected_idx - 1) if self._gui_report and not self._running else None)
        self.root.bind("<Right>", lambda _e: self._select_frame(self._selected_idx + 1) if self._gui_report and not self._running else None)
        self.root.bind("<space>", self._on_space_key)

    # =====================================================================
    # Spole-avspilling (Play / Pause / Drag)
    # =====================================================================
    def _on_space_key(self, event: tk.Event) -> None:
        if self._gui_report is None or self._running:
            return
        wcls = event.widget.winfo_class() if event.widget else ""
        if wcls in ("Spinbox", "Entry", "TCombobox"):
            return
        self._toggle_scrub_play()

    def _stop_scrub_play(self) -> None:
        self._scrub_playing = False
        if self._scrub_job is not None:
            try:
                self.root.after_cancel(self._scrub_job)
            except tk.TclError:
                pass
            self._scrub_job = None
        if hasattr(self, "btn_play") and self.btn_play.winfo_exists():
            self.btn_play.configure(text="▶ Spill", bg="#059669")

    def _toggle_scrub_play(self) -> None:
        if self._gui_report is None or self._gui_report.frame_count <= 1:
            return
        if self._scrub_playing:
            self._stop_scrub_play()
        else:
            self._scrub_playing = True
            self.btn_play.configure(text="⏸ Pause", bg="#b45309")
            self._scrub_tick()

    def _scrub_tick(self) -> None:
        if not self._scrub_playing or self.closing or self._gui_report is None:
            return
        nxt = (self._selected_idx + 1) % self._gui_report.frame_count
        self._select_frame(nxt)
        spd = SPEED_MAP.get(self.var_speed.get(), 1.0)
        delay_ms = max(25, int(round(1000.0 / (self.target_fps * spd))))
        self._scrub_job = self.root.after(delay_ms, self._scrub_tick)

    def _on_scrub_drag(self, val: str) -> None:
        if self._updating_scale or self._gui_report is None:
            return
        self._select_frame(int(float(val)))

    # =====================================================================
    # Kildevalg & Fase 1 TCP-kjøring
    # =====================================================================
    def _choose_video_file(self) -> None:
        init_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "videos")
        p = filedialog.askopenfilename(
            title="Velg videofil (.dhclip / .mp4 / .gif)",
            initialdir=init_dir if os.path.isdir(init_dir) else None,
            filetypes=[("Video / Naturklipp", "*.dhclip *.mp4 *.avi *.mkv *.mov *.gif *.webm"), ("Alle", "*.*")],
        )
        if p:
            self.video_path = p
            self.preset_var.set(f"Fil: {os.path.basename(p)}")

    def _sync_controls(self) -> bool:
        try:
            self.num_frames = max(1, int(self.var_num_frames.get()))
            self.calm_thresh = max(1, min(32, int(self.var_calm.get())))
        except (ValueError, tk.TclError):
            messagebox.showerror("Ugyldig verdi", "Kontroller antall bilder og Calm-terskel.")
            return False
        self.bit_width = BIT_LBL_TO_INT.get(self.var_bit_lbl.get(), 16)
        self.qt_mode = QT_LBL_TO_KEY.get(self.var_qt_lbl.get(), "dual")
        self.min_block = MIN_BLK_LBL_TO_INT.get(self.var_mb_lbl.get(), 4)
        self.tol = TOL_LBL_TO_INT.get(self.var_tol_lbl.get(), 0)
        self.escape_singletons = bool(self.var_escape.get())
        self.channels = 1 if self.var_gray.get() else 3
        self.stability = float(self.var_stab.get())
        if not self.video_path:
            self.preset = self._preset_rev.get(self.preset_var.get(), DEFAULT_PRESET)
        return True

    def _open_source(self) -> Tuple[VideoSource, str, str, int]:
        if self.video_path:
            src: VideoSource = FileVideoSource(self.video_path, self.width, self.height, self.channels)
            return src, f"Fil: {os.path.basename(self.video_path)}", "custom_file", (
                self.num_frames if self.num_frames > 0 else src.suggested_frame_count(88)
            )
        src = create_preset_source(self.preset, self.width, self.height, self.channels)
        return src, SCENE_PRESETS[self.preset], self.preset, (
            self.num_frames if self.num_frames > 0 else src.suggested_frame_count(88)
        )

    def _rerun(self) -> None:
        if self._running:
            return
        self._stop_scrub_play()
        if self._sync_controls():
            self._start_video_run()

    def _start_video_run(self, pace_playback: bool = True) -> None:
        self._stop_scrub_play()
        try:
            source, source_name, preset_key, total_frames = self._open_source()
        except Exception as exc:
            messagebox.showerror("Kunne ikke åpne video", str(exc))
            return

        while not self._video_queue.empty():
            try:
                self._video_queue.get_nowait()
            except queue.Empty:
                break

        self._done_report = None
        self._run_error = None
        self._cancel_run = False
        self._running = True

        bw = self.bit_width
        k = bw // 8
        tot_b = (total_frames + k - 1) // k
        qt_lbl = QT_MODE_LABELS[self.qt_mode]
        tol_lbl = "100% tapsfri" if self.tol == 0 else f"tol=±{self.tol}"
        self.lbl_play_header.configure(text=source_name)
        self.lbl_play_sub.configure(
            text=f"{bw}-bit (k={k} · {tot_b} batches) · {qt_lbl} · min {self.min_block}×{self.min_block} · {tol_lbl}",
            fg=BIT_COLORS.get(bw, C_16),
        )
        self.pb_video.configure(maximum=total_frames, value=0)
        self.lbl_play_progress.configure(text=f"Bilde 0 / {total_frames} (Batch 0 / {tot_b})")

        self.frame_summary_phase.pack_forget()
        self.frame_video_phase.pack(fill=tk.BOTH, expand=True)
        self.root.title(f"Quadtree + Batch-DCH ({bw}-bit, {self.qt_mode}) — Strømmer...")

        qt_mode = self.qt_mode
        min_b = self.min_block
        calm_t = self.calm_thresh
        tol = self.tol
        stab = self.stability
        tdiff = self.temporal_diff
        esc = self.escape_singletons
        vpath = self.video_path
        tfps = self.target_fps

        def _worker() -> None:
            sess = QuadBatchStreamSession(
                bit_width=bw, qt_mode=qt_mode, min_block=min_b,
                calm_thresh=calm_t, tol=tol, stability=stab,
                temporal_diff=tdiff, escape_singletons=esc,
            )
            batches: List[QuadBatchTelemetry] = []
            srv_f: List[bytes] = []
            cli_f: List[bytes] = []
            grids: List[QuadtreeGrid] = []
            port = sess.port
            t0_all = time.perf_counter()
            fbudget = (1.0 / tfps) if pace_playback else 0.0
            try:
                source.reset()
                sent = 0
                bi = 0
                prev_g: Optional[QuadtreeGrid] = None
                while sent < total_frames and not self.closing and not self._cancel_run:
                    tb0 = time.perf_counter()
                    csz = min(k, total_frames - sent)
                    chunk = [source.next_frame()[0] for _ in range(csz)]
                    tel, recon, gr = sess.process_batch(chunk, source.width, source.height, source.channels)
                    batches.append(tel)
                    srv_f.extend(chunk)
                    cli_f.extend(recon)
                    grids.append(gr)
                    bi += 1
                    pwait = max(0.0, (fbudget * csz - (time.perf_counter() - tb0)) / max(1, csz))
                    for j in range(csz):
                        if self.closing or self._cancel_run:
                            break
                        sent += 1
                        item = (sent, total_frames, bi, tot_b, chunk[j], recon[j], gr, prev_g, source.width, source.height, source.channels)
                        while True:
                            try:
                                self._video_queue.put_nowait(item)
                                break
                            except queue.Full:
                                try:
                                    self._video_queue.get_nowait()
                                except queue.Empty:
                                    break
                        if pwait > 0.001:
                            time.sleep(pwait)
                    prev_g = gr

                wall_ms = (time.perf_counter() - t0_all) * 1000.0
                if not self.closing and batches:
                    self._done_report = _build_gui_report(
                        batches=batches, server_frames=srv_f, client_frames=cli_f, grids=grids,
                        wall_ms=wall_ms, source_name=source_name, preset_key=preset_key,
                        video_path=vpath, width=source.width, height=source.height,
                        channels=source.channels, bit_width=bw, qt_mode=qt_mode,
                        min_block=min_b, calm_thresh=calm_t, tol=tol,
                        temporal_diff=tdiff, escape_singletons=esc, stability=stab, tcp_port=port,
                    )
            except Exception as exc:
                self._run_error = f"{type(exc).__name__}: {exc}"
            finally:
                sess.close()
                self._running = False

        threading.Thread(target=_worker, name="QuadDCHRunner", daemon=True).start()

    def _poll_playback(self) -> None:
        if self.closing:
            return
        if self._run_error:
            err = self._run_error
            self._run_error = None
            messagebox.showerror("Feil under strømming", err)

        latest = None
        while True:
            try:
                latest = self._video_queue.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            df, tf, db, tb, sb, cb, gr, pg, w, h, ch = latest
            sppm = frames_to_ppm(sb, w, h, ch)
            self._srv_photo = tk.PhotoImage(data=sppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            if self.var_live_qt.get() and self.qt_mode != "flat":
                cppm = render_frame_with_qt_overlay_ppm(cb, w, h, ch, gr, pg, zoom=self.PLAY_ZOOM, show_grid=True, tint_changes=True)
                self._cli_photo = tk.PhotoImage(data=cppm)
            else:
                cppm = frames_to_ppm(cb, w, h, ch)
                self._cli_photo = tk.PhotoImage(data=cppm).zoom(self.PLAY_ZOOM, self.PLAY_ZOOM)
            self.lbl_play_srv.configure(image=self._srv_photo)
            self.lbl_play_cli.configure(image=self._cli_photo)
            self.pb_video.configure(value=df)
            self.lbl_play_progress.configure(text=f"Bilde {df} / {tf}  (Batch {db} / {tb} · {self.bit_width}-bit)")

        if self._done_report is not None:
            g = self._done_report
            self._done_report = None
            self._show_summary_phase(g)

        self.root.after(20, self._poll_playback)

    # =====================================================================
    # Fase 2: Oppsummering & Spoling
    # =====================================================================
    def _show_summary_phase(self, g: QuadGuiRunReport) -> None:
        self._gui_report = g
        self._spike_batch_set = set(g.spike_batch_indices)
        self._spike_event_map = {e.batch_idx: e for e in g.spike_events}

        rep = g.report
        self.frame_video_phase.pack_forget()
        self.frame_summary_phase.pack(fill=tk.BOTH, expand=True)
        self.root.title(
            f"Quadtree + Batch-DCH ({rep.bit_width}-bit, {rep.qt_mode_name}, {rep.min_block}×{rep.min_block}) — Spolingsstudio"
        )
        self.scl_scrub.configure(from_=0, to=max(0, g.frame_count - 1))
        self._populate_summary(g)

        nz = [e for e in g.spike_events if e.batch_idx > 0]
        start_f = max(nz, key=lambda e: (e.severity, e.structural_change_pct)).frame_start if nz else 0
        self._select_frame(start_f)
        self.root.after(40, lambda: (self._draw_left_canvas(), self._draw_bottom_charts()))

    def _populate_summary(self, g: QuadGuiRunReport) -> None:
        rep = g.report
        crc_ok = rep.crc_failures == 0
        qtag = "100% TAPSFRI" if rep.exact_lossless_all else f"PSNR {rep.avg_psnr_db:.1f} dB"
        self.lbl_sum_badge.configure(
            text=(
                f"{rep.bit_width}b (k={rep.frames_per_batch}) · {rep.qt_mode_name.upper()} · "
                f"{rep.total_frames}f / {rep.batch_count}b · TCP :{g.tcp_port} · "
                f"{qtag if crc_ok else f'{rep.crc_failures} CRC-FEIL'}"
            ),
            bg="#064e3b" if crc_ok else "#7f1d1d",
            fg="#6ee7b7" if crc_ok else "#fca5a5",
        )

        saved_pct = (1.0 - rep.total_wire_bytes / max(1, rep.total_raw_bytes)) * 100.0
        self.kpi_cards["ratio"][0].configure(text=f"{rep.compression_ratio:.2f}×")
        self.kpi_cards["ratio"][1].configure(text=f"data+tre: {rep.payload_only_ratio:.2f}× · {saved_pct:+.1f}%")

        self.kpi_cards["wire"][0].configure(text=_fmt_bytes(rep.total_wire_bytes))
        self.kpi_cards["wire"][1].configure(text=f"fra {_fmt_bytes(rep.total_raw_bytes)} · {rep.total_wire_bpb:.3f} b/B")

        self.kpi_cards["skip"][0].configure(text=f"{rep.avg_skip_pct:.1f}% skip")
        self.kpi_cards["skip"][1].configure(text=f"calm {rep.avg_calm_pct:.1f}% · aktiv {rep.avg_active_pct:.1f}%")

        ov_b = rep.total_tree_bytes + rep.total_table_bytes
        self.kpi_cards["overhead"][0].configure(text=_fmt_bytes(ov_b))
        self.kpi_cards["overhead"][1].configure(text=f"tre {rep.tree_share_pct:.1f}% · tabell {rep.table_share_pct:.1f}%")

        self.kpi_cards["qtchg"][0].configure(text=f"{len(g.spike_events)} spikes")
        self.kpi_cards["qtchg"][1].configure(text=f"snitt ΔQT {rep.avg_structural_change_pct:.1f}% · {rep.avg_leaves:.0f} blader")

        self.kpi_cards["crc"][0].configure(
            text="TAPSFRI" if (crc_ok and rep.exact_lossless_all) else (f"{rep.avg_psnr_db:.1f} dB" if crc_ok else "FEIL!"),
            fg=C_16 if crc_ok else C_64,
        )
        self.kpi_cards["crc"][1].configure(
            text=f"CRC {rep.batch_count - rep.crc_failures}/{rep.batch_count} OK · MAE {rep.avg_mae:.3f}"
        )

        # Venstre KV
        esc_s = "Esc" if rep.escape_singletons else "Ren"
        self.kv["cfg"].configure(
            text=f"{rep.qt_mode_name} ({esc_s}) · {rep.bit_width}b · {rep.min_block}×{rep.min_block} · tol={rep.tol}",
            fg=BIT_COLORS.get(rep.bit_width, C_YEL),
        )
        self.kv["classes"].configure(text=f"{rep.avg_skip_pct:.1f}% / {rep.avg_calm_pct:.1f}% / {rep.avg_active_pct:.1f}%")
        self.kv["leaves"].configure(text=f"{rep.avg_leaves:.1f} blader · {rep.avg_structural_change_pct:.1f}% ΔQT")
        tm = rep.tree_mode_counts
        self.kv["tree"].configure(
            text=f"{tm.get(TREE_SER_KEEP,0)} / {tm.get(TREE_SER_XOR_RLE,0)} / {tm.get(TREE_SER_RAW,0)} ({_fmt_bytes(rep.total_tree_bytes)})"
        )
        am = rep.act_mode_counts
        self.kv["huff"].configure(
            text=f"{am.get(MODE_KEEP_PREV,0)} / {am.get(MODE_DELTA_UPDATE,0)} / {am.get(MODE_FULL_TABLE,0)} ({_fmt_bytes(rep.total_table_bytes)})"
        )
        cs = max(1e-6, (rep.total_encode_ms + rep.total_decode_ms) / 1000.0)
        self.kv["speed"].configure(
            text=f"{rep.total_encode_ms:.0f}ms / {rep.total_decode_ms:.0f}ms · {rep.total_frames/cs:.1f} FPS"
        )
        self.kv["ent"].configure(
            text=f"{rep.avg_code_len_bpb:.3f} vs {rep.avg_entropy_bpb:.3f} · U={rep.avg_unique_symbols:.0f}"
        )
        psnr_txt = "∞ dB" if rep.exact_lossless_all else f"{rep.avg_psnr_db:.2f} dB"
        self.kv["qual"].configure(text=f"{psnr_txt} · MAE={rep.avg_mae:.3f} · {rep.crc_failures} feil")

        # Topp-rullegardin
        self._top_event_lookup.clear()
        self._batch_to_top_label.clear()
        ranked = sorted(g.spike_events, key=lambda e: (e.severity, e.structural_change_pct), reverse=True)
        lbls = []
        for e in ranked:
            tag = f"B#{e.batch_idx:02d}[f{e.frame_start}..{e.frame_end}]" if rep.frames_per_batch > 1 else f"f#{e.frame_start:02d}"
            l = f"{tag} · ΔQT {e.structural_change_pct:.0f}% · {e.reason}"
            lbls.append(l)
            self._top_event_lookup[l] = e.frame_start
            self._batch_to_top_label[e.batch_idx] = l
        self.cmb_top.configure(values=lbls)
        if not lbls:
            self.top_ev_var.set("Ingen store endringer")

    def _on_top_selected(self, _e: object = None) -> None:
        idx = self._top_event_lookup.get(self.top_ev_var.get())
        if idx is not None:
            self._select_frame(idx)

    def _jump_spike(self, direction: int) -> None:
        if not self._gui_report or not self._gui_report.spike_batch_indices:
            return
        cur_b = self._gui_report.frame_to_batch[self._selected_idx]
        hls = self._gui_report.spike_batch_indices
        if direction > 0:
            nxt = [i for i in hls if i > cur_b]
            tb = nxt[0] if nxt else hls[0]
        else:
            prv = [i for i in hls if i < cur_b]
            tb = prv[-1] if prv else hls[-1]
        self._select_frame(self._gui_report.report.batches[tb].frame_start)

    def _select_frame(self, idx: int) -> None:
        if not self._gui_report or self._gui_report.frame_count == 0:
            return
        idx = max(0, min(self._gui_report.frame_count - 1, idx))
        self._selected_idx = idx
        self._updating_scale = True
        self.var_scrub.set(idx)
        self._updating_scale = False
        self._refresh_selected_frame()
        self._draw_left_canvas()
        self._draw_bottom_charts()

    def _rebuild_lanes(self, b: QuadBatchTelemetry, active_lane: int) -> None:
        for w in self.lane_wrap.winfo_children():
            w.destroy()
        self._lane_buttons.clear()
        k = b.bit_width // 8
        tail = " (DEL)" if b.actual_frames < k else ""
        self.lbl_lane_hdr.configure(text=f"B#{b.batch_id} [f{b.frame_start}..{b.frame_end}]{tail}:")
        show_bits = k <= 4
        for j in range(k):
            lo, hi = 8 * j, 8 * j + 7
            if j >= b.actual_frames:
                tk.Label(
                    self.lane_wrap,
                    text=f"0x00 [{hi}:{lo}]" if show_bits else f"F{j}:0x00",
                    bg=BG_PANEL, fg=FG_MUTED, font=("Consolas", 7), padx=4, pady=1,
                    highlightbackground=BORDER, highlightthickness=1,
                ).pack(side=tk.LEFT, padx=1)
            else:
                fi = b.frame_start + j
                col = LANE_COLORS[j % len(LANE_COLORS)]
                sel = j == active_lane
                btn = tk.Button(
                    self.lane_wrap,
                    text=f"F{j}=#{fi} [{hi}:{lo}]" if show_bits else f"F{j}:#{fi}",
                    command=lambda x=fi: self._select_frame(x),
                    bg=col if sel else BG_PANEL,
                    fg="#06101f" if sel else col,
                    activebackground=col, activeforeground="#06101f",
                    relief=tk.FLAT, font=("Consolas", 7, "bold" if sel else "normal"),
                    padx=4, pady=1, cursor="hand2",
                    highlightbackground=C_YEL if sel else col, highlightthickness=2 if sel else 1,
                )
                btn.pack(side=tk.LEFT, padx=1)
                self._lane_buttons.append(btn)

    def _refresh_selected_frame(self) -> None:
        if not self._gui_report or self._gui_report.frame_count == 0:
            return
        g = self._gui_report
        idx = self._selected_idx
        bi = g.frame_to_batch[idx]
        lane = g.frame_to_lane[idx]
        b = g.report.batches[bi]
        gr = g.grids[bi]
        prev_gr = g.grids[bi - 1] if bi > 0 else None
        sb = g.server_frames[idx]
        cb = g.client_frames[idx]
        prev_sb = g.server_frames[idx - 1] if idx > 0 else None

        self.lbl_scrub_pos.configure(text=f"f#{idx} / {g.frame_count - 1} (B#{bi})")
        if bi in self._batch_to_top_label:
            self.top_ev_var.set(self._batch_to_top_label[bi])
        elif self._top_event_lookup:
            self.top_ev_var.set(f"Velg endring ({len(self._top_event_lookup)} stk)")

        self._rebuild_lanes(b, lane)

        # Venstre: Video + valgfritt QT-overlay
        lppm = render_frame_with_qt_overlay_ppm(
            sb, b.width, b.height, b.channels, gr, prev_gr,
            zoom=self.INSPECT_ZOOM,
            show_grid=bool(self.var_show_grid.get()) and g.report.qt_mode_name != "flat",
            tint_changes=bool(self.var_tint_chg.get()),
        )
        self._sum_left_photo = tk.PhotoImage(data=lppm)
        self.lbl_left_pic_title.configure(
            text=f"SERVER f#{idx} (lane F{lane} [{8*lane+7}:{8*lane}]) + QT"
        )
        self.lbl_left_img.configure(image=self._sum_left_photo)

        # Høyre: valgt inspeksjonskart
        rv = self.var_right_view.get()
        if rv.startswith("ΔQuadtree"):
            rppm = render_qt_change_map_ppm(sb, b.width, b.height, b.channels, gr, prev_gr, zoom=self.INSPECT_ZOOM)
            self._sum_right_photo = tk.PhotoImage(data=rppm)
            self.lbl_right_pic_title.configure(
                text=f"ΔQUADTREE (B#{max(0, bi-1)} → B#{bi} · {b.qt_stats.structural_change_pct:.1f}% endret)",
                fg=C_YEL,
            )
        elif rv.startswith("Dybdekart"):
            rppm = render_qt_depth_map_ppm(b.width, b.height, gr, zoom=self.INSPECT_ZOOM)
            self._sum_right_photo = tk.PhotoImage(data=rppm)
            self.lbl_right_pic_title.configure(
                text=f"DYBDEKART (32=mørk · 16=blå · 8=grønn · 4=gul · 2=rød)",
                fg=C_CYAN,
            )
        elif rv.startswith("Piksel-diff"):
            rppm = frames_diff_to_ppm(sb, prev_sb, b.width, b.height, b.channels)
            self._sum_right_photo = tk.PhotoImage(data=rppm).zoom(self.INSPECT_ZOOM, self.INSPECT_ZOOM)
            self.lbl_right_pic_title.configure(
                text=f"PIKSEL-ENDRING (ΔF f#{max(0, idx-1)} → f#{idx})", fg=C_64
            )
        else:
            rppm = frames_to_ppm(cb, b.width, b.height, b.channels)
            self._sum_right_photo = tk.PhotoImage(data=rppm).zoom(self.INSPECT_ZOOM, self.INSPECT_ZOOM)
            self.lbl_right_pic_title.configure(
                text="KLIENT DEKODET · CRC32 OK" if b.crc_ok else "KLIENT CRC32 FEIL!",
                fg=C_16 if b.crc_ok else C_64,
            )
        self.lbl_right_img.configure(image=self._sum_right_photo)

        # Faktastripe
        st = b.qt_stats
        ev = self._spike_event_map.get(bi)
        if ev is not None:
            self.lbl_sel_badge.configure(text=f"★ B#{bi}/f#{idx} · {ev.reason[:22]}", bg="#7f1d3a", fg="#fecdd3")
        else:
            self.lbl_sel_badge.configure(text=f"B#{bi}/f#{idx} · {st.leaf_count} blader", bg=BG_INPUT, fg=C_CYAN)
        sp_pct = 100.0 * st.split_delta_px / max(1, st.total_pixels)
        mg_pct = 100.0 * st.merge_delta_px / max(1, st.total_pixels)
        wpf = b.total_wire_bytes / max(1, b.actual_frames)
        self.lbl_sel_facts.configure(
            text=(
                f"Skip:{st.skip_pct:.0f}% Calm:{st.calm_pct:.0f}% | "
                f"Splitt:{sp_pct:.1f}% Merge:{mg_pct:.1f}% | "
                f"Tre:{b.tree_bytes}B Tbl:{_fmt_bytes(b.total_table_bytes)} | "
                f"{_fmt_bytes(wpf)}/f ({b.compression_ratio:.2f}×)"
            )
        )

    def _on_chart_click(self, x: float, key: str) -> None:
        if not self._gui_report or self._gui_report.frame_count <= 1:
            return
        x0, x1 = self._chart_bounds.get(key, (50.0, 260.0))
        if x1 <= x0:
            return
        frac = max(0.0, min(1.0, (x - x0) / (x1 - x0)))
        if key == "qt":
            nb = self._gui_report.report.batch_count
            bi = min(nb - 1, max(0, int(frac * nb)))
            self._select_frame(self._gui_report.report.batches[bi].frame_start)
        else:
            self._select_frame(int(round(frac * (self._gui_report.frame_count - 1))))

    # =====================================================================
    # Venstre canvas: Wire-fordeling + LIVE blokkstørrelser for aktiv batch
    # =====================================================================
    def _draw_left_canvas(self) -> None:
        if not self._gui_report:
            return
        c = self.canvas_left
        c.delete("all")
        w = max(220, c.winfo_width())
        h = max(160, c.winfo_height())
        rep = self._gui_report.report
        bi = self._gui_report.frame_to_batch[self._selected_idx]
        cur_b = rep.batches[bi]
        pad_l, pad_r = 9, 9
        bw = max(60, w - pad_l - pad_r)

        # Øvre halvdel: Total wire-fordeling
        top_rows = [
            ("Rå ukomprimert", rep.total_raw_bytes, rep.total_raw_bytes, "#64748b"),
            (f"Total TCP ({rep.bit_width}b {rep.qt_mode_name})", rep.total_wire_bytes, rep.total_raw_bytes, BIT_COLORS.get(rep.bit_width, C_8)),
            ("Bildedata (Huffman)", rep.total_data_bytes, rep.total_wire_bytes, C_16),
            ("Huffman kodebok/Δ", rep.total_table_bytes, rep.total_wire_bytes, C_32),
            ("Quadtree-tre (Δ-kodet)", rep.total_tree_bytes, rep.total_wire_bytes, C_CYAN),
        ]
        y = 5
        step = max(20, min(25, (h * 56 // 100) // len(top_rows)))
        for lbl, val, denom, col in top_rows:
            pct = 100.0 * val / max(1, denom)
            c.create_text(pad_l, y + 3, text=lbl, fill=FG_TEXT, font=("Segoe UI", 7), anchor="w")
            c.create_text(w - pad_r, y + 3, text=f"{_fmt_bytes(val)} ({pct:.1f}%)", fill=col, font=("Consolas", 7, "bold"), anchor="e")
            c.create_rectangle(pad_l, y + 11, pad_l + bw, y + 18, fill=BG_PANEL, outline=BORDER)
            fw = max(2, int(bw * min(1.0, val / max(1, denom)))) if val > 0 else 0
            if fw > 0:
                c.create_rectangle(pad_l, y + 11, pad_l + fw, y + 18, fill=col, outline="")
            y += step

        # Nedre halvdel: LIVE blokkstørrelse-histogram for valgt batch!
        y_sep = y + 6
        c.create_line(pad_l, y_sep, w - pad_r, y_sep, fill=BORDER)
        c.create_text(
            pad_l, y_sep + 9,
            text=f"LIVE BLADSTØRRELSE — Batch #{cur_b.batch_id} ({cur_b.qt_stats.leaf_count} blader)",
            fill=C_YEL, font=("Segoe UI", 7, "bold"), anchor="w",
        )
        sizes = [32, 16, 8, 4, 2]
        scols = {32: "#3b82f6", 16: "#0284c7", 8: C_16, 4: C_32, 2: C_64}
        counts = [cur_b.qt_stats.leaves_by_size.get(s, 0) for s in sizes]
        max_c = max(1, max(counts))
        gy0 = y_sep + 22
        gy1 = h - 18
        gh = max(24, gy1 - gy0)
        slot = bw / len(sizes)
        for i, (sz, cnt) in enumerate(zip(sizes, counts)):
            cx = pad_l + (i + 0.5) * slot
            barw = max(14, slot * 0.58)
            bh = (cnt / max_c) * gh
            c.create_rectangle(cx - barw / 2, gy1 - bh, cx + barw / 2, gy1, fill=scols[sz], outline="")
            c.create_text(cx, gy1 - bh - 6, text=str(cnt), fill=FG_TEXT, font=("Consolas", 7, "bold"))
            c.create_text(cx, gy1 + 9, text=f"{sz}×{sz}", fill=FG_MUTED, font=("Consolas", 7))

    # =====================================================================
    # 3 klikkbare bunngrafer
    # =====================================================================
    def _draw_bands(self, c: tk.Canvas, g: QuadGuiRunReport, pl: float, pw: float, pt: float, ph: float) -> None:
        nf = max(1, g.frame_count)
        for bi in g.spike_batch_indices:
            b = g.report.batches[bi]
            x0 = pl + (b.frame_start / nf) * pw
            x1 = pl + ((b.frame_end + 1) / nf) * pw
            if x1 - x0 < 3.0:
                m = 0.5 * (x0 + x1)
                x0, x1 = max(pl, m - 1.8), min(pl + pw, m + 1.8)
            c.create_rectangle(x0, pt, x1, pt + ph, fill=BG_SPIKE, outline="")
            c.create_rectangle(x0, pt, x1, pt + 3, fill=C_64, outline="")
        sb = g.report.batches[g.frame_to_batch[self._selected_idx]]
        if sb.actual_frames > 1:
            bx0 = pl + (sb.frame_start / nf) * pw
            bx1 = pl + ((sb.frame_end + 1) / nf) * pw
            c.create_rectangle(bx0, pt, bx1, pt + ph, fill=BG_BATCH, outline="")
            c.create_rectangle(bx0, pt, bx1, pt + 3, fill=C_YEL, outline="")

    def _draw_bottom_charts(self) -> None:
        if not self._gui_report or not self._gui_report.report.batches:
            return
        g = self._gui_report
        rep = g.report
        nf = max(1, g.frame_count)
        sel_b = g.frame_to_batch[self._selected_idx]

        # 1. Wire per bilde
        c = self.cv_bytes
        c.delete("all")
        w, h = max(220, c.winfo_width()), max(120, c.winfo_height())
        pl, pr, pt, pb = 54, 12, 22, 20
        pw, ph = max(50, w - pl - pr), max(35, h - pt - pb)
        self._chart_bounds["bytes"] = (float(pl), float(pl + pw))
        self._draw_bands(c, g, pl, pw, pt, ph)
        c.create_text(pl, 10, text=f"1. Wire per bilde (trapp = {rep.frames_per_batch}-bilders batch)",
                      fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
        raw_pf = rep.width * rep.height * rep.channels
        wpf = [b.total_wire_bytes / max(1, b.actual_frames) for b in rep.batches]
        dpf = [b.total_data_bytes / max(1, b.actual_frames) for b in rep.batches]
        max_v = max(raw_pf, max(wpf)) * 1.08
        for f in (0.0, 0.5, 1.0):
            y = pt + ph - int(f * ph)
            c.create_line(pl, y, pl + pw, y, fill="#1e293b")
            c.create_text(pl - 4, y, text=_fmt_bytes(max_v * f), fill=FG_MUTED, font=("Consolas", 7), anchor="e")
        yr = pt + ph - (raw_pf / max_v) * ph
        c.create_line(pl, yr, pl + pw, yr, fill="#64748b", dash=(4, 3))
        pw_pts, pd_pts = [], []
        for b, wv, dv in zip(rep.batches, wpf, dpf):
            x0 = pl + (b.frame_start / nf) * pw
            x1 = pl + ((b.frame_end + 1) / nf) * pw
            yw = pt + ph - (wv / max_v) * ph
            yd = pt + ph - (dv / max_v) * ph
            pw_pts.extend((x0, yw, x1, yw))
            pd_pts.extend((x0, yd, x1, yd))
        if len(pw_pts) >= 4:
            c.create_polygon(pl, pt + ph, *pw_pts, pw_pts[-2], pt + ph, fill="#0c4a6e", outline="")
            c.create_line(*pd_pts, fill=C_16, width=1.1, dash=(2, 2))
            c.create_line(*pw_pts, fill=BIT_COLORS.get(rep.bit_width, C_8), width=1.9)
        sx = pl + ((self._selected_idx + 0.5) / nf) * pw
        c.create_line(sx, pt, sx, pt + ph, fill=C_YEL, width=1.6, dash=(3, 2))
        c.create_text(pl, h - 8, text="--- Rå  ·· Data  ─ Total TCP", fill=C_8, font=("Consolas", 7), anchor="w")
        c.create_text(w - pr, h - 8, text=f"f#{self._selected_idx}: {_fmt_bytes(wpf[sel_b])}/f",
                      fill=C_YEL, font=("Consolas", 7, "bold"), anchor="e")

        # 2. Quadtree SKIP % & ΔQuadtree (Splitt / Merge) per batch
        c = self.cv_qt
        c.delete("all")
        w, h = max(220, c.winfo_width()), max(120, c.winfo_height())
        pl, pr, pt, pb = 42, 12, 22, 20
        pw, ph = max(50, w - pl - pr), max(35, h - pt - pb)
        self._chart_bounds["qt"] = (float(pl), float(pl + pw))
        nb = len(rep.batches)
        step = pw / max(1, nb)
        for bi in g.spike_batch_indices:
            c.create_rectangle(pl + bi * step, pt, pl + (bi + 1) * step, pt + ph, fill=BG_SPIKE, outline="")
            c.create_rectangle(pl + bi * step, pt, pl + (bi + 1) * step, pt + 3, fill=C_64, outline="")
        c.create_text(pl, 10, text="2. Quadtree-endringer: Skip % · Splitt % · Merge %",
                      fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
        for f in (0.0, 0.5, 1.0):
            y = pt + ph - int(f * ph)
            c.create_line(pl, y, pl + pw, y, fill="#1e293b")
            c.create_text(pl - 4, y, text=f"{int(100*f)}%", fill=FG_MUTED, font=("Consolas", 7), anchor="e")
        bw_bar = max(1.6, step - 0.8)
        skip_pts = []
        for i, b in enumerate(rep.batches):
            st = b.qt_stats
            sp = 100.0 * st.split_delta_px / max(1, st.total_pixels)
            mg = 100.0 * st.merge_delta_px / max(1, st.total_pixels)
            x0 = pl + i * step
            h_sp = (min(100.0, sp) / 100.0) * ph
            h_mg = (min(100.0, sp + mg) / 100.0) * ph
            if h_mg > h_sp:
                c.create_rectangle(x0, pt + ph - h_mg, x0 + bw_bar, pt + ph - h_sp, fill=C_INDIGO, outline="")
            if h_sp > 0:
                c.create_rectangle(x0, pt + ph - h_sp, x0 + bw_bar, pt + ph, fill=C_YEL, outline="")
            skip_pts.extend((x0 + bw_bar * 0.5, pt + ph - (st.skip_pct / 100.0) * ph))
        if nb >= 2:
            c.create_line(*skip_pts, fill=C_16, width=1.8)
        sx = pl + (sel_b + 0.5) * step
        c.create_line(sx, pt, sx, pt + ph, fill=C_YEL, width=1.6, dash=(3, 2))
        cst = rep.batches[sel_b].qt_stats
        c.create_text(pl, h - 8, text="─ Skip%  ■ Splitt%  ■ Merge%", fill=C_16, font=("Consolas", 7), anchor="w")
        c.create_text(w - pr, h - 8, text=f"B#{sel_b}: Skip {cst.skip_pct:.0f}% · Δ {cst.structural_change_pct:.0f}%",
                      fill=C_YEL, font=("Consolas", 7, "bold"), anchor="e")

        # 3. Kompresjonsrate (×) & Antall QT-blader
        c = self.cv_ratio
        c.delete("all")
        w, h = max(220, c.winfo_width()), max(120, c.winfo_height())
        pl, pr, pt, pb = 46, 36, 22, 20
        pw, ph = max(50, w - pl - pr), max(35, h - pt - pb)
        self._chart_bounds["ratio"] = (float(pl), float(pl + pw))
        self._draw_bands(c, g, pl, pw, pt, ph)
        c.create_text(pl, 10, text="3. Kompresjonsrate (×) & Antall QT-blader",
                      fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
        max_r = max(2.0, max(b.compression_ratio for b in rep.batches) * 1.15)
        max_l = max(12, int(max(b.qt_stats.leaf_count for b in rep.batches) * 1.12))
        for f in (0.0, 0.5, 1.0):
            y = pt + ph - int(f * ph)
            c.create_line(pl, y, pl + pw, y, fill="#1e293b")
            c.create_text(pl - 4, y, text=f"{max_r * f:.1f}×", fill=C_16, font=("Consolas", 7), anchor="e")
        c.create_text(pl + pw + 4, pt + 4, text=f"{max_l}L", fill=C_CYAN, font=("Consolas", 7), anchor="w")
        c.create_text(pl + pw + 4, pt + ph, text="0L", fill=C_CYAN, font=("Consolas", 7), anchor="w")
        pr_pts, pl_pts = [], []
        for b in rep.batches:
            x0 = pl + (b.frame_start / nf) * pw
            x1 = pl + ((b.frame_end + 1) / nf) * pw
            yr = pt + ph - (b.compression_ratio / max_r) * ph
            yl = pt + ph - (b.qt_stats.leaf_count / max_l) * ph
            pr_pts.extend((x0, yr, x1, yr))
            pl_pts.extend((x0, yl, x1, yl))
        if len(pr_pts) >= 4:
            c.create_polygon(pl, pt + ph, *pr_pts, pr_pts[-2], pt + ph, fill="#064e3b", outline="")
            c.create_line(*pr_pts, fill=C_16, width=1.9)
            c.create_line(*pl_pts, fill=C_CYAN, width=1.3, dash=(3, 2))
        sx = pl + ((self._selected_idx + 0.5) / nf) * pw
        c.create_line(sx, pt, sx, pt + ph, fill=C_YEL, width=1.6, dash=(3, 2))
        sb = rep.batches[sel_b]
        c.create_text(pl, h - 8, text="─ Rate (×)  --- Blader (L)", fill=C_16, font=("Consolas", 7), anchor="w")
        c.create_text(w - 8, h - 8, text=f"B#{sel_b}: {sb.compression_ratio:.2f}× | {sb.qt_stats.leaf_count}L",
                      fill=C_YEL, font=("Consolas", 7, "bold"), anchor="e")

    # =====================================================================
    # SYNKRONISERT 4-UP SPOLEVINDU: 8 vs 16 vs 32 vs 64 bit SAMTIDIG!
    # =====================================================================
    def _open_4up_scrubber(self) -> None:
        if self._running or not self._sync_controls():
            return
        self._stop_scrub_play()
        try:
            src, sname, pkey, nframes = self._open_source()
            src.reset()
            frames = [src.next_frame()[0] for _ in range(nframes)]
        except Exception as exc:
            messagebox.showerror("Feil", str(exc))
            return

        qmode = self.qt_mode if self.qt_mode != "flat" else "dual"
        w0, h0, c0 = src.width, src.height, src.channels
        win = tk.Toplevel(self.root)
        win.title(f"Synkronisert 4-veis Quadtree-spoling — {sname} ({qmode})")
        win.configure(bg=BG_ROOT)
        win.geometry("1120x690")

        tk.Label(
            win,
            text=f"SYNKRONISERT QUADTREE-SPOLING: 8 · 16 · 32 · 64 BIT — {sname} ({QT_MODE_LABELS[qmode]}, tol={self.tol})",
            bg=BG_ROOT, fg=C_CYAN, font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=12, pady=(8, 2))

        st_var = tk.StringVar(value="Beregner 8-, 16-, 32- og 64-bits quadtree over lokal TCP...")
        tk.Label(
            win, textvariable=st_var, bg=BG_PANEL, fg=C_YEL,
            font=("Consolas", 8, "bold"), anchor="w", padx=10, pady=4,
        ).pack(fill=tk.X, padx=12, pady=(0, 6))

        # 2x2 grid av live bilder
        grid_f = tk.Frame(win, bg=BG_ROOT)
        grid_f.pack(fill=tk.BOTH, expand=True, padx=12, pady=2)
        for r in range(2):
            grid_f.rowconfigure(r, weight=1)
        for col in range(2):
            grid_f.columnconfigure(col, weight=1)

        zoom4 = 2
        tiles: Dict[int, Tuple[tk.Label, tk.Label, tk.Label]] = {}
        photos: Dict[int, Optional[tk.PhotoImage]] = {b: None for b in SUPPORTED_BIT_WIDTHS}
        reports: Dict[int, QuadBatchReport] = {}

        for i, bw in enumerate(SUPPORTED_BIT_WIDTHS):
            card = tk.Frame(grid_f, bg=BG_CARD, highlightbackground=BIT_COLORS[bw], highlightthickness=1)
            card.grid(row=i // 2, column=i % 2, sticky="nsew", padx=5, pady=4)
            hdr = tk.Label(
                card, text=f"{bw}-BIT (k = {bw // 8} bilder/batch) — venter...",
                bg=BG_PANEL, fg=BIT_COLORS[bw], font=("Consolas", 9, "bold"), pady=3,
            )
            hdr.pack(fill=tk.X)
            img_l = tk.Label(card, bg="#020617", width=w0 * zoom4, height=h0 * zoom4)
            img_l.pack(expand=True, pady=3)
            ftr = tk.Label(card, text="-", bg=BG_ROOT, fg=FG_MUTED, font=("Consolas", 7), pady=2)
            ftr.pack(fill=tk.X)
            tiles[bw] = (hdr, img_l, ftr)

        # Felles spole-slider + Play/Pause + Visningsmodus
        ctrl = tk.Frame(win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        ctrl.pack(fill=tk.X, padx=12, pady=(4, 10))
        playing = {"on": False, "job": None}
        view_var = tk.StringVar(value="Overlay på video")
        idx_var = tk.IntVar(value=0)
        lbl_pos = tk.Label(ctrl, text=f"f#0 / {len(frames)-1}", bg=BG_CARD, fg=C_YEL, font=("Consolas", 8, "bold"), width=12)

        def _render_all(fi: int) -> None:
            if not win.winfo_exists() or not reports:
                return
            fi = max(0, min(len(frames) - 1, fi))
            lbl_pos.configure(text=f"f#{fi} / {len(frames)-1}")
            vm = view_var.get()
            fb = frames[fi]
            for bw in SUPPORTED_BIT_WIDTHS:
                rep = reports.get(bw)
                if rep is None or rep.grids is None:
                    continue
                k = bw // 8
                bi = min(rep.batch_count - 1, fi // k)
                bt = rep.batches[bi]
                gr = rep.grids[bi]
                pgr = rep.grids[bi - 1] if bi > 0 else None
                if vm.startswith("Overlay"):
                    ppm = render_frame_with_qt_overlay_ppm(fb, w0, h0, c0, gr, pgr, zoom=zoom4, show_grid=True, tint_changes=True)
                elif vm.startswith("ΔQuadtree"):
                    ppm = render_qt_change_map_ppm(fb, w0, h0, c0, gr, pgr, zoom=zoom4)
                else:
                    ppm = render_qt_depth_map_ppm(w0, h0, gr, zoom=zoom4)
                ph_img = tk.PhotoImage(data=ppm)
                photos[bw] = ph_img
                hdr, img_l, ftr = tiles[bw]
                img_l.configure(image=ph_img)
                hdr.configure(
                    text=f"{bw}-BIT (k={k})  ·  Total {rep.compression_ratio:.2f}×  ·  Snitt Skip {rep.avg_skip_pct:.1f}%"
                )
                st = bt.qt_stats
                ftr.configure(
                    text=(
                        f"B#{bi} [f{bt.frame_start}..{bt.frame_end}] | Skip:{st.skip_pct:.0f}% "
                        f"Calm:{st.calm_pct:.0f}% | {st.leaf_count} blader | ΔQT:{st.structural_change_pct:.0f}% | "
                        f"Rate:{bt.compression_ratio:.2f}×"
                    ),
                    fg=FG_TEXT,
                )

        def _toggle_4() -> None:
            if not reports:
                return
            if playing["on"]:
                playing["on"] = False
                if playing["job"]:
                    try:
                        win.after_cancel(playing["job"])
                    except tk.TclError:
                        pass
                btn_p4.configure(text="▶ Spill", bg="#059669")
            else:
                playing["on"] = True
                btn_p4.configure(text="⏸ Pause", bg="#b45309")
                _tick_4()

        def _tick_4() -> None:
            if not playing["on"] or not win.winfo_exists():
                return
            nxt = (idx_var.get() + 1) % len(frames)
            idx_var.set(nxt)
            _render_all(nxt)
            playing["job"] = win.after(110, _tick_4)

        btn_p4 = tk.Button(
            ctrl, text="▶ Spill", command=_toggle_4, bg="#059669", fg="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2",
        )
        btn_p4.pack(side=tk.LEFT, padx=(8, 6), pady=5)

        cmb_v4 = ttk.Combobox(
            ctrl, textvariable=view_var, values=["Overlay på video", "ΔQuadtree (splitt/merge)", "Dybdekart (32→2)"],
            state="readonly", width=22, style="Dark.TCombobox",
        )
        cmb_v4.pack(side=tk.LEFT, padx=(0, 8))
        cmb_v4.bind("<<ComboboxSelected>>", lambda _e: _render_all(idx_var.get()))

        scl4 = tk.Scale(
            ctrl, from_=0, to=max(0, len(frames) - 1), orient=tk.HORIZONTAL,
            variable=idx_var, command=lambda v: _render_all(int(float(v))),
            showvalue=False, bg=BG_CARD, fg=FG_TEXT, troughcolor=BG_INPUT,
            activebackground=C_YEL, highlightthickness=0,
        )
        scl4.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        lbl_pos.pack(side=tk.LEFT, padx=(0, 8))

        cancelled = {"flag": False}

        def _close4() -> None:
            cancelled["flag"] = True
            playing["on"] = False
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", _close4)

        q4: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        mb, ct, tol, stab, esc = self.min_block, self.calm_thresh, self.tol, self.stability, self.escape_singletons

        def _w4() -> None:
            try:
                for bw in SUPPORTED_BIT_WIDTHS:
                    if cancelled["flag"] or self.closing:
                        return
                    q4.put(("st", f"Strømmer {bw}-bit (k={bw//8}) {qmode} over lokal TCP..."))
                    r = run_quad_stream(
                        frames=frames, width=w0, height=h0, channels=c0,
                        bit_width=bw, qt_mode=qmode, min_block=mb, calm_thresh=ct,
                        tol=tol, stability=stab, escape_singletons=esc,
                        preset_key=pkey, source_name=sname, keep_grids=True,
                    )
                    if cancelled["flag"] or self.closing:
                        return
                    q4.put(("rep", (bw, r)))
                q4.put(("done", None))
            except Exception as exc:
                q4.put(("err", str(exc)))

        def _poll4() -> None:
            if cancelled["flag"] or self.closing or not win.winfo_exists():
                return
            done = False
            while True:
                try:
                    kind, pl = q4.get_nowait()
                except queue.Empty:
                    break
                if kind == "st":
                    st_var.set(str(pl))
                elif kind == "rep":
                    bwr, rr = pl  # type: ignore[misc]
                    reports[bwr] = rr
                    _render_all(idx_var.get())
                elif kind == "done":
                    best_bw = max(reports, key=lambda b: reports[b].compression_ratio)
                    st_var.set(
                        f"KLAR! Dra slideren eller trykk Spill for å se hvordan quadtree endrer seg "
                        f"(beste: {best_bw}-bit = {reports[best_bw].compression_ratio:.2f}×, 0 CRC-feil)."
                    )
                    done = True
                elif kind == "err":
                    st_var.set(f"Feil: {pl}")
                    done = True
            if not done and win.winfo_exists():
                win.after(30, _poll4)

        win.after(30, _poll4)
        threading.Thread(target=_w4, name="Quad4UpWorker", daemon=True).start()

    # =====================================================================
    # LIVE 8-KJØRINGERS SAMMENLIGNING: QUADTREE vs. FLAT (8/16/32/64 bit)
    # =====================================================================
    def _open_compare_dialog(self) -> None:
        if self._running or not self._sync_controls():
            return
        self._stop_scrub_play()
        try:
            src, sname, pkey, nframes = self._open_source()
            src.reset()
            frames = [src.next_frame()[0] for _ in range(nframes)]
        except Exception as exc:
            messagebox.showerror("Feil", str(exc))
            return

        qmode = self.qt_mode if self.qt_mode != "flat" else "dual"
        w0, h0, c0 = src.width, src.height, src.channels
        win = tk.Toplevel(self.root)
        win.title(f"Sammenlign {QT_MODE_LABELS[qmode]} vs. Flat DCH — {sname}")
        win.configure(bg=BG_ROOT)
        win.geometry("1040x560")

        tk.Label(
            win,
            text=f"QUADTREE ({qmode.upper()}) VS. FLAT DCH — {sname} ({len(frames)} bilder, tol={self.tol}, min {self.min_block}×{self.min_block})",
            bg=BG_ROOT, fg=C_8, font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", padx=12, pady=(9, 2))
        st_var = tk.StringVar(value="Starter live TCP-sammenligning (8 kjøringer)...")
        tk.Label(
            win, textvariable=st_var, bg=BG_PANEL, fg=C_YEL,
            font=("Consolas", 8, "bold"), anchor="w", padx=10, pady=4,
        ).pack(fill=tk.X, padx=12, pady=(0, 8))

        tf = tk.Frame(win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        tf.pack(fill=tk.X, padx=12, pady=(0, 8))
        hdrs = ["Bit", "k", "Flat rate", "QT rate", "Gevinst", "QT wire", "Skip%", "Calm%", "Blader", "Tre%", "Tbl%", "FPS", "CRC"]
        for ci, ht in enumerate(hdrs):
            tf.columnconfigure(ci, weight=1)
            tk.Label(tf, text=ht, bg=BG_PANEL, fg=FG_TEXT, font=("Consolas", 8, "bold"), pady=4).grid(
                row=0, column=ci, sticky="nsew", padx=1
            )
        cells: Dict[int, List[tk.Label]] = {}
        for ri, bw in enumerate(SUPPORTED_BIT_WIDTHS, start=1):
            row_l = []
            for ci in range(len(hdrs)):
                l = tk.Label(
                    tf, text=f"{bw}b" if ci == 0 else "-", bg=BG_CARD,
                    fg=BIT_COLORS[bw] if ci == 0 else FG_MUTED,
                    font=("Consolas", 8, "bold" if ci in (0, 3, 4) else "normal"), pady=5,
                )
                l.grid(row=ri, column=ci, sticky="nsew", padx=1, pady=1)
                row_l.append(l)
            cells[bw] = row_l

        cv = tk.Canvas(win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, height=240)
        cv.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        flat_res: Dict[int, QuadBatchReport] = {}
        qt_res: Dict[int, QuadBatchReport] = {}

        def _draw_cv() -> None:
            if not win.winfo_exists():
                return
            cv.delete("all")
            cw, ch = max(400, cv.winfo_width()), max(150, cv.winfo_height())
            if not flat_res and not qt_res:
                return
            mx = int(cw * 0.58)
            pt, pb = 28, 28
            ph = max(50, ch - pt - pb)
            lx0, lx1 = 50, mx - 20
            all_r = [r.compression_ratio for r in list(flat_res.values()) + list(qt_res.values())]
            max_r = max(2.0, max(all_r) * 1.18)
            cv.create_text(lx0, 12, text=f"A. Total TCP-rate: Flat DCH (ramme) vs. {qmode.upper()} (solid)",
                           fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
            for f in (0.0, 0.5, 1.0):
                y = pt + ph - int(f * ph)
                cv.create_line(lx0, y, lx1, y, fill="#1e293b")
                cv.create_text(lx0 - 5, y, text=f"{max_r*f:.1f}×", fill=FG_MUTED, font=("Consolas", 7), anchor="e")
            slot = (lx1 - lx0) / 4.0
            for i, bw in enumerate(SUPPORTED_BIT_WIDTHS):
                cx = lx0 + (i + 0.5) * slot
                barw = max(14, slot * 0.30)
                cv.create_text(cx, ch - 11, text=f"{bw}b (k={bw//8})", fill=BIT_COLORS[bw], font=("Consolas", 8, "bold"))
                rf = flat_res.get(bw)
                rq = qt_res.get(bw)
                if rf:
                    hf = (rf.compression_ratio / max_r) * ph
                    cv.create_rectangle(cx - barw - 2, pt + ph - hf, cx - 2, pt + ph, fill=BG_PANEL, outline=C_PURP, width=1.6)
                    cv.create_text(cx - barw / 2 - 2, pt + ph - hf - 7, text=f"{rf.compression_ratio:.2f}×", fill=C_PURP, font=("Consolas", 7))
                if rq:
                    hq = (rq.compression_ratio / max_r) * ph
                    cv.create_rectangle(cx + 2, pt + ph - hq, cx + barw + 2, pt + ph, fill=BIT_COLORS[bw], outline="")
                    cv.create_text(cx + barw / 2 + 2, pt + ph - hq - 7, text=f"{rq.compression_ratio:.2f}×", fill=FG_TEXT, font=("Consolas", 7, "bold"))

            rx0, rx1 = mx + 34, cw - 18
            cv.create_text(rx0, 12, text="B. Quadtree Skip % (grønn) & Calm % (cyan)",
                           fill=FG_TEXT, font=("Segoe UI", 8, "bold"), anchor="w")
            for f in (0.0, 0.5, 1.0):
                y = pt + ph - int(f * ph)
                cv.create_line(rx0, y, rx1, y, fill="#1e293b")
                cv.create_text(rx0 - 5, y, text=f"{int(100*f)}%", fill=FG_MUTED, font=("Consolas", 7), anchor="e")
            rslot = (rx1 - rx0) / 4.0
            for i, bw in enumerate(SUPPORTED_BIT_WIDTHS):
                cx = rx0 + (i + 0.5) * rslot
                barw = max(12, rslot * 0.30)
                cv.create_text(cx, ch - 11, text=f"{bw}b", fill=BIT_COLORS[bw], font=("Consolas", 8, "bold"))
                rq = qt_res.get(bw)
                if rq:
                    hs = (rq.avg_skip_pct / 100.0) * ph
                    hc = (rq.avg_calm_pct / 100.0) * ph
                    cv.create_rectangle(cx - barw - 2, pt + ph - hs, cx - 2, pt + ph, fill=C_16, outline="")
                    cv.create_text(cx - barw / 2 - 2, pt + ph - hs - 7, text=f"{rq.avg_skip_pct:.0f}%", fill=C_16, font=("Consolas", 7))
                    cv.create_rectangle(cx + 2, pt + ph - hc, cx + barw + 2, pt + ph, fill=C_CYAN, outline="")
                    cv.create_text(cx + barw / 2 + 2, pt + ph - hc - 7, text=f"{rq.avg_calm_pct:.0f}%", fill=C_CYAN, font=("Consolas", 7))

        cv.bind("<Configure>", lambda _e: _draw_cv())

        bb = tk.Frame(win, bg=BG_ROOT)
        bb.pack(fill=tk.X, padx=12, pady=(0, 10))

        def _use_bw(bwc: int) -> None:
            self.var_bit_lbl.set(BIT_INT_TO_LBL[bwc])
            self.var_qt_lbl.set(QT_MODE_LABELS[qmode])
            self.bit_width = bwc
            self.qt_mode = qmode
            win.destroy()
            self._start_video_run()

        for bw in SUPPORTED_BIT_WIDTHS:
            tk.Button(
                bb, text=f"▶ Åpne {bw}-bit {qmode}", command=lambda b=bw: _use_bw(b),
                bg=BG_PANEL, fg=BIT_COLORS[bw], relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                padx=9, pady=4, cursor="hand2",
            ).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(
            bb, text="Lukk", command=win.destroy, bg=BG_INPUT, fg=FG_TEXT,
            relief=tk.FLAT, font=("Segoe UI", 8), padx=12, pady=4,
        ).pack(side=tk.RIGHT)

        cancelled = {"flag": False}
        win.protocol("WM_DELETE_WINDOW", lambda: (cancelled.__setitem__("flag", True), win.destroy()))
        qc: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        mb, ct, tol, stab, esc = self.min_block, self.calm_thresh, self.tol, self.stability, self.escape_singletons

        def _wc() -> None:
            try:
                for bw in SUPPORTED_BIT_WIDTHS:
                    if cancelled["flag"] or self.closing:
                        return
                    qc.put(("st", f"Kjører {bw}-bit Flat vs. {qmode} over TCP..."))
                    rf = run_quad_stream(frames, w0, h0, c0, bit_width=bw, qt_mode="flat", stability=stab, escape_singletons=esc, preset_key=pkey, source_name=sname)
                    rq = run_quad_stream(frames, w0, h0, c0, bit_width=bw, qt_mode=qmode, min_block=mb, calm_thresh=ct, tol=tol, stability=stab, escape_singletons=esc, preset_key=pkey, source_name=sname)
                    if cancelled["flag"] or self.closing:
                        return
                    qc.put(("pair", (bw, rf, rq)))
                qc.put(("done", None))
            except Exception as exc:
                qc.put(("err", str(exc)))

        def _pollc() -> None:
            if cancelled["flag"] or self.closing or not win.winfo_exists():
                return
            done = False
            while True:
                try:
                    kind, pl = qc.get_nowait()
                except queue.Empty:
                    break
                if kind == "st":
                    st_var.set(str(pl))
                elif kind == "pair":
                    bwr, rf, rq = pl  # type: ignore[misc]
                    flat_res[bwr] = rf
                    qt_res[bwr] = rq
                    gain_pct = (1.0 - rq.total_wire_bytes / max(1, rf.total_wire_bytes)) * 100.0
                    vals = [
                        f"{bwr}b", str(bwr // 8), f"{rf.compression_ratio:.2f}×", f"{rq.compression_ratio:.2f}×",
                        f"{gain_pct:+.1f}%", _fmt_bytes(rq.total_wire_bytes), f"{rq.avg_skip_pct:.1f}%",
                        f"{rq.avg_calm_pct:.1f}%", f"{rq.avg_leaves:.0f}", f"{rq.tree_share_pct:.1f}%",
                        f"{rq.table_share_pct:.1f}%", f"{rq.effective_fps:.1f}",
                        "OK" if (rf.crc_failures == 0 and rq.crc_failures == 0) else "FEIL",
                    ]
                    for ci, (cell, t) in enumerate(zip(cells[bwr], vals)):
                        col = BIT_COLORS[bwr] if ci == 0 else (
                            (C_16 if gain_pct >= 0 else C_64) if ci == 4 else (
                                C_16 if (ci == 12 and t == "OK") else FG_TEXT
                            )
                        )
                        cell.configure(text=t, fg=col)
                    _draw_cv()
                elif kind == "done":
                    best_q = max(qt_res, key=lambda b: qt_res[b].compression_ratio)
                    best_f = max(flat_res, key=lambda b: flat_res[b].compression_ratio)
                    for bw, rl in cells.items():
                        for cell in rl:
                            cell.configure(bg="#064e3b" if bw == best_q else BG_CARD)
                    st_var.set(
                        f"FERDIG! Beste {qmode.upper()}: {best_q}-bit ({qt_res[best_q].compression_ratio:.2f}×)  |  "
                        f"Beste Flat: {best_f}-bit ({flat_res[best_f].compression_ratio:.2f}×)"
                    )
                    done = True
                elif kind == "err":
                    st_var.set(f"Feil: {pl}")
                    done = True
            if not done and win.winfo_exists():
                win.after(30, _pollc)

        win.after(30, _pollc)
        threading.Thread(target=_wc, name="QuadCmpWorker", daemon=True).start()

    def _on_close(self) -> None:
        self.closing = True
        self._cancel_run = True
        self._stop_scrub_play()
        self.root.destroy()


def run_app(
    preset: str = DEFAULT_PRESET,
    video_path: Optional[str] = None,
    bit_width: int = 16,
    qt_mode: str = "dual",
    min_block: int = 4,
    calm_thresh: int = DEFAULT_CALM_THRESH,
    tol: int = 0,
    num_frames: int = 88,
    width: int = 128,
    height: int = 96,
    channels: int = 3,
    temporal_diff: bool = True,
    escape_singletons: bool = True,
    stability: float = 0.35,
    target_fps: float = 15.0,
) -> None:
    root = tk.Tk()
    QuadtreeVideoStudioApp(
        root=root,
        preset=preset,
        video_path=video_path,
        bit_width=bit_width,
        qt_mode=qt_mode,
        min_block=min_block,
        calm_thresh=calm_thresh,
        tol=tol,
        num_frames=num_frames,
        width=width,
        height=height,
        channels=channels,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
        stability=stability,
        target_fps=target_fps,
    )
    root.mainloop()
