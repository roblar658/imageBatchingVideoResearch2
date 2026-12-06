#!/usr/bin/env python3
"""
Temporal Quadtree + Batch Delta-Kanonisk Huffman Video Studio
(8-, 16-, 32- og 64-bits bilde-batches med interaktiv quadtree-spoling).

Eksempler:
  python main.py
  python main.py --preset rolig --bits 16 --qt-mode skip
  python main.py --preset natur_solnedgang --bits 16 --qt-mode dual --escape
  python main.py --preset natur_fossefall --bits 32 --qt-mode hybrid
  python main.py --preset natur_fossefall --bits 16 --qt-mode skip --tol 2
  python main.py --no-gui --preset dynamisk --qt-mode skip --compare
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.batch_huffman import SUPPORTED_BIT_WIDTHS
from codec.quadtree import DEFAULT_CALM_THRESH, QT_MODE_FROM_NAME, SUPPORTED_MIN_BLOCKS
from network.stream_nodes import run_quad_stream
from video.generator import (
    DEFAULT_PRESET,
    FileVideoSource,
    SCENE_PRESETS,
    VideoSource,
    create_preset_source,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kjør Quadtree + Batch Delta-Huffman video (8/16/32/64 bit) med interaktiv spoling i GUI."
    )
    p.add_argument("--preset", choices=list(SCENE_PRESETS.keys()), default=DEFAULT_PRESET)
    p.add_argument("--video", type=str, default=None, help="Egen videofil (.dhclip/.mp4/.gif) eller bildemappe.")
    p.add_argument("--bits", type=int, choices=list(SUPPORTED_BIT_WIDTHS), default=16)
    p.add_argument("--qt-mode", choices=list(QT_MODE_FROM_NAME.keys()), default="dual")
    p.add_argument("--min-block", type=int, choices=list(SUPPORTED_MIN_BLOCKS), default=4)
    p.add_argument("--calm-thresh", type=int, default=DEFAULT_CALM_THRESH)
    p.add_argument("--tol", type=int, default=0, help="0 = 100 % tapsfri; >0 = lukket-sløyfe støyterskel.")
    p.add_argument("--frames", type=int, default=88, help="Antall bilder (standard 88, delelig på 1,2,4,8).")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=96)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--gray", action="store_true")
    p.add_argument("--no-temporal", action="store_true")
    p.add_argument("--escape", action="store_true", help="Hybrid singleton-escape (count < 2).")
    p.add_argument("--no-escape", action="store_true", help="Deaktiver singleton-escape i GUI.")
    p.add_argument("--stability", type=float, default=0.35)
    p.add_argument("--no-gui", action="store_true")
    p.add_argument("--compare", action="store_true", help="Med --no-gui: sammenlign QT vs Flat på 8/16/32/64 bit.")
    return p


def _run_cli(args: argparse.Namespace, channels: int, temporal: bool, escape: bool) -> None:
    src: VideoSource
    if args.video:
        src = FileVideoSource(args.video, args.width, args.height, channels)
        sname = f"Fil: {os.path.basename(args.video)}"
        pkey = "custom_file"
    else:
        pkey = args.preset
        src = create_preset_source(pkey, args.width, args.height, channels)
        sname = SCENE_PRESETS[pkey]
    nframes = args.frames if args.frames > 0 else src.suggested_frame_count(88)
    src.reset()
    frames: List[bytes] = [src.next_frame()[0] for _ in range(nframes)]

    if args.compare:
        qm = args.qt_mode if args.qt_mode != "flat" else "dual"
        print(f"=== QT ({qm}) vs. FLAT ({nframes} bilder, {sname}, min={args.min_block}, tol={args.tol}, esc={escape}) ===")
        print(f"{'Bit':>3} | {'Flat':>7} | {'QT':>7} | {'Spart':>7} | {'Skip%':>5} | {'Calm%':>5} | {'Blader':>6} | {'Tre%':>4} | {'Tbl%':>5} | {'FPS':>5} | {'PSNR':>6} | CRC")
        print("-" * 102)
        for bw in SUPPORTED_BIT_WIDTHS:
            rf = run_quad_stream(frames, src.width, src.height, src.channels, bit_width=bw, qt_mode="flat", stability=args.stability, temporal_diff=temporal, escape_singletons=escape, preset_key=pkey, source_name=sname)
            rq = run_quad_stream(frames, src.width, src.height, src.channels, bit_width=bw, qt_mode=qm, min_block=args.min_block, calm_thresh=args.calm_thresh, tol=args.tol, stability=args.stability, temporal_diff=temporal, escape_singletons=escape, preset_key=pkey, source_name=sname)
            sp = (1.0 - rq.total_wire_bytes / max(1, rf.total_wire_bytes)) * 100.0
            ps = "  INF" if not math.isfinite(rq.avg_psnr_db) else f"{rq.avg_psnr_db:5.1f}"
            print(
                f"{bw:3d} | {rf.compression_ratio:6.2f}x | {rq.compression_ratio:6.2f}x | {sp:+6.1f}% | "
                f"{rq.avg_skip_pct:5.1f} | {rq.avg_calm_pct:5.1f} | {rq.avg_leaves:6.1f} | "
                f"{rq.tree_share_pct:4.1f} | {rq.table_share_pct:5.1f} | {rq.effective_fps:5.1f} | {ps} | "
                f"{'OK' if (rf.crc_failures == 0 and rq.crc_failures == 0) else 'FEIL'}"
            )
        return

    rep = run_quad_stream(
        frames, src.width, src.height, src.channels,
        bit_width=args.bits, qt_mode=args.qt_mode, min_block=args.min_block,
        calm_thresh=args.calm_thresh, tol=args.tol, stability=args.stability,
        temporal_diff=temporal, escape_singletons=escape, preset_key=pkey, source_name=sname,
    )
    print(f"=== {rep.qt_mode_name.upper()} {rep.bit_width}-bit (k={rep.frames_per_batch}, {rep.total_frames} bilder, {sname}) ===")
    print(f"Wire : {rep.total_wire_bytes / 1024:.1f} KiB / {rep.total_raw_bytes / 1024:.1f} KiB ({rep.compression_ratio:.2f}x, {rep.total_wire_bpb:.3f} b/B)")
    print(f"QT   : Skip={rep.avg_skip_pct:.1f}%  Calm={rep.avg_calm_pct:.1f}%  Aktiv={rep.avg_active_pct:.1f}%  Blader={rep.avg_leaves:.1f}  ΔQT={rep.avg_structural_change_pct:.1f}%")
    print(f"Deler: Tre={rep.total_tree_bytes} B ({rep.tree_share_pct:.1f}%)  Tabell={rep.total_table_bytes} B ({rep.table_share_pct:.1f}%)  Data={rep.total_data_bytes} B")
    print(f"Kval.: {'100% TAPSFRI' if rep.exact_lossless_all else f'PSNR={rep.avg_psnr_db:.2f} dB, MAE={rep.avg_mae:.4f}'}  CRC-feil={rep.crc_failures}  FPS={rep.effective_fps:.1f}")


def main() -> None:
    args = build_parser().parse_args()
    channels = 1 if args.gray else 3
    temporal = not args.no_temporal
    if args.no_gui:
        _run_cli(args, channels, temporal, escape=bool(args.escape))
        return

    escape_gui = False if args.no_escape else (True if args.escape else True)
    from gui.app import run_app

    run_app(
        preset=args.preset,
        video_path=args.video,
        bit_width=args.bits,
        qt_mode=args.qt_mode,
        min_block=args.min_block,
        calm_thresh=args.calm_thresh,
        tol=args.tol,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        channels=channels,
        temporal_diff=temporal,
        escape_singletons=escape_gui,
        stability=args.stability,
        target_fps=args.fps,
    )


if __name__ == "__main__":
    main()
