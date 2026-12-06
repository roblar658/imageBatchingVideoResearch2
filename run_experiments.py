#!/usr/bin/env python3
"""
Komplett TCP-eksperimentsuite for Temporal Quadtree + Batch Delta-Canonical Huffman
(8-, 16-, 32- og 64-bit) sammenlignet direkte mot Flat Batch-DCH på tvers av alle 6 videoer.

Varianter (88 bilder, 128x96 RGB, stability=0.35, min_block=4, calm_thresh=2):
  1. flat_pure      : Flat Batch-DCH uten quadtree (baseline, 100 % tapsfri)
  2. flat_esc       : Flat Hybrid Escape-DCH uten quadtree (100 % tapsfri)
  3. qt_skip_pure   : QT-Skip (eksakt 0) + ren Huffman (100 % tapsfri)
  4. qt_skip_esc    : QT-Skip (eksakt 0) + Escape Huffman (100 % tapsfri)
  5. qt_dual_esc    : QT-Dual (SKIP/CALM/ACTIVE, 2 kodebøker i W-bit, 100 % tapsfri)
  6. qt_hybrid_pure : QT-Hybrid (CALM i W-bit, ACTIVE i 8-bit, 100 % tapsfri!)
  7. qt_tol2_esc    : QT-Skip med lukket-sløyfe støyterskel tol=2 (nær-tapsfri, PSNR)

I tillegg:
  * min_block-sveip (2, 4, 8, 16) på rolig (skip) og natur_fossefall (hybrid & tol=2)
  * 90-bilders delvis slutt-batch-kontroll (tail_check_90)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.batch_huffman import (
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from codec.quadtree import TREE_SER_KEEP, TREE_SER_RAW, TREE_SER_XOR_RLE
from network.stream_nodes import QuadBatchReport, run_quad_stream
from video.loader import PRESET_KEYS, load_preset_frames

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")

VARIANTS = [
    ("flat_pure", "flat", False, 0),
    ("flat_esc", "flat", True, 0),
    ("qt_skip_pure", "skip", False, 0),
    ("qt_skip_esc", "skip", True, 0),
    ("qt_dual_esc", "dual", True, 0),
    ("qt_hybrid_pure", "hybrid", False, 0),
    ("qt_tol2_esc", "skip", True, 2),
]


def report_to_row(variant: str, rep: QuadBatchReport) -> dict:
    return {
        "variant": variant,
        "preset": rep.preset_key,
        "source_name": rep.source_name,
        "bit_width": rep.bit_width,
        "frames_per_batch": rep.frames_per_batch,
        "batch_count": rep.batch_count,
        "total_frames": rep.total_frames,
        "qt_mode": rep.qt_mode_name,
        "min_block": rep.min_block,
        "calm_thresh": rep.calm_thresh,
        "tol": rep.tol,
        "escape_singletons": rep.escape_singletons,
        "stability": rep.stability,
        "raw_bytes": rep.total_raw_bytes,
        "wire_bytes": rep.total_wire_bytes,
        "header_bytes": rep.total_header_bytes,
        "tree_bytes": rep.total_tree_bytes,
        "table_bytes": rep.total_table_bytes,
        "data_bytes": rep.total_data_bytes,
        "ratio_wire": round(rep.compression_ratio, 4),
        "ratio_payload_only": round(rep.payload_only_ratio, 4),
        "wire_bpb": round(rep.total_wire_bpb, 4),
        "entropy_bpb": round(rep.avg_entropy_bpb, 4),
        "code_len_bpb": round(rep.avg_code_len_bpb, 4),
        "tree_share_pct": round(rep.tree_share_pct, 2),
        "table_share_pct": round(rep.table_share_pct, 2),
        "avg_skip_pct": round(rep.avg_skip_pct, 2),
        "avg_calm_pct": round(rep.avg_calm_pct, 2),
        "avg_active_pct": round(rep.avg_active_pct, 2),
        "avg_leaves": round(rep.avg_leaves, 1),
        "avg_struct_chg_pct": round(rep.avg_structural_change_pct, 2),
        "avg_unique_syms": round(rep.avg_unique_symbols, 1),
        "avg_singleton_pct": round(rep.avg_singleton_pct, 2),
        "act_keep": rep.act_mode_counts.get(MODE_KEEP_PREV, 0),
        "act_delta": rep.act_mode_counts.get(MODE_DELTA_UPDATE, 0),
        "act_full": rep.act_mode_counts.get(MODE_FULL_TABLE, 0),
        "tree_keep": rep.tree_mode_counts.get(TREE_SER_KEEP, 0),
        "tree_raw": rep.tree_mode_counts.get(TREE_SER_RAW, 0),
        "tree_xor": rep.tree_mode_counts.get(TREE_SER_XOR_RLE, 0),
        "events_count": len(rep.change_events),
        "enc_ms_total": round(rep.total_encode_ms, 1),
        "dec_ms_total": round(rep.total_decode_ms, 1),
        "wall_ms": round(rep.wall_time_ms, 1),
        "effective_fps": round(rep.effective_fps, 2),
        "crc_failures": rep.crc_failures,
        "exact_lossless": rep.exact_lossless_all,
        "psnr_db": None if not math.isfinite(rep.avg_psnr_db) else round(rep.avg_psnr_db, 2),
        "mae": round(rep.avg_mae, 4),
    }


def extract_trace(rep: QuadBatchReport) -> List[dict]:
    out = []
    for b in rep.batches:
        st = b.qt_stats
        out.append({
            "batch_id": b.batch_id,
            "f_start": b.frame_start,
            "f_end": b.frame_end,
            "actual_frames": b.actual_frames,
            "wire_per_frame": round(b.total_wire_bytes / max(1, b.actual_frames), 1),
            "tree_bytes": b.tree_bytes,
            "table_bytes": b.total_table_bytes,
            "data_bytes": b.total_data_bytes,
            "ratio": round(b.compression_ratio, 3),
            "skip_pct": round(st.skip_pct, 2),
            "calm_pct": round(st.calm_pct, 2),
            "active_pct": round(st.active_pct, 2),
            "leaves": st.leaf_count,
            "split_pct": round(100.0 * st.split_delta_px / max(1, st.total_pixels), 2),
            "merge_pct": round(100.0 * st.merge_delta_px / max(1, st.total_pixels), 2),
            "struct_chg_pct": round(st.structural_change_pct, 2),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=88)
    ap.add_argument("--min-block", type=int, default=4)
    ap.add_argument("--calm-thresh", type=int, default=2)
    ap.add_argument("--stability", type=float, default=0.35)
    args = ap.parse_args()

    os.makedirs(RES_DIR, exist_ok=True)
    w, h, c = 128, 96, 3

    # Forhåndslast alle 6 videoer én gang
    cache: Dict[str, tuple] = {}
    for pk in PRESET_KEYS:
        cache[pk] = load_preset_frames(pk, args.frames, w, h, c)

    print(
        f"{'Variant':<15} | {'Preset':<16} | {'Bit':>3} | {'Rate':>7} | {'b/B':>5} | "
        f"{'Skip%':>5} | {'Calm%':>5} | {'Leaves':>6} | {'Tre%':>4} | {'Tbl%':>5} | "
        f"{'FPS':>5} | {'PSNR':>6} | CRC"
    )
    print("-" * 124)

    ckpt_path = os.path.join(RES_DIR, "_checkpoint.json")
    done_map: Dict[str, dict] = {}
    traces: Dict[str, Dict[str, List[dict]]] = {}
    if os.path.exists(ckpt_path):
        try:
            with open(ckpt_path, "r", encoding="utf-8") as cf:
                ck = json.load(cf)
            if ck.get("frames") == args.frames:
                done_map = ck.get("done_map", {})
                traces = ck.get("traces", {})
                print(f"[Gjenopptar fra checkpoint: {len(done_map)} ferdige kjøringer]")
        except Exception:
            done_map, traces = {}, {}

    t_all0 = time.perf_counter()
    summary_rows: List[dict] = []
    trace_targets = {
        ("flat_esc", "dynamisk"),
        ("qt_skip_pure", "dynamisk"),
        ("qt_skip_pure", "rolig"),
        ("flat_pure", "rolig"),
        ("flat_esc", "natur_solnedgang"),
        ("qt_dual_esc", "natur_solnedgang"),
        ("qt_hybrid_pure", "natur_solnedgang"),
        ("qt_tol2_esc", "natur_solnedgang"),
        ("qt_dual_esc", "natur_fossefall"),
        ("qt_tol2_esc", "natur_fossefall"),
    }
    total_crc_err = 0

    for var_name, qt_mode, esc, tol in VARIANTS:
        for pk in PRESET_KEYS:
            frames, src_name = cache[pk]
            for bw in SUPPORTED_BIT_WIDTHS:
                key = f"{var_name}:{pk}:{bw}"
                if key in done_map:
                    row = done_map[key]
                    summary_rows.append(row)
                    total_crc_err += int(row["crc_failures"])
                    continue
                rep = run_quad_stream(
                    frames=frames,
                    width=w,
                    height=h,
                    channels=c,
                    bit_width=bw,
                    qt_mode=qt_mode,
                    min_block=args.min_block,
                    calm_thresh=args.calm_thresh,
                    tol=tol,
                    stability=args.stability,
                    temporal_diff=True,
                    escape_singletons=esc,
                    preset_key=pk,
                    source_name=src_name,
                )
                if tol == 0:
                    assert rep.exact_lossless_all, f"Tap i tapsfri modus: {var_name}/{pk}/{bw}"
                total_crc_err += rep.crc_failures
                row = report_to_row(var_name, rep)
                summary_rows.append(row)
                done_map[key] = row
                psnr_s = "  INF" if row["psnr_db"] is None else f"{row['psnr_db']:5.1f}"
                print(
                    f"{var_name:<15} | {pk:<16} | {bw:3d} | {row['ratio_wire']:6.2f}x | "
                    f"{row['wire_bpb']:5.3f} | {row['avg_skip_pct']:5.1f} | "
                    f"{row['avg_calm_pct']:5.1f} | {row['avg_leaves']:6.1f} | "
                    f"{row['tree_share_pct']:4.1f} | {row['table_share_pct']:5.1f} | "
                    f"{row['effective_fps']:5.1f} | {psnr_s:>6} | {'OK' if rep.crc_failures == 0 else rep.crc_failures}"
                )
                if (var_name, pk) in trace_targets:
                    tk = f"{var_name}:{pk}"
                    traces.setdefault(tk, {})[str(bw)] = extract_trace(rep)
            with open(ckpt_path, "w", encoding="utf-8") as cf:
                json.dump({"frames": args.frames, "done_map": done_map, "traces": traces}, cf)

    # min_block-sveip (2, 4, 8, 16)
    print("\n--- min_block-sveip (2, 4, 8, 16) ---")
    mb_sweep: List[dict] = []
    sweep_specs = [
        ("rolig", "skip", False, 0),
        ("dynamisk", "skip", False, 0),
        ("natur_fossefall", "hybrid", False, 0),
        ("natur_fossefall", "skip", True, 2),
    ]
    for pk, qm, esc, tol in sweep_specs:
        frames, src_name = cache[pk]
        for mb in (2, 4, 8, 16):
            for bw in (8, 16, 32, 64):
                rep = run_quad_stream(
                    frames=frames,
                    width=w,
                    height=h,
                    channels=c,
                    bit_width=bw,
                    qt_mode=qm,
                    min_block=mb,
                    calm_thresh=args.calm_thresh,
                    tol=tol,
                    stability=args.stability,
                    escape_singletons=esc,
                    preset_key=pk,
                    source_name=src_name,
                )
                total_crc_err += rep.crc_failures
                mb_sweep.append({
                    "preset": pk,
                    "qt_mode": qm,
                    "tol": tol,
                    "min_block": mb,
                    "bit_width": bw,
                    "ratio_wire": round(rep.compression_ratio, 4),
                    "wire_bpb": round(rep.total_wire_bpb, 4),
                    "tree_bytes": rep.total_tree_bytes,
                    "avg_skip_pct": round(rep.avg_skip_pct, 2),
                    "avg_leaves": round(rep.avg_leaves, 1),
                    "crc_failures": rep.crc_failures,
                })
        print(f"  [OK] sweep {pk} ({qm}, tol={tol})")

    # 90-bilders delvis slutt-batch-sjekk (tapsfri hybrid + skip)
    tail_frames, tail_name = load_preset_frames("natur_solnedgang", 90, w, h, c)
    tail_check = []
    for bw in SUPPORTED_BIT_WIDTHS:
        rep = run_quad_stream(
            frames=tail_frames,
            width=w,
            height=h,
            channels=c,
            bit_width=bw,
            qt_mode="hybrid",
            min_block=4,
            tol=0,
            stability=args.stability,
            preset_key="natur_solnedgang",
            source_name=tail_name,
        )
        assert rep.crc_failures == 0 and rep.exact_lossless_all
        tail_check.append({
            "bit_width": bw,
            "frames": 90,
            "batches": rep.batch_count,
            "last_batch_frames": rep.batches[-1].actual_frames,
            "ratio_wire": round(rep.compression_ratio, 4),
            "crc_failures": rep.crc_failures,
            "exact_lossless": rep.exact_lossless_all,
        })

    elapsed = time.perf_counter() - t_all0

    json_path = os.path.join(RES_DIR, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "meta": {
                    "python": platform.python_version(),
                    "os": platform.platform(),
                    "frames": args.frames,
                    "width": w,
                    "height": h,
                    "channels": c,
                    "bytes_per_frame": w * h * c,
                    "min_block": args.min_block,
                    "calm_thresh": args.calm_thresh,
                    "stability": args.stability,
                    "total_elapsed_s": round(elapsed, 2),
                    "total_runs": len(summary_rows),
                    "total_crc_failures": total_crc_err,
                },
                "summary": summary_rows,
                "min_block_sweep": mb_sweep,
                "traces": traces,
                "tail_check_90": tail_check,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = os.path.join(RES_DIR, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass

    print(
        f"\nFerdig på {elapsed:.1f} s! {len(summary_rows)} hovedkjøringer + "
        f"{len(mb_sweep)} min_block-kjøringer + 4 hale-sjekker. Totalt {total_crc_err} CRC32-feil."
    )
    print(f"Lagret: {json_path}")
    print(f"Lagret: {csv_path}")


if __name__ == "__main__":
    main()
