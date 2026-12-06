#!/usr/bin/env python3
"""
Enhets- og TCP-roundtrip-tester for Quadtree + Batch Delta-Canonical Huffman
(8-, 16-, 32- og 64-bit, moduser: flat, skip, dual, hybrid, pure & escape,
tapsfri tol=0 og lukket-sløyfe nær-tapsfri tol=2, delvise slutt-batches,
ikke-delelig oppløsning, og ΔQuadtree splitt/merge-analyse).
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codec.quadtree import (
    CHG_MERGED,
    CHG_NEW_SPLIT,
    QT_MODE_DUAL,
    QT_MODE_SKIP,
    TREE_SER_KEEP,
    TREE_SER_XOR_RLE,
    build_quadtree,
    compare_quadtree_grids,
    decode_quadtree,
    deserialize_tree_with_delta,
    leaves_to_grid,
    render_frame_with_qt_overlay_ppm,
    render_qt_change_map_ppm,
    render_qt_depth_map_ppm,
    serialize_tree_with_delta,
)
from network.stream_nodes import QuadBatchStreamSession, run_quad_stream
from video.loader import load_preset_frames


def test_tree_encode_decode_and_delta() -> None:
    rng = np.random.default_rng(42)
    for (w, h) in [(128, 96), (70, 50)]:
        for qt_mode in (QT_MODE_SKIP, QT_MODE_DUAL):
            for min_b in (2, 4, 8, 16):
                mag = np.zeros((h, w), dtype=np.uint8)
                mag[4:20, 8:28] = 1
                mag[12:18, 14:22] = 9
                mag[h - 10 : h, w - 12 : w] = rng.integers(0, 12, size=(10, 12), dtype=np.uint8)
                leaves, raw_t, sm, wt, st = build_quadtree(mag, qt_mode, min_block=min_b)
                dec = decode_quadtree(raw_t, w, h, qt_mode, min_block=min_b)
                assert len(leaves) == len(dec)
                assert sum(lf.w * lf.h for lf in dec) == w * h
                for a, b in zip(leaves, dec):
                    assert (a.x, a.y, a.w, a.h, a.cls) == (b.x, b.y, b.w, b.h, b.cls)
                # Identisk tre -> KEEP (0 B)
                sm2, wt2 = serialize_tree_with_delta(raw_t, raw_t)
                assert sm2 == TREE_SER_KEEP and wt2 == b""
                assert deserialize_tree_with_delta(sm2, wt2, raw_t) == raw_t
                # 1-bit flipp -> roundtrip (ofte XOR_RLE)
                if len(raw_t) > 4:
                    mut = bytearray(raw_t)
                    mut[len(mut) // 2] ^= 0x01
                    sm3, wt3 = serialize_tree_with_delta(bytes(mut), raw_t)
                    assert deserialize_tree_with_delta(sm3, wt3, raw_t) == bytes(mut)
                    assert sm3 in (TREE_SER_XOR_RLE, 1)
    print("[OK] test_tree_encode_decode_and_delta (128x96 + 70x50, skip/dual, min_b=2..16)")


def test_delta_quadtree_split_merge_detection() -> None:
    mag1 = np.zeros((64, 64), dtype=np.uint8)
    l1, *_ = build_quadtree(mag1, QT_MODE_SKIP, min_block=4)
    g1 = leaves_to_grid(l1, 64, 64)
    assert len(l1) == 4  # fire 32x32 SKIP-røtter

    mag2 = np.zeros((64, 64), dtype=np.uint8)
    mag2[2, 2] = 10  # tvinger splitt 32 -> 16 -> 8 -> 4 i NW-hjørnet
    l2, *_, st2 = build_quadtree(mag2, QT_MODE_SKIP, min_block=4)
    g2 = leaves_to_grid(l2, 64, 64)
    chg_up = compare_quadtree_grids(g2, g1, stats=st2)
    assert st2.split_delta_px == 32 * 32 and st2.merge_delta_px == 0
    assert int(np.sum(chg_up == CHG_NEW_SPLIT)) == 32 * 32

    # Gå tilbake til helt rolig -> skal registrere MERGED!
    _, *_, st3 = build_quadtree(mag1, QT_MODE_SKIP, min_block=4)
    chg_dn = compare_quadtree_grids(g1, g2, stats=st3)
    assert st3.merge_delta_px == 32 * 32 and st3.split_delta_px == 0
    assert int(np.sum(chg_dn == CHG_MERGED)) == 32 * 32
    print("[OK] test_delta_quadtree_split_merge_detection (split/merge 1024 px eksakt)")


def test_all_modes_tcp_lossless_with_tail_batch() -> None:
    # 19 bilder -> delvis slutt-batch for 16b (m=1), 32b (m=3) og 64b (m=3)
    rng = np.random.default_rng(7)
    w, h, c = 64, 48, 3
    base = np.full((h, w, c), 40, dtype=np.uint8)
    frames = []
    for t in range(19):
        f = base.copy()
        if t in (5, 6, 7):
            # Rolig +1/-1 område (CALM)
            f[0:16, 0:16, :] = (f[0:16, 0:16, :].astype(np.int16) + 1).astype(np.uint8)
        if t >= 10 and t <= 13:
            # Aktiv bevegelse (ACTIVE)
            x = (t - 10) * 6
            f[20:32, x : x + 12, :] = rng.integers(0, 255, size=(12, 12, c), dtype=np.uint8)
        frames.append(f.tobytes())

    combos = 0
    for bw in (8, 16, 32, 64):
        for qt_mode in ("flat", "skip", "dual", "hybrid"):
            for esc in (False, True):
                rep = run_quad_stream(
                    frames=frames,
                    width=w,
                    height=h,
                    channels=c,
                    bit_width=bw,
                    qt_mode=qt_mode,
                    min_block=4,
                    tol=0,
                    escape_singletons=esc,
                )
                assert rep.crc_failures == 0, f"CRC fail {bw}/{qt_mode}/esc={esc}"
                assert rep.exact_lossless_all, f"Not lossless {bw}/{qt_mode}/esc={esc}"
                combos += 1
    print(f"[OK] test_all_modes_tcp_lossless_with_tail_batch (19 bilder, alle {combos} komboer = 100% tapsfri)")


def test_all_static_100pct_skip() -> None:
    # Edge case: helt statiske bilder etter bilde 0 (0 ACTIVE, 0 CALM i batch 1+)
    f0 = bytes([77]) * (64 * 32 * 3)
    frames = [f0] * 16
    for bw in (8, 16, 32, 64):
        for qt_mode in ("skip", "dual", "hybrid"):
            rep = run_quad_stream(frames, 64, 32, 3, bit_width=bw, qt_mode=qt_mode, min_block=4)
            assert rep.crc_failures == 0 and rep.exact_lossless_all
            assert rep.batches[-1].qt_stats.skip_pct == 100.0
    print("[OK] test_all_static_100pct_skip (tomme CALM/ACTIVE-strømmer OK)")


def test_near_lossless_bounded_error_and_zero_drift() -> None:
    frames, _ = load_preset_frames("natur_solnedgang", 24, 128, 96, 3)
    for tol in (2, 4):
        for bw in (8, 16, 64):
            sess = QuadBatchStreamSession(bit_width=bw, qt_mode="skip", min_block=4, tol=tol)
            k = bw // 8
            max_err = 0
            try:
                for i in range(0, len(frames), k):
                    chunk = frames[i : i + k]
                    tel, recon, gr = sess.process_batch(chunk, 128, 96, 3)
                    assert tel.crc_ok, f"TCP CRC fail tol={tol} bw={bw}"
                    for o, r in zip(chunk, recon):
                        oa = np.frombuffer(o, dtype=np.uint8).astype(np.int16)
                        ra = np.frombuffer(r, dtype=np.uint8).astype(np.int16)
                        max_err = max(max_err, int(np.abs(oa - ra).max()))
            finally:
                sess.close()
            assert max_err <= tol, f"Drift oppdaget! max_err={max_err} > tol={tol} (bw={bw})"
    print("[OK] test_near_lossless_bounded_error_and_zero_drift (|orig-recon| <= tol garantert!)")


def test_real_nature_and_ppm_rendering() -> None:
    frames, _ = load_preset_frames("natur_fossefall", 16, 128, 96, 3)
    rep = run_quad_stream(
        frames, 128, 96, 3, bit_width=32, qt_mode="hybrid", min_block=4, keep_grids=True
    )
    assert rep.crc_failures == 0 and rep.exact_lossless_all
    assert rep.grids is not None and len(rep.grids) == 4
    p1 = render_frame_with_qt_overlay_ppm(frames[4], 128, 96, 3, rep.grids[1], rep.grids[0], zoom=2)
    p2 = render_qt_change_map_ppm(frames[4], 128, 96, 3, rep.grids[1], rep.grids[0], zoom=2)
    p3 = render_qt_depth_map_ppm(128, 96, rep.grids[1], zoom=2)
    expected_len = len(b"P6\n256 192\n255\n") + 256 * 192 * 3
    assert len(p1) == expected_len and len(p2) == expected_len and len(p3) == expected_len
    print(f"[OK] test_real_nature_and_ppm_rendering (natur_fossefall 32b hybrid={rep.compression_ratio:.2f}x, PPM OK)")


if __name__ == "__main__":
    test_tree_encode_decode_and_delta()
    test_delta_quadtree_split_merge_detection()
    test_all_modes_tcp_lossless_with_tail_batch()
    test_all_static_100pct_skip()
    test_near_lossless_bounded_error_and_zero_drift()
    test_real_nature_and_ppm_rendering()
    print("\nALLE QUADTREE-BATCH-TESTER BESTÅTT!")
