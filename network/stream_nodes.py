"""
Ekte lokal TCP Server <-> Klient videostrømming for Temporal Quadtree +
Batch Delta-Kanonisk Huffman (8-, 16-, 32- og 64-bit).

Garanterer:
  * tol == 0: 100 % bit-eksakt tapsfri rekonstruksjon (CRC32 mot original).
  * tol >  0: Lukket-sløyfe driftfri rekonstruksjon der |F_t[i] - recon_t[i]| <= tol
              for HVER eneste piksel og HVERT bilde, og 100 % CRC32-verifisert TCP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import socket
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from codec.batch_huffman import (
    BatchDeltaHuffmanDecoder,
    BatchDeltaHuffmanEncoder,
    MODE_DELTA_UPDATE,
    MODE_FULL_TABLE,
    MODE_KEEP_PREV,
    SUPPORTED_BIT_WIDTHS,
)
from codec.protocol import (
    HEADER_SIZE,
    QuadBatchPacket,
    compute_crc32,
    pack_quad_packet,
    recv_framed_message,
    send_framed_message,
    unpack_quad_packet,
)
from codec.quadtree import (
    DEFAULT_CALM_THRESH,
    DEFAULT_ROOT_SIZE,
    LEAF_ACTIVE,
    LEAF_CALM,
    LEAF_SKIP,
    QT_MODE_DUAL,
    QT_MODE_FLAT,
    QT_MODE_FROM_NAME,
    QT_MODE_HYBRID,
    QT_MODE_SKIP,
    QT_MODE_TO_NAME,
    QuadLeaf,
    QuadtreeGrid,
    QuadtreeStats,
    TREE_SER_KEEP,
    TREE_SER_RAW,
    TREE_SER_XOR_RLE,
    build_quadtree,
    compare_quadtree_grids,
    compute_psnr_mae,
    decode_quadtree,
    deserialize_tree_with_delta,
    leaves_to_grid,
    signed_residual_magnitude,
)


def _pack_lanes_np(lanes_2d: np.ndarray, bit_width: int) -> List[int]:
    """
    lanes_2d: uint8 [m, n_pos] (1 <= m <= bit_width // 8).
    Returnerer liste av n_pos usignerte bit_width-bits heltall (little-endian byte-lanes).
    """
    m, n = lanes_2d.shape
    if n == 0:
        return []
    if bit_width == 8:
        return lanes_2d[0].tolist()
    dt = {16: np.uint16, 32: np.uint32, 64: np.uint64}[bit_width]
    acc = lanes_2d[0].astype(dt)
    for j in range(1, m):
        acc |= np.left_shift(lanes_2d[j].astype(dt), dt(8 * j))
    return acc.tolist()


def _unpack_lanes_np(words: Sequence[int], bit_width: int, actual_frames: int) -> np.ndarray:
    """Returnerer uint8 [actual_frames, len(words)]."""
    n = len(words)
    if n == 0:
        return np.zeros((actual_frames, 0), dtype=np.uint8)
    if bit_width == 8:
        return np.asarray(words, dtype=np.uint8).reshape(1, n)
    dt = {16: np.uint16, 32: np.uint32, 64: np.uint64}[bit_width]
    arr = np.asarray(words, dtype=dt)
    out = np.empty((actual_frames, n), dtype=np.uint8)
    out[0] = (arr & dt(0xFF)).astype(np.uint8)
    for j in range(1, actual_frames):
        out[j] = (np.right_shift(arr, dt(8 * j)) & dt(0xFF)).astype(np.uint8)
    return out


def _extract_class_words(
    lanes_4d: np.ndarray,
    leaves: Sequence[QuadLeaf],
    target_cls: int,
    stream_bw: int,
    flat_8bit: bool,
) -> Tuple[List[int], int]:
    """
    Henter ut symboler for alle blader av klasse `target_cls` i DFS-rekkefølge.
    Returnerer (words, raw_bytes_represented).
    """
    m, _h, _w, c = lanes_4d.shape
    chunks: List[np.ndarray] = []
    for lf in leaves:
        if lf.cls == target_cls:
            sub = lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :]
            chunks.append(sub.reshape(m, lf.h * lf.w * c))
    if not chunks:
        return [], 0
    cat = np.concatenate(chunks, axis=1)  # [m, n_pos]
    raw_b = int(cat.size)
    if flat_8bit:
        # Hybrid ACTIVE-strøm: flater ut alle m bilder til vanlige 8-bits residualer
        return cat.reshape(-1).tolist(), raw_b
    return _pack_lanes_np(cat, stream_bw), raw_b


def _scatter_class_words(
    lanes_4d: np.ndarray,
    leaves: Sequence[QuadLeaf],
    target_cls: int,
    words: Sequence[int],
    stream_bw: int,
    flat_8bit: bool,
) -> None:
    """Skriver dekodede symboler tilbake til `lanes_4d` [m, H, W, C] in-place."""
    if not words:
        return
    m, _h, _w, c = lanes_4d.shape
    total_pos = sum(lf.h * lf.w * c for lf in leaves if lf.cls == target_cls)
    if flat_8bit:
        mat = np.asarray(words, dtype=np.uint8).reshape(m, total_pos)
    else:
        mat = _unpack_lanes_np(words, stream_bw, m)
    off = 0
    for lf in leaves:
        if lf.cls == target_cls:
            cnt = lf.h * lf.w * c
            lanes_4d[:, lf.y : lf.y + lf.h, lf.x : lf.x + lf.w, :] = mat[
                :, off : off + cnt
            ].reshape(m, lf.h, lf.w, c)
            off += cnt


@dataclass
class QuadBatchTelemetry:
    batch_id: int
    frame_start: int
    frame_end: int
    actual_frames: int
    bit_width: int
    qt_mode: int
    min_block: int
    tol: int
    width: int
    height: int
    channels: int
    temporal_diff: bool
    escape_singletons: bool

    raw_bytes: int
    header_bytes: int
    tree_bytes: int
    tree_ser_mode: int
    calm_table_bytes: int
    calm_data_bytes: int
    act_table_bytes: int
    act_data_bytes: int
    total_table_bytes: int
    total_data_bytes: int
    total_wire_bytes: int
    total_bits: int

    act_update_mode: int
    calm_update_mode: int
    unique_symbols: int
    singleton_count: int
    escaped_occurrences: int
    changed_symbol_count: int
    entropy_bits_per_byte: float
    avg_len_bits_per_byte: float

    qt_stats: QuadtreeStats
    server_encode_ms: float
    client_decode_ms: float
    client_kraft_max: float
    crc_ok: bool
    exact_lossless: bool
    psnr_db: float
    mae: float

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(1, self.total_wire_bytes)

    @property
    def payload_only_ratio(self) -> float:
        return self.raw_bytes / max(1, self.total_data_bytes + self.tree_bytes)


@dataclass
class QuadBatchChangeEvent:
    batch_idx: int
    frame_start: int
    frame_end: int
    reason: str
    wire_bytes: int
    table_bytes: int
    tree_bytes: int
    skip_pct: float
    structural_change_pct: float
    compression_ratio: float
    severity: float


@dataclass
class QuadBatchReport:
    preset_key: str
    source_name: str
    bit_width: int
    frames_per_batch: int
    qt_mode_name: str
    min_block: int
    calm_thresh: int
    tol: int
    temporal_diff: bool
    escape_singletons: bool
    stability: float
    width: int
    height: int
    channels: int
    total_frames: int
    batches: List[QuadBatchTelemetry]
    wall_time_ms: float
    total_encode_ms: float
    total_decode_ms: float
    total_raw_bytes: int
    total_header_bytes: int
    total_tree_bytes: int
    total_table_bytes: int
    total_data_bytes: int
    total_wire_bytes: int
    crc_failures: int
    exact_lossless_all: bool
    avg_psnr_db: float
    avg_mae: float
    act_mode_counts: Dict[int, int]
    tree_mode_counts: Dict[int, int]
    change_events: List[QuadBatchChangeEvent] = field(default_factory=list)
    grids: Optional[List[QuadtreeGrid]] = None

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    @property
    def compression_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_wire_bytes)

    @property
    def payload_only_ratio(self) -> float:
        return self.total_raw_bytes / max(1, self.total_data_bytes + self.total_tree_bytes)

    @property
    def total_wire_bpb(self) -> float:
        return (self.total_wire_bytes * 8.0) / max(1, self.total_raw_bytes)

    @property
    def tree_share_pct(self) -> float:
        return 100.0 * self.total_tree_bytes / max(1, self.total_wire_bytes)

    @property
    def table_share_pct(self) -> float:
        return 100.0 * self.total_table_bytes / max(1, self.total_wire_bytes)

    @property
    def avg_skip_pct(self) -> float:
        if not self.batches:
            return 0.0
        # Vekt etter actual_frames
        return sum(b.qt_stats.skip_pct * b.actual_frames for b in self.batches) / max(1, self.total_frames)

    @property
    def avg_calm_pct(self) -> float:
        if not self.batches:
            return 0.0
        return sum(b.qt_stats.calm_pct * b.actual_frames for b in self.batches) / max(1, self.total_frames)

    @property
    def avg_active_pct(self) -> float:
        if not self.batches:
            return 0.0
        return sum(b.qt_stats.active_pct * b.actual_frames for b in self.batches) / max(1, self.total_frames)

    @property
    def avg_leaves(self) -> float:
        return sum(b.qt_stats.leaf_count for b in self.batches) / max(1, len(self.batches))

    @property
    def avg_structural_change_pct(self) -> float:
        if len(self.batches) <= 1:
            return 0.0
        tail = self.batches[1:]
        return sum(b.qt_stats.structural_change_pct for b in tail) / len(tail)

    @property
    def avg_unique_symbols(self) -> float:
        return sum(b.unique_symbols for b in self.batches) / max(1, len(self.batches))

    @property
    def avg_singleton_pct(self) -> float:
        vals = [100.0 * b.singleton_count / max(1, b.unique_symbols) for b in self.batches if b.unique_symbols > 0]
        return sum(vals) / max(1, len(vals))

    @property
    def avg_entropy_bpb(self) -> float:
        return sum(b.entropy_bits_per_byte * b.raw_bytes for b in self.batches) / max(1, self.total_raw_bytes)

    @property
    def avg_code_len_bpb(self) -> float:
        return sum(b.total_bits for b in self.batches) / max(1, self.total_raw_bytes)

    @property
    def effective_fps(self) -> float:
        return (self.total_frames / (self.wall_time_ms / 1000.0)) if self.wall_time_ms > 0 else 0.0


def detect_quad_change_events(
    batches: Sequence[QuadBatchTelemetry],
) -> List[QuadBatchChangeEvent]:
    """
    Oppdager både wire-/tabell-anomalier og strukturelle quadtree-spikes
    (store plutselige splitter/eskaleringer som sceneskift eller lynblink).
    """
    n = len(batches)
    if n == 0:
        return []
    wpf = [b.total_wire_bytes / max(1.0, float(b.actual_frames)) for b in batches]
    qchg = [b.qt_stats.structural_change_pct for b in batches]
    tail_w = wpf[1:] if n > 2 else wpf
    tail_q = qchg[1:] if n > 2 else qchg

    mw = sum(tail_w) / max(1, len(tail_w))
    sw = math.sqrt(sum((x - mw) ** 2 for x in tail_w) / max(1, len(tail_w)))
    mq = sum(tail_q) / max(1, len(tail_q))
    sq = math.sqrt(sum((x - mq) ** 2 for x in tail_q) / max(1, len(tail_q)))

    w_thr = mw + 0.90 * sw
    q_thr = max(6.0, mq + 1.15 * sq)

    events: List[QuadBatchChangeEvent] = []
    for i, b in enumerate(batches):
        reasons: List[str] = []
        sev = 0.0
        if i == 0:
            reasons.append("Start-batch")
            sev += 1.5
        if i > 0:
            jump = wpf[i] / max(1.0, wpf[i - 1])
            if jump >= 1.25 and (wpf[i] - wpf[i - 1]) >= 600.0:
                reasons.append(f"Wire-hopp ({jump:.2f}×)")
                sev += jump * 2.0
            if wpf[i] >= w_thr and sw > 50.0:
                reasons.append("Høy wire/bilde")
                sev += (wpf[i] - mw) / max(1.0, sw) + 1.0
            if qchg[i] >= q_thr and sq > 0.5:
                reasons.append(f"QT-endring ({qchg[i]:.0f}%)")
                sev += (qchg[i] - mq) / max(1.0, sq) + 1.1
        if reasons:
            events.append(
                QuadBatchChangeEvent(
                    batch_idx=i,
                    frame_start=b.frame_start,
                    frame_end=b.frame_end,
                    reason=" + ".join(reasons[:2]),
                    wire_bytes=b.total_wire_bytes,
                    table_bytes=b.total_table_bytes,
                    tree_bytes=b.tree_bytes,
                    skip_pct=b.qt_stats.skip_pct,
                    structural_change_pct=b.qt_stats.structural_change_pct,
                    compression_ratio=b.compression_ratio,
                    severity=sev,
                )
            )
    return events


class QuadBatchStreamSession:
    """Live lokal TCP Server <-> Klient sesjon for Quadtree + Batch-DCH."""

    def __init__(
        self,
        bit_width: int = 16,
        qt_mode: str = "dual",
        min_block: int = 4,
        root_size: int = DEFAULT_ROOT_SIZE,
        calm_thresh: int = DEFAULT_CALM_THRESH,
        tol: int = 0,
        stability: float = 0.35,
        temporal_diff: bool = True,
        escape_singletons: bool = False,
    ) -> None:
        if bit_width not in SUPPORTED_BIT_WIDTHS:
            raise ValueError(f"Ustøttet bit_width={bit_width}")
        if qt_mode not in QT_MODE_FROM_NAME:
            raise ValueError(f"Ukjent qt_mode={qt_mode!r}")
        self.bit_width = bit_width
        self.frames_per_batch = bit_width // 8
        self.qt_mode_name = qt_mode
        self.qt_mode = QT_MODE_FROM_NAME[qt_mode]
        self.min_block = min_block
        self.root_size = root_size
        self.calm_thresh = calm_thresh
        self.tol = max(0, min(64, int(tol)))
        self.stability = stability
        self.temporal_diff = temporal_diff
        self.escape_singletons = escape_singletons

        # I hybrid-modus kodes ACTIVE alltid som 8-bit residualer (hindrer 32/64b singleton-eksplosjon)
        self._act_bw = 8 if self.qt_mode == QT_MODE_HYBRID else bit_width
        self._act_flat_8 = self.qt_mode == QT_MODE_HYBRID and bit_width > 8
        self._use_calm = self.qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)

        self.act_enc = BatchDeltaHuffmanEncoder(
            bit_width=self._act_bw,
            stability=stability,
            escape_singletons=escape_singletons,
        )
        self.act_dec = BatchDeltaHuffmanDecoder(
            bit_width=self._act_bw,
            escape_singletons=escape_singletons,
        )
        self.calm_enc = BatchDeltaHuffmanEncoder(
            bit_width=bit_width,
            stability=stability,
            escape_singletons=escape_singletons,
        )
        self.calm_dec = BatchDeltaHuffmanDecoder(
            bit_width=bit_width,
            escape_singletons=escape_singletons,
        )

        self._prev_srv_recon: Optional[np.ndarray] = None  # uint8 [H, W, C]
        self._prev_cli_recon: Optional[np.ndarray] = None
        self._prev_srv_tree: Optional[bytes] = None
        self._prev_cli_tree: Optional[bytes] = None
        self._prev_grid: Optional[QuadtreeGrid] = None

        self._batch_id = 0
        self._frames_sent = 0

        self._listen_sock: Optional[socket.socket] = None
        self._srv_conn: Optional[socket.socket] = None
        self._cli_sock: Optional[socket.socket] = None
        self.port = 0
        self._running = False
        self._cli_thread: Optional[threading.Thread] = None
        self._decoded_evt = threading.Event()
        self._last_cli: Optional[Tuple[List[bytes], float, float, bool]] = None
        self._cli_err: Optional[str] = None
        self._start()

    def _start(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # På Windows kan SO_REUSEADDR på port 0 gi kollisjon ved rask åpning/lukking;
        # utelat den for ephemeral loopback-port.
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        self.port = srv.getsockname()[1]
        self._listen_sock = srv

        accepted: List[socket.socket] = []

        def _accept() -> None:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            accepted.append(conn)

        t = threading.Thread(target=_accept, daemon=True)
        t.start()

        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        cli.connect(("127.0.0.1", self.port))
        t.join(timeout=5.0)
        if not accepted:
            raise RuntimeError("Klarte ikke koble opp lokal TCP server<->klient")
        self._srv_conn = accepted[0]
        self._cli_sock = cli
        self._running = True
        self._cli_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._cli_thread.start()

    def _recv_loop(self) -> None:
        assert self._cli_sock is not None
        sock = self._cli_sock
        while self._running:
            try:
                raw = recv_framed_message(sock)
                if raw is None:
                    if self._running:
                        self._cli_err = "Uventet EOF på lokal TCP-klient"
                        self._decoded_evt.set()
                    break
                t0 = time.perf_counter()
                pkt = unpack_quad_packet(raw)
                m = pkt.actual_frames
                h, w, c = pkt.height, pkt.width, pkt.channels

                if pkt.qt_mode == QT_MODE_FLAT:
                    raw_tree = b""
                else:
                    raw_tree = deserialize_tree_with_delta(
                        pkt.tree_ser_mode, pkt.tree_payload, self._prev_cli_tree
                    )
                    self._prev_cli_tree = raw_tree

                leaves = decode_quadtree(
                    raw_tree, w, h, pkt.qt_mode, pkt.min_block, pkt.root_size
                )

                use_calm = pkt.qt_mode in (QT_MODE_DUAL, QT_MODE_HYBRID)
                act_bw = 8 if pkt.qt_mode == QT_MODE_HYBRID else pkt.bit_width
                act_flat_8 = pkt.qt_mode == QT_MODE_HYBRID and pkt.bit_width > 8

                calm_pos = sum(lf.h * lf.w * c for lf in leaves if lf.cls == LEAF_CALM) if use_calm else 0
                act_pos = sum(lf.h * lf.w * c for lf in leaves if lf.cls == LEAF_ACTIVE)
                act_expected = (act_pos * m) if act_flat_8 else act_pos

                kraft_max = 1.0
                calm_words: List[int] = []
                if calm_pos > 0:
                    cdec = self.calm_dec.decode_words(
                        update_mode=pkt.calm_update_mode,
                        delta_payload=pkt.calm_tbl_payload,
                        compressed_data=pkt.calm_data,
                        bit_count=pkt.calm_bit_count,
                        expected_words=calm_pos,
                    )
                    calm_words = cdec.words
                    kraft_max = max(kraft_max, cdec.kraft_value)

                act_words: List[int] = []
                if act_expected > 0:
                    adec = self.act_dec.decode_words(
                        update_mode=pkt.act_update_mode,
                        delta_payload=pkt.act_tbl_payload,
                        compressed_data=pkt.act_data,
                        bit_count=pkt.act_bit_count,
                        expected_words=act_expected,
                    )
                    act_words = adec.words
                    kraft_max = max(kraft_max, adec.kraft_value)

                # Rekonstruer residual-lanes (SKIP-blader forblir 0!)
                lanes_4d = np.zeros((m, h, w, c), dtype=np.uint8)
                if calm_pos > 0:
                    _scatter_class_words(lanes_4d, leaves, LEAF_CALM, calm_words, pkt.bit_width, False)
                if act_pos > 0:
                    _scatter_class_words(lanes_4d, leaves, LEAF_ACTIVE, act_words, act_bw, act_flat_8)

                recon_frames: List[bytes] = []
                prev = self._prev_cli_recon
                for j in range(m):
                    if pkt.temporal_diff and prev is not None:
                        rf = np.add(prev, lanes_4d[j], dtype=np.uint8)
                    else:
                        rf = lanes_4d[j].copy()
                    prev = rf
                    recon_frames.append(rf.tobytes())
                self._prev_cli_recon = prev

                dec_ms = (time.perf_counter() - t0) * 1000.0
                crc_ok = compute_crc32(b"".join(recon_frames)) == pkt.recon_crc32
                self._last_cli = (recon_frames, dec_ms, kraft_max, crc_ok)
                self._cli_err = None
                self._decoded_evt.set()
            except Exception as exc:
                if self._running:
                    self._cli_err = f"{type(exc).__name__}: {exc}"
                    self._decoded_evt.set()
                break

    def process_batch(
        self, frames: Sequence[bytes], width: int, height: int, channels: int
    ) -> Tuple[QuadBatchTelemetry, List[bytes], QuadtreeGrid]:
        assert self._srv_conn is not None
        m = len(frames)
        if not (1 <= m <= self.frames_per_batch):
            raise ValueError(f"Batch må ha 1..{self.frames_per_batch} bilder, fikk {m}")

        bid = self._batch_id
        self._batch_id += 1
        f_start = self._frames_sent
        f_end = f_start + m - 1
        self._frames_sent += m

        t0 = time.perf_counter()
        orig_4d = np.stack(
            [np.frombuffer(fb, dtype=np.uint8).reshape(height, width, channels) for fb in frames],
            axis=0,
        )  # [m, H, W, C]
        raw_bytes = int(orig_4d.size)

        # Lukket-sløyfe residualer mot _prev_srv_recon (hindrer all drift når tol > 0)
        eff_tol = self.tol if (self.temporal_diff and self._prev_srv_recon is not None) else 0
        lanes_4d = np.empty_like(orig_4d)
        prev_for_step = self._prev_srv_recon
        for j in range(m):
            if self.temporal_diff and prev_for_step is not None:
                lanes_4d[j] = np.subtract(orig_4d[j], prev_for_step, dtype=np.uint8)
            else:
                lanes_4d[j] = orig_4d[j]
            prev_for_step = orig_4d[j]

        # Bygg klassifiseringskart tree_mag [H, W]
        if self.qt_mode == QT_MODE_FLAT:
            tree_mag = np.zeros((height, width), dtype=np.uint8)
        elif not self.temporal_diff:
            # Uten temporal diff: bruk pikselverdi (eller variasjon) for quadtree
            tree_mag = orig_4d.max(axis=(0, 3)) if channels > 1 else orig_4d[:, :, :, 0].max(axis=0)
        elif self._prev_srv_recon is None:
            # Første batch (b=0): bilde 0 er intra — tillat SKIP kun når eksakt 0 i alle m bilder
            step_mag = signed_residual_magnitude(lanes_4d)
            tree_mag = step_mag.max(axis=(0, 3)) if channels > 1 else step_mag[:, :, :, 0].max(axis=0)
            if self.tol > 0:
                # Ikke nulldemp mørke piksler i nøkkelbildet F_0
                tree_mag = np.where(orig_4d[0].max(axis=2) > 0, np.maximum(tree_mag, self.calm_thresh + 1), tree_mag)
        else:
            # Drift-sikker SKIP-test: maks |F_j - prev_recon| på tvers av ALLE m bilder!
            drift = np.abs(orig_4d.astype(np.int16) - self._prev_srv_recon[None, :, :, :].astype(np.int16))
            drift_max = drift.max(axis=(0, 3)).astype(np.uint8)
            step_mag = signed_residual_magnitude(lanes_4d)
            step_max = step_mag.max(axis=(0, 3)) if channels > 1 else step_mag[:, :, :, 0].max(axis=0)
            if eff_tol == 0:
                tree_mag = np.where(drift_max == 0, 0, np.maximum(1, step_max)).astype(np.uint8)
            else:
                tree_mag = np.where(drift_max <= eff_tol, 0, np.maximum(eff_tol + 1, step_max)).astype(np.uint8)

        leaves, raw_tree, tree_ser_mode, wire_tree, qt_stats = build_quadtree(
            max_mag=tree_mag,
            qt_mode=self.qt_mode,
            min_block=self.min_block,
            root_size=self.root_size,
            tol=eff_tol,
            calm_thresh=self.calm_thresh,
            prev_raw_tree=self._prev_srv_tree if self.qt_mode != QT_MODE_FLAT else None,
        )
        if self.qt_mode != QT_MODE_FLAT:
            self._prev_srv_tree = raw_tree

        grid = leaves_to_grid(leaves, width, height)
        compare_quadtree_grids(grid, self._prev_grid, stats=qt_stats)
        self._prev_grid = grid

        # Nullstill residualer i SKIP-blader og oppdater eksakt server-rekonstruksjon
        if eff_tol > 0 and self._prev_srv_recon is not None:
            skip_mask = grid.class_map == LEAF_SKIP
            if np.any(skip_mask):
                lanes_4d[:, skip_mask, :] = 0
                srv_recon_4d = orig_4d.copy()
                srv_recon_4d[:, skip_mask, :] = self._prev_srv_recon[None, skip_mask, :]
            else:
                srv_recon_4d = orig_4d
        else:
            srv_recon_4d = orig_4d

        self._prev_srv_recon = srv_recon_4d[-1].copy()
        srv_recon_concat = b"".join(srv_recon_4d[j].tobytes() for j in range(m))
        recon_crc = compute_crc32(srv_recon_concat)

        # Trekk ut CALM- og ACTIVE-symbolstrømmer og Huffman-kod separat
        calm_words, calm_raw_b = (
            _extract_class_words(lanes_4d, leaves, LEAF_CALM, self.bit_width, False)
            if self._use_calm
            else ([], 0)
        )
        act_words, act_raw_b = _extract_class_words(
            lanes_4d, leaves, LEAF_ACTIVE, self._act_bw, self._act_flat_8
        )

        calm_mode = MODE_KEEP_PREV
        calm_tbl = b""
        calm_data = b""
        calm_bits = 0
        c_uniq = c_sing = c_esc = c_chg = 0
        c_ent_bits = 0.0
        if calm_words:
            cres = self.calm_enc.encode_words(calm_words, actual_raw_bytes=calm_raw_b, compute_baseline=False)
            calm_mode = cres.update_mode
            calm_tbl = cres.delta_payload
            calm_data = cres.compressed_data
            calm_bits = cres.bit_count
            c_uniq = cres.unique_symbols
            c_sing = cres.singleton_count
            c_esc = cres.escaped_occurrences
            c_chg = cres.changed_symbol_count
            c_ent_bits = cres.entropy_bits_per_word * cres.word_count

        act_mode = MODE_KEEP_PREV
        act_tbl = b""
        act_data = b""
        act_bits = 0
        a_uniq = a_sing = a_esc = a_chg = 0
        a_ent_bits = 0.0
        if act_words:
            ares = self.act_enc.encode_words(act_words, actual_raw_bytes=act_raw_b, compute_baseline=False)
            act_mode = ares.update_mode
            act_tbl = ares.delta_payload
            act_data = ares.compressed_data
            act_bits = ares.bit_count
            a_uniq = ares.unique_symbols
            a_sing = ares.singleton_count
            a_esc = ares.escaped_occurrences
            a_chg = ares.changed_symbol_count
            a_ent_bits = ares.entropy_bits_per_word * ares.word_count

        enc_ms = (time.perf_counter() - t0) * 1000.0

        pkt = QuadBatchPacket(
            batch_id=bid,
            width=width,
            height=height,
            channels=channels,
            bit_width=self.bit_width,
            actual_frames=m,
            qt_mode=self.qt_mode,
            min_block=self.min_block,
            root_size=self.root_size,
            tol=eff_tol,
            act_update_mode=act_mode,
            calm_update_mode=calm_mode,
            tree_ser_mode=tree_ser_mode,
            temporal_diff=self.temporal_diff,
            escape_singletons=self.escape_singletons,
            recon_crc32=recon_crc,
            tree_payload=wire_tree,
            calm_tbl_payload=calm_tbl,
            calm_bit_count=calm_bits,
            calm_data=calm_data,
            act_tbl_payload=act_tbl,
            act_bit_count=act_bits,
            act_data=act_data,
        )
        wire = pack_quad_packet(pkt)

        self._decoded_evt.clear()
        send_framed_message(self._srv_conn, wire)
        if not self._decoded_evt.wait(timeout=30.0):
            raise TimeoutError("Tidsavbrudd ved venting på TCP-klientens quadtree-dekoding")
        if self._cli_err:
            raise RuntimeError(f"Klientfeil: {self._cli_err}")
        assert self._last_cli is not None
        recon_frames, dec_ms, kraft_max, crc_ok = self._last_cli

        orig_concat = b"".join(frames)
        cli_concat = b"".join(recon_frames)
        exact_lossless = orig_concat == cli_concat
        psnr_db, mae = compute_psnr_mae(orig_concat, cli_concat)

        total_bits = calm_bits + act_bits
        ent_bpb = (c_ent_bits + a_ent_bits) / max(1, raw_bytes)
        avg_l_bpb = total_bits / max(1, raw_bytes)

        tel = QuadBatchTelemetry(
            batch_id=bid,
            frame_start=f_start,
            frame_end=f_end,
            actual_frames=m,
            bit_width=self.bit_width,
            qt_mode=self.qt_mode,
            min_block=self.min_block,
            tol=eff_tol,
            width=width,
            height=height,
            channels=channels,
            temporal_diff=self.temporal_diff,
            escape_singletons=self.escape_singletons,
            raw_bytes=raw_bytes,
            header_bytes=HEADER_SIZE,
            tree_bytes=len(wire_tree),
            tree_ser_mode=tree_ser_mode,
            calm_table_bytes=len(calm_tbl),
            calm_data_bytes=len(calm_data),
            act_table_bytes=len(act_tbl),
            act_data_bytes=len(act_data),
            total_table_bytes=len(calm_tbl) + len(act_tbl),
            total_data_bytes=len(calm_data) + len(act_data),
            total_wire_bytes=len(wire),
            total_bits=total_bits,
            act_update_mode=act_mode,
            calm_update_mode=calm_mode,
            unique_symbols=c_uniq + a_uniq,
            singleton_count=c_sing + a_sing,
            escaped_occurrences=c_esc + a_esc,
            changed_symbol_count=c_chg + a_chg,
            entropy_bits_per_byte=ent_bpb,
            avg_len_bits_per_byte=avg_l_bpb,
            qt_stats=qt_stats,
            server_encode_ms=enc_ms,
            client_decode_ms=dec_ms,
            client_kraft_max=kraft_max,
            crc_ok=crc_ok,
            exact_lossless=exact_lossless,
            psnr_db=psnr_db,
            mae=mae,
        )
        return tel, recon_frames, grid

    def close(self) -> None:
        self._running = False
        for s in (self._srv_conn, self._cli_sock, self._listen_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._srv_conn = None
        self._cli_sock = None
        self._listen_sock = None
        if self._cli_thread is not None and self._cli_thread.is_alive():
            self._cli_thread.join(timeout=0.5)
        self._cli_thread = None


def run_quad_stream(
    frames: Sequence[bytes],
    width: int,
    height: int,
    channels: int,
    bit_width: int = 16,
    qt_mode: str = "dual",
    min_block: int = 4,
    calm_thresh: int = DEFAULT_CALM_THRESH,
    tol: int = 0,
    stability: float = 0.35,
    temporal_diff: bool = True,
    escape_singletons: bool = False,
    preset_key: str = "custom",
    source_name: str = "Video",
    keep_grids: bool = False,
) -> QuadBatchReport:
    """Strømmer alle bilder gjennom Quadtree + Batch-DCH over lokal TCP."""
    k = bit_width // 8
    session = QuadBatchStreamSession(
        bit_width=bit_width,
        qt_mode=qt_mode,
        min_block=min_block,
        calm_thresh=calm_thresh,
        tol=tol,
        stability=stability,
        temporal_diff=temporal_diff,
        escape_singletons=escape_singletons,
    )
    tels: List[QuadBatchTelemetry] = []
    grids: Optional[List[QuadtreeGrid]] = [] if keep_grids else None
    t0 = time.perf_counter()
    try:
        for i in range(0, len(frames), k):
            chunk = frames[i : i + k]
            tel, _recon, gr = session.process_batch(chunk, width, height, channels)
            tels.append(tel)
            if grids is not None:
                grids.append(gr)
    finally:
        session.close()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    act_modes = {MODE_KEEP_PREV: 0, MODE_DELTA_UPDATE: 0, MODE_FULL_TABLE: 0}
    tree_modes = {TREE_SER_KEEP: 0, TREE_SER_RAW: 0, TREE_SER_XOR_RLE: 0}
    for b in tels:
        act_modes[b.act_update_mode] = act_modes.get(b.act_update_mode, 0) + 1
        tree_modes[b.tree_ser_mode] = tree_modes.get(b.tree_ser_mode, 0) + 1

    exact_all = all(b.exact_lossless for b in tels)
    finite_psnr = [b.psnr_db for b in tels if math.isfinite(b.psnr_db)]
    avg_psnr = float("inf") if exact_all else (
        sum(finite_psnr) / len(finite_psnr) if finite_psnr else float("inf")
    )
    avg_mae = sum(b.mae * b.actual_frames for b in tels) / max(1, len(frames))
    events = detect_quad_change_events(tels)

    return QuadBatchReport(
        preset_key=preset_key,
        source_name=source_name,
        bit_width=bit_width,
        frames_per_batch=k,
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
        total_frames=len(frames),
        batches=tels,
        wall_time_ms=wall_ms,
        total_encode_ms=sum(b.server_encode_ms for b in tels),
        total_decode_ms=sum(b.client_decode_ms for b in tels),
        total_raw_bytes=sum(b.raw_bytes for b in tels),
        total_header_bytes=sum(b.header_bytes for b in tels),
        total_tree_bytes=sum(b.tree_bytes for b in tels),
        total_table_bytes=sum(b.total_table_bytes for b in tels),
        total_data_bytes=sum(b.total_data_bytes for b in tels),
        total_wire_bytes=sum(b.total_wire_bytes for b in tels),
        crc_failures=sum(1 for b in tels if not b.crc_ok),
        exact_lossless_all=exact_all,
        avg_psnr_db=avg_psnr,
        avg_mae=avg_mae,
        act_mode_counts=act_modes,
        tree_mode_counts=tree_modes,
        change_events=events,
        grids=grids,
    )
