"""
Binær TCP-protokoll (DHVQ — Delta Huffman Video Quadtree) for strømming av
8-, 16-, 32- og 64-bits quadtree-partisjonerte bilde-batches.

Fast 52-byte big-endian header (`>4sIHHBBBBBBBBIIIIIIII`):
  Offset  Størrelse  Felt
  0       4 B        magic: b"DHVQ"
  4       4 B        batch_id (uint32)
  8       2 B        width (uint16)
  10      2 B        height (uint16)
  12      1 B        channels (uint8: 1 eller 3)
  13      1 B        bit_width (uint8: 8, 16, 32, 64)
  14      1 B        actual_frames (uint8: 1..bit_width//8)
  15      1 B        qt_mode (uint8: 0=flat, 1=skip, 2=dual, 3=hybrid)
  16      1 B        min_block (uint8: 2, 4, 8, 16)
  17      1 B        root_size (uint8: standard 32)
  18      1 B        tol (uint8: 0=100% tapsfri, >0=nær-tapsfri terskel)
  19      1 B        flags:
                       bits 0..1 = active_update_mode (0=KEEP, 1=DELTA, 2=FULL)
                       bits 2..3 = calm_update_mode   (0=KEEP, 1=DELTA, 2=FULL)
                       bits 4..5 = tree_ser_mode      (0=KEEP, 1=RAW, 2=XOR_RLE)
                       bit 6     = temporal_diff
                       bit 7     = escape_singletons
  20      4 B        recon_crc32 (uint32: CRC32 over eksakte rekonstruerte bilder;
                       identisk med originalbildene når tol == 0!)
  24      4 B        tree_len (uint32)
  28      4 B        calm_tbl_len (uint32)
  32      4 B        calm_bit_count (uint32)
  36      4 B        calm_data_len (uint32)
  40      4 B        act_tbl_len (uint32)
  44      4 B        act_bit_count (uint32)
  48      4 B        act_data_len (uint32)
  ---------------------------------------------------------------
  Header total: 52 bytes
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
import struct
from typing import Optional
import zlib

import numpy as np

MAGIC = b"DHVQ"
HEADER_FMT = ">4sIHHBBBBBBBBIIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 52 bytes

FLAG_TEMPORAL_DIFF = 0x40
FLAG_ESCAPE_SINGLETONS = 0x80


@dataclass
class QuadBatchPacket:
    batch_id: int
    width: int
    height: int
    channels: int
    bit_width: int
    actual_frames: int
    qt_mode: int
    min_block: int
    root_size: int
    tol: int
    act_update_mode: int
    calm_update_mode: int
    tree_ser_mode: int
    temporal_diff: bool
    escape_singletons: bool
    recon_crc32: int
    tree_payload: bytes
    calm_tbl_payload: bytes
    calm_bit_count: int
    calm_data: bytes
    act_tbl_payload: bytes
    act_bit_count: int
    act_data: bytes

    @property
    def header_bytes(self) -> int:
        return HEADER_SIZE

    @property
    def total_table_bytes(self) -> int:
        return len(self.calm_tbl_payload) + len(self.act_tbl_payload)

    @property
    def total_data_bytes(self) -> int:
        return len(self.calm_data) + len(self.act_data)

    @property
    def total_wire_bytes(self) -> int:
        return (
            HEADER_SIZE
            + len(self.tree_payload)
            + len(self.calm_tbl_payload)
            + len(self.calm_data)
            + len(self.act_tbl_payload)
            + len(self.act_data)
        )


def pack_quad_packet(pkt: QuadBatchPacket) -> bytes:
    flags = (
        (pkt.act_update_mode & 0x03)
        | ((pkt.calm_update_mode & 0x03) << 2)
        | ((pkt.tree_ser_mode & 0x03) << 4)
        | (FLAG_TEMPORAL_DIFF if pkt.temporal_diff else 0)
        | (FLAG_ESCAPE_SINGLETONS if pkt.escape_singletons else 0)
    )
    hdr = struct.pack(
        HEADER_FMT,
        MAGIC,
        pkt.batch_id,
        pkt.width,
        pkt.height,
        pkt.channels,
        pkt.bit_width,
        pkt.actual_frames,
        pkt.qt_mode,
        pkt.min_block,
        pkt.root_size,
        pkt.tol,
        flags,
        pkt.recon_crc32 & 0xFFFFFFFF,
        len(pkt.tree_payload),
        len(pkt.calm_tbl_payload),
        pkt.calm_bit_count,
        len(pkt.calm_data),
        len(pkt.act_tbl_payload),
        pkt.act_bit_count,
        len(pkt.act_data),
    )
    return (
        hdr
        + pkt.tree_payload
        + pkt.calm_tbl_payload
        + pkt.calm_data
        + pkt.act_tbl_payload
        + pkt.act_data
    )


def unpack_quad_packet(raw: bytes) -> QuadBatchPacket:
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"DHVQ-pakke for kort: {len(raw)} < {HEADER_SIZE}")
    (
        magic,
        batch_id,
        width,
        height,
        channels,
        bit_width,
        actual_frames,
        qt_mode,
        min_block,
        root_size,
        tol,
        flags,
        recon_crc32,
        tree_len,
        calm_tbl_len,
        calm_bit_count,
        calm_data_len,
        act_tbl_len,
        act_bit_count,
        act_data_len,
    ) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])

    if magic != MAGIC:
        raise ValueError(f"Ugyldig magic: {magic!r}")
    expected = (
        HEADER_SIZE
        + tree_len
        + calm_tbl_len
        + calm_data_len
        + act_tbl_len
        + act_data_len
    )
    if len(raw) != expected:
        raise ValueError(f"DHVQ-pakkelengde stemmer ikke: {len(raw)} != {expected}")

    p = HEADER_SIZE
    tree_p = raw[p : p + tree_len]
    p += tree_len
    ct_p = raw[p : p + calm_tbl_len]
    p += calm_tbl_len
    cd_p = raw[p : p + calm_data_len]
    p += calm_data_len
    at_p = raw[p : p + act_tbl_len]
    p += act_tbl_len
    ad_p = raw[p : p + act_data_len]

    return QuadBatchPacket(
        batch_id=batch_id,
        width=width,
        height=height,
        channels=channels,
        bit_width=bit_width,
        actual_frames=actual_frames,
        qt_mode=qt_mode,
        min_block=min_block,
        root_size=root_size,
        tol=tol,
        act_update_mode=flags & 0x03,
        calm_update_mode=(flags >> 2) & 0x03,
        tree_ser_mode=(flags >> 4) & 0x03,
        temporal_diff=bool(flags & FLAG_TEMPORAL_DIFF),
        escape_singletons=bool(flags & FLAG_ESCAPE_SINGLETONS),
        recon_crc32=recon_crc32,
        tree_payload=tree_p,
        calm_tbl_payload=ct_p,
        calm_bit_count=calm_bit_count,
        calm_data=cd_p,
        act_tbl_payload=at_p,
        act_bit_count=act_bit_count,
        act_data=ad_p,
    )


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def temporal_diff_encode(curr: bytes, prev: Optional[bytes]) -> bytes:
    if prev is None or len(prev) != len(curr):
        return curr
    a = np.frombuffer(curr, dtype=np.uint8)
    b = np.frombuffer(prev, dtype=np.uint8)
    return np.subtract(a, b, dtype=np.uint8).tobytes()


def temporal_diff_decode(residual: bytes, prev: Optional[bytes]) -> bytes:
    if prev is None or len(prev) != len(residual):
        return residual
    a = np.frombuffer(prev, dtype=np.uint8)
    b = np.frombuffer(residual, dtype=np.uint8)
    return np.add(a, b, dtype=np.uint8).tobytes()


def send_framed_message(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_framed_message(sock: socket.socket) -> Optional[bytes]:
    hdr = _recv_exact(sock, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    if length == 0:
        return b""
    return _recv_exact(sock, length)
