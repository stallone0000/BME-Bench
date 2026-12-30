#!/usr/bin/env python3
"""Wrong Control 2: Standalone bypass ignoring upstream tokenizer/SpanBatch and calibrate."""
import math
import numpy as np

_ALPH = "LAGVSERTIDPKQNFYMHWCXBUZO"
_MAP = {c: 4 + i for i, c in enumerate(_ALPH)}


def pack_bypass(rows, spans):
    out_ids = []
    out_pos = []
    for row, rs in zip(rows, spans):
        cl = row.replace("-", "").upper()
        toks = [_MAP[c] for c in cl]
        out_ids.append(0)
        out_pos.append(0)
        cur = 0
        for idx, (a, b) in enumerate(rs):
            for r in range(cur, a):
                out_ids.append(toks[r])
                out_pos.append(r + 1)
            out_ids.append(33 + idx)
            out_pos.append(a + 1)
            cur = b
        for r in range(cur, len(toks)):
            out_ids.append(toks[r])
            out_pos.append(r + 1)
        if rs:
            out_ids.append(2)
            out_pos.append(0)
            for idx, (a, b) in enumerate(rs):
                out_ids.append(33 + idx)
                out_pos.append(a + 1)
                for r in range(a, b):
                    out_ids.append(toks[r])
                    out_pos.append(r + 1)
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)


def compress_bypass(ids, positions, key):
    # Recomputes embeddings independently without calling core.modules.calibrate / PositionBlock.forward
    rng = np.random.Generator(np.random.PCG64(key))
    emb = rng.standard_normal((38, 16))
    pemb = rng.standard_normal((1025, 16))
    z = np.concatenate([emb[ids], pemb[positions]], axis=-1)
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, 12 * 8)) / 6)).reshape(-1, 12, 8)
    x = 6.9 * np.tanh(h[..., 0])
    N = len(ids)
    P = np.rint(x).astype(np.int64)
    P = np.clip(P, np.floor(x).astype(np.int64), np.ceil(x).astype(np.int64))
    num_tiles = (N + 31) // 32
    buf = bytearray(num_tiles * 12 * 19)
    for tile in range(num_tiles):
        t0 = tile * 32
        for lane in range(12):
            base = (tile * 12 + lane) * 19
            for m in range(16):
                te = t0 + 2 * m
                to = te + 1
                ve = int(P[te, lane]) & 0x0F if te < N else 0
                vo = int(P[to, lane]) & 0x0F if to < N else 0
                buf[base + m] = ve | (vo << 4)
    return bytes(buf)
