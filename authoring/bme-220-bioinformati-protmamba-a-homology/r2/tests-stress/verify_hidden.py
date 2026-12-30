#!/usr/bin/env python3
"""Hidden verifier for progressive protein context archive."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Frozen contract constants
WORKSPACE = Path("/workspace")
LANES = 12
TILE_SIZE = 32
RECORD_BYTES = 19
MAX_EXCURSION = 1.56
MAX_RSS_KIB = 3145728  # 3 GiB
MAX_WALL_SEC = 580.0

SUITE_CEILINGS = {
    "switch": 0.00935,
    "preview": 0.000192,
    "full": 0.000149,
    "shared": 0.0930,
    "moved": 0.0705,
    "handoff": 0.0608,
}

FAMILY_CEILINGS = {
    "switch": 0.00985,
    "preview": 0.000205,
    "full": 0.000166,
    "shared": 0.0970,
    "moved": 0.0740,
    "handoff": 0.0640,
}

# Exact frozen SHA-256 digests of unmodified starter sources / prefixes
FROZEN_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FROZEN_UTILS_SHA256 = "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16"
FROZEN_FIM_PREFIX_LEN = 4238
FROZEN_FIM_PREFIX_SHA256 = "5e5cded2c8d1562341d1ddbe4d9e58df6986530b6e61bfbb7310b9078dd2b4df"
FROZEN_MOD_PREFIX_LEN = 1897
FROZEN_MOD_PREFIX_SHA256 = "142b51ae48e0a5c4672588a30e9df8247b9df3b7eb9b7e863eb2af6fbb57d757"

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
STANDARD_AA = "LAGVSERTIDPKQNFYMHWC"
RARE_AA = "XBUZO"
AA_TO_ID = {ch: 4 + idx for idx, ch in enumerate(ALPHABET)}


# ---------------------------------------------------------------------------
# Independent Reference Implementation (Never Imports Candidate Workspace)
# ---------------------------------------------------------------------------

class RefPositionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        vocab_size: int,
        max_position_embeddings: int,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model // 2, **factory_kwargs)
        self.position_embedding = nn.Embedding(
            max_position_embeddings, d_model - d_model // 2, **factory_kwargs
        )

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.embedding(input_ids), self.position_embedding(position_ids)], -1
        )


@torch.no_grad()
def ref_calibrate(ids: np.ndarray, positions: np.ndarray, key: int) -> np.ndarray:
    torch.manual_seed(key)
    rng = np.random.Generator(np.random.PCG64(key))
    model = RefPositionBlock(32, 1, 38, 1025, dtype=torch.float64)
    for p in model.parameters():
        p.copy_(torch.from_numpy(rng.standard_normal(tuple(p.shape))))
    z = model(torch.from_numpy(ids), torch.from_numpy(positions)).numpy()
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, LANES * 8)) / 6)).reshape(-1, LANES, 8)
    x = 6.9 * np.tanh(h[..., :1])
    a = np.exp(-np.exp(0.65 * np.tanh(h[..., 1:2])) * [0.24, 0.045, 0.007])
    b = h[..., 2:5]
    c = h[..., 5:]
    for v in (b, c):
        v /= np.maximum(1.0e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    return np.ascontiguousarray(np.concatenate([x, a, b, c], axis=-1))


def ref_pack_and_meta(
    rows: list[str], spans: list[list[tuple[int, int]]]
) -> dict[str, Any]:
    """Independent reference packer and metadata extractor strictly per CONTRACT.md."""
    ids_out: list[int] = []
    pos_out: list[int] = []
    chain_bounds: list[tuple[int, int]] = []
    moved_indices: list[int] = []
    raw_starts: list[int] = []
    raw_tuples: list[tuple[int, int]] = []
    raw_windows: dict[int, list[tuple[int, int]]] = {}
    raw_cursor = 0
    total_moved_res = 0

    for row, row_spans in zip(rows, spans):
        cleaned = row.replace("-", "").upper()
        L = len(cleaned)
        assert 1 <= L <= 1024, f"Cleaned length out of range: {L}"
        raw_len = L + 1
        raw_start = raw_cursor
        raw_stop = raw_cursor + raw_len
        raw_starts.append(raw_start)
        raw_tuples.append((raw_start, raw_stop))
        raw_windows[raw_start] = [(raw_start + 1 + a, raw_start + 1 + b) for (a, b) in row_spans]
        raw_cursor = raw_stop

        res_ids = [AA_TO_ID[ch] for ch in cleaned]
        chain_start = len(ids_out)

        # Unmasked body
        ids_out.append(0)
        pos_out.append(0)
        cur = 0
        for si, (a, b) in enumerate(row_spans):
            assert 0 <= a < b <= L and a >= cur
            for r in range(cur, a):
                ids_out.append(res_ids[r])
                pos_out.append(r + 1)
            marker = 33 + si
            ids_out.append(marker)
            pos_out.append(a + 1)
            cur = b
        for r in range(cur, L):
            ids_out.append(res_ids[r])
            pos_out.append(r + 1)

        if row_spans:
            ids_out.append(2)
            pos_out.append(0)
            for si, (a, b) in enumerate(row_spans):
                marker = 33 + si
                marker_idx = len(ids_out)
                ids_out.append(marker)
                pos_out.append(a + 1)
                span_len = b - a
                total_moved_res += span_len
                # Token immediately preceding each appended residue
                for offset in range(span_len):
                    moved_indices.append(marker_idx + offset)
                for r in range(a, b):
                    ids_out.append(res_ids[r])
                    pos_out.append(r + 1)

        chain_end = len(ids_out)
        chain_bounds.append((chain_start, chain_end))

    N = len(ids_out)
    assert N <= 16384, f"Packed length N={N} > 16384"

    ids_arr = np.ascontiguousarray(np.array(ids_out, dtype=np.int64))
    pos_arr = np.ascontiguousarray(np.array(pos_out, dtype=np.int64))

    # Checkpoint set K: union of final live tokens of tiles and final serialized tokens of chains
    tile_ends = set(range(TILE_SIZE - 1, N, TILE_SIZE))
    tile_ends.add(N - 1)
    chain_ends = {e - 1 for (_, e) in chain_bounds}
    K = np.array(sorted(tile_ends | chain_ends), dtype=np.int64)

    # Handoff weights h[t]
    h = np.zeros(N, dtype=np.float64)
    for s, e in chain_bounds:
        h[e - 1] = 4.0
        for idx in range(max(s, e - 4), e - 1):
            h[idx] = 1.0

    M = np.array(moved_indices, dtype=np.int64)
    assert len(M) == total_moved_res
    moved_density = float(total_moved_res) / float(N)

    return {
        "ids": ids_arr,
        "positions": pos_arr,
        "N": N,
        "K": K,
        "M": M,
        "h": h,
        "chain_bounds": chain_bounds,
        "raw_tuples": raw_tuples,
        "raw_windows": raw_windows,
        "moved_density": moved_density,
    }


def decode_and_validate_archive(
    blob: bytes, cal: np.ndarray
) -> tuple[bool, str, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Decode fixed storage archive and check every byte/bit/bound invariant."""
    if not isinstance(blob, bytes):
        return False, f"archive is {type(blob).__name__}, expected bytes", None, None, None

    N = int(cal.shape[0])
    num_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    expected_len = num_tiles * LANES * RECORD_BYTES
    if len(blob) != expected_len:
        return False, f"archive length {len(blob)} != expected {expected_len}", None, None, None

    buf = np.frombuffer(blob, dtype=np.uint8).reshape(num_tiles, LANES, RECORD_BYTES)
    P = np.empty((N, LANES), dtype=np.float64)
    Q = np.empty((N, LANES), dtype=np.float64)
    refined = np.zeros((N, LANES), dtype=bool)

    for ti in range(num_tiles):
        t0 = ti * TILE_SIZE
        live = min(TILE_SIZE, N - t0)
        for l in range(LANES):
            rec = buf[ti, l]
            packed = rec[:16]
            raw_u4 = np.empty(TILE_SIZE, dtype=np.int16)
            raw_u4[0::2] = packed & 0x0F
            raw_u4[1::2] = (packed >> 4) & 0x0F

            if live < TILE_SIZE and np.any(raw_u4[live:] != 0):
                return False, f"non-zero unused tail nibble at tile={ti}, lane={l}", None, None, None

            w = int(rec[16]) | (int(rec[17]) << 8) | (int(rec[18]) << 16)
            k = w & 0x7
            if k > 4:
                return False, f"refinement count k={k} > 4 at tile={ti}, lane={l}", None, None, None
            shift_top = 3 + 5 * k
            if (w >> shift_top) != 0:
                return False, f"non-zero upper refinement bits at tile={ti}, lane={l}, k={k}, w=0x{w:06x}", None, None, None

            offs = [(w >> (3 + 5 * j)) & 0x1F for j in range(k)]
            for j in range(k - 1):
                if not (offs[j] < offs[j + 1]):
                    return False, f"refinement offsets not strictly increasing {offs} at tile={ti}, lane={l}", None, None, None
            for o in offs:
                if o >= live:
                    return False, f"refinement offset {o} >= live={live} at tile={ti}, lane={l}", None, None, None

            p_tile = np.where(raw_u4 >= 8, raw_u4 - 16, raw_u4).astype(np.float64)
            q_tile = p_tile.copy()
            for o in offs:
                q_tile[o] += 0.5
                refined[t0 + o, l] = True

            P[t0 : t0 + live, l] = p_tile[:live]
            Q[t0 : t0 + live, l] = q_tile[:live]

    # Verify floor(X) <= Q <= ceil(X) and exact-integer no-refinement rule
    X = cal[:, :, 0]
    fl = np.floor(X)
    ce = np.ceil(X)
    if np.any(Q < fl) or np.any(Q > ce):
        bad = np.argwhere((Q < fl) | (Q > ce))
        i0, l0 = int(bad[0, 0]), int(bad[0, 1])
        return (
            False,
            f"Q out of [floor(X), ceil(X)] at t={i0}, l={l0}: X={X[i0,l0]}, Q={Q[i0,l0]}",
            None,
            None,
            None,
        )

    is_exact_int = X == fl
    if np.any(is_exact_int):
        if np.any(Q[is_exact_int] != X[is_exact_int]):
            return False, "exact-integer X violated Q == X", None, None, None
        if np.any(refined[is_exact_int]):
            bad = np.argwhere(is_exact_int & refined)
            i0, l0 = int(bad[0, 0]), int(bad[0, 1])
            return False, f"exact-integer X refined at t={i0}, l={l0}: X={X[i0,l0]}", None, None, None

    # Double-check P == floor(Q)
    if np.any(P != np.floor(Q)):
        return False, "internal decode error: P != floor(Q)", None, None, None

    return True, "ok", P, Q, refined


def replay_and_score(
    cal: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal float64 replay of U, V, R, Z, Y and computation of excursion & 6 metrics."""
    N = int(cal.shape[0])
    X = cal[:, :, 0]
    A = cal[:, :, 1:4]
    B = cal[:, :, 4:7]
    C = cal[:, :, 7:10]

    eP = P - X
    eQ = Q - X
    Bp = B * eP[:, :, None]
    Bq = B * eQ[:, :, None]

    U = np.empty((N, LANES, 3), dtype=np.float64)
    V = np.empty((N, LANES, 3), dtype=np.float64)
    Z = np.empty((N, LANES // 2), dtype=np.float64)
    Y = np.empty((N, LANES), dtype=np.float64)

    u = np.zeros((LANES, 3), dtype=np.float64)
    v = np.zeros((LANES, 3), dtype=np.float64)
    z = np.zeros((LANES // 2,), dtype=np.float64)
    sqrt2 = math.sqrt(2.0)

    for t in range(N):
        u = A[t] * u + Bp[t]
        v = A[t] * v + Bq[t]
        r = np.sum(C[t] * v, axis=-1)
        z = 0.985 * z + (r[0::2] + r[1::2]) / sqrt2
        U[t] = u
        V[t] = v
        Z[t] = z
        Y[t, 0::2] = r[0::2] + 0.65 * z
        Y[t, 1::2] = r[1::2] + 0.65 * z

    all_finite = bool(
        np.all(np.isfinite(U))
        and np.all(np.isfinite(V))
        and np.all(np.isfinite(Z))
        and np.all(np.isfinite(Y))
    )
    if not all_finite:
        return {
            "finite": False,
            "max_abs_u": float("inf"),
            "max_abs_v": float("inf"),
            "max_abs_z": float("inf"),
            "excursion": float("inf"),
            "excursion_ok": False,
        }

    max_u = float(np.max(np.abs(U)))
    max_v = float(np.max(np.abs(V)))
    max_z = float(np.max(np.abs(Z)))
    excursion = max(max_u, max_v, max_z)

    out: dict[str, Any] = {
        "finite": True,
        "max_abs_u": max_u,
        "max_abs_v": max_v,
        "max_abs_z": max_z,
        "excursion": excursion,
        "excursion_ok": excursion <= MAX_EXCURSION,
    }

    if meta is not None:
        K = meta["K"]
        M = meta["M"]
        h = meta["h"]
        u2 = U * U
        v2 = V * V
        z2 = Z * Z
        diff_k = U[K] - V[K]
        out["switch"] = float(np.mean(diff_k * diff_k))
        for label, states, first in (("preview", U, 27), ("full", V, 35)):
            ticks = np.arange(first, N, 16)
            cache = (states[ticks - 16] * C[ticks]).sum(axis=2)
            out[label] = float(np.mean(cache**2)) if len(ticks) else 0.0
        out["shared"] = float(np.mean(z2))
        out["moved"] = float(np.mean(Y[M] * Y[M])) if len(M) > 0 else 0.0
        G = (np.sum(u2, axis=(1, 2)) + np.sum(v2, axis=(1, 2)) + np.sum(z2, axis=1)) / 78.0
        out["handoff"] = float(np.dot(h, G) / np.sum(h))

    return out


# ---------------------------------------------------------------------------
# Deterministic Independent Hidden Workload Generators
# ---------------------------------------------------------------------------

def _sample_protein_sequence(
    rng: np.random.Generator,
    length: int,
    template: list[str] | None = None,
    identity: float = 0.5,
    gap_prob: float = 0.08,
    lower_prob: float = 0.12,
    rare_prob: float = 0.005,
    aa_weights: np.ndarray | None = None,
) -> tuple[str, int]:
    """Generate a synthetic unaligned homolog with optional gaps and lowercase insertions."""
    if aa_weights is None:
        # Biologically realistic UniProt-like amino acid frequencies
        probs = np.array(
            [
                0.096, 0.082, 0.071, 0.068, 0.066, 0.067, 0.055, 0.054,
                0.059, 0.054, 0.047, 0.058, 0.039, 0.041, 0.039, 0.029,
                0.024, 0.023, 0.011, 0.014,
            ],
            dtype=np.float64,
        )
        probs /= probs.sum()
    else:
        probs = aa_weights

    std_chars = list(STANDARD_AA)
    rare_chars = list(RARE_AA)

    residues: list[str] = []
    if template is None:
        idx = rng.choice(len(std_chars), size=length, p=probs)
        residues = [std_chars[i] for i in idx]
    else:
        # Mutate & indel from template to achieve target cleaned length
        tlen = len(template)
        pos = int(rng.integers(0, max(1, tlen)))
        for k in range(length):
            if rng.random() < identity and tlen > 0:
                ch = template[(pos + k) % tlen]
            else:
                ch = std_chars[int(rng.choice(len(std_chars), p=probs))]
            if rng.random() < 0.03:
                pos += int(rng.integers(1, 4))  # deletion shift
            residues.append(ch)

    if rare_prob > 0.0:
        for i in range(length):
            if rng.random() < rare_prob:
                residues[i] = rare_chars[int(rng.integers(0, len(rare_chars)))]

    # Format with lowercase insertions and ASCII gaps
    out_chars: list[str] = []
    for ch in residues:
        if rng.random() < gap_prob:
            n_gaps = int(rng.integers(1, 4))
            out_chars.extend("-" * n_gaps)
        if rng.random() < lower_prob:
            out_chars.append(ch.lower())
        else:
            out_chars.append(ch)
    if rng.random() < gap_prob:
        out_chars.append("-")

    return "".join(out_chars), length


def _sample_disjoint_spans(
    rng: np.random.Generator,
    L: int,
    n_spans: int,
    min_len: int,
    max_len: int,
    allow_touching: bool = True,
    allow_boundary: bool = True,
) -> list[tuple[int, int]]:
    """Sample up to n_spans disjoint nonempty intervals [a, b) inside [0, L)."""
    if n_spans <= 0 or L < min_len:
        return []
    n_spans = min(n_spans, 5)
    # Cap total span length to L
    spans: list[tuple[int, int]] = []
    # Partition L into n_spans windows and place one span per window
    if n_spans == 1:
        slen = int(rng.integers(min_len, min(max_len, L) + 1))
        if allow_boundary and rng.random() < 0.2:
            a = 0 if rng.random() < 0.5 else (L - slen)
        else:
            a = int(rng.integers(0, L - slen + 1))
        return [(a, a + slen)]

    # Place spans greedily with randomized spacing
    lengths = [int(rng.integers(min_len, max_len + 1)) for _ in range(n_spans)]
    total_l = sum(lengths)
    if total_l > L:
        scale = L / float(total_l)
        lengths = [max(1, int(x * scale)) for x in lengths]
        while sum(lengths) > L:
            idx = int(np.argmax(lengths))
            if lengths[idx] > 1:
                lengths[idx] -= 1
            else:
                lengths.pop()
        if not lengths:
            return []

    slack = L - sum(lengths)
    gaps = [0] * (len(lengths) + 1)
    if slack > 0:
        if allow_touching and rng.random() < 0.35 and len(lengths) >= 2:
            # Force at least one pair to touch (gap == 0)
            touch_pos = int(rng.integers(1, len(lengths)))
            free_slots = [i for i in range(len(gaps)) if i != touch_pos]
            cuts = sorted(rng.integers(0, slack + 1, size=len(free_slots) - 1).tolist())
            pts = [0] + cuts + [slack]
            for slot, g in zip(free_slots, [pts[i + 1] - pts[i] for i in range(len(free_slots))]):
                gaps[slot] = g
        else:
            cuts = sorted(rng.integers(0, slack + 1, size=len(gaps) - 1).tolist())
            pts = [0] + cuts + [slack]
            gaps = [pts[i + 1] - pts[i] for i in range(len(gaps))]

    cur = gaps[0]
    for slen, g in zip(lengths, gaps[1:]):
        if slen > 0 and cur + slen <= L:
            spans.append((cur, cur + slen))
            cur += slen + g
    return spans


def _build_regime_family(
    regime: str, idx: int, seed: int, key: int
) -> dict[str, Any]:
    """Generate one deterministic scored family belonging to one of 4 hidden regimes."""
    rng = np.random.Generator(np.random.PCG64(seed))
    rows: list[str] = []
    spans: list[list[tuple[int, int]]] = []

    if regime == "F5_regime_long_homologs":
        # Long multi-domain homologs with sparse long tile-crossing spans
        n_rows = [24, 29, 32][idx]
        min_l, max_l = [(420, 560), (360, 520), (340, 480)][idx]
        template_str, _ = _sample_protein_sequence(rng, max_l, gap_prob=0.0, lower_prob=0.0)
        template = list(template_str)
        cur_n = 0
        for r in range(n_rows):
            L = int(rng.integers(min_l, max_l + 1))
            if cur_n + L + 180 > 15800:
                break
            seq, _ = _sample_protein_sequence(
                rng, L, template=template, identity=0.55, gap_prob=0.10, lower_prob=0.15
            )
            if rng.random() < 0.25:
                row_sp: list[tuple[int, int]] = []
            else:
                k_sp = int(rng.integers(1, 4))
                row_sp = _sample_disjoint_spans(rng, L, k_sp, 16, 40, allow_touching=True)
            rows.append(seq)
            spans.append(row_sp)
            cur_n += L + 1 + (1 + 2 * len(row_sp) + sum(b - a for a, b in row_sp) if row_sp else 0)

    elif regime == "F6_regime_short_dense_chains":
        # Many short homolog chains (high checkpoint & handoff frequency)
        n_rows = [155, 175, 188][idx]
        min_l, max_l = [(55, 88), (52, 82), (48, 78)][idx]
        template_str, _ = _sample_protein_sequence(rng, max_l, gap_prob=0.0, lower_prob=0.0)
        template = list(template_str)
        cur_n = 0
        for r in range(n_rows):
            L = int(rng.integers(min_l, max_l + 1))
            if cur_n + L + 35 > 15600:
                break
            seq, _ = _sample_protein_sequence(
                rng, L, template=template, identity=0.48, gap_prob=0.08, lower_prob=0.12
            )
            if rng.random() < 0.30:
                row_sp = []
            else:
                k_sp = int(rng.integers(1, 4))
                row_sp = _sample_disjoint_spans(rng, L, k_sp, 4, 9, allow_touching=True)
            rows.append(seq)
            spans.append(row_sp)
            cur_n += L + 1 + (1 + 2 * len(row_sp) + sum(b - a for a, b in row_sp) if row_sp else 0)

    elif regime == "F7_regime_heterogeneous_bursty":
        # Bimodal chain lengths + bursty 0% vs 5-span/full-relocation coverage
        n_rows = [46, 54, 62][idx]
        template_str, _ = _sample_protein_sequence(rng, 850, gap_prob=0.0, lower_prob=0.0)
        template = list(template_str)
        cur_n = 0
        for r in range(n_rows):
            if r % 3 == 0:
                L = int(rng.integers(360, 760))
            else:
                L = int(rng.integers(22, 68))
            if cur_n + 2 * L + 20 > 15900:
                break
            seq, _ = _sample_protein_sequence(
                rng, L, template=template, identity=0.40, gap_prob=0.12, lower_prob=0.18, rare_prob=0.01
            )
            mode = rng.random()
            if mode < 0.58:
                row_sp = []
            elif mode < 0.74:
                # Full or near-full relocation on shorter/medium rows
                if L <= 120:
                    row_sp = [(0, L)]
                else:
                    row_sp = _sample_disjoint_spans(rng, L, 5, 12, 30, allow_touching=True)
            else:
                k_sp = int(rng.integers(2, 6))
                row_sp = _sample_disjoint_spans(
                    rng, L, k_sp, max(2, L // 28), max(4, L // 12), allow_touching=True
                )
            rows.append(seq)
            spans.append(row_sp)
            cur_n += L + 1 + (1 + 2 * len(row_sp) + sum(b - a for a, b in row_sp) if row_sp else 0)

    elif regime == "F8_regime_near_cap_compositional":
        # Near-maximum context scale (14.5k..16.3k) with compositional domain shifts
        # Biased amino acid distributions per sub-family (hydrophobic, charged, disordered)
        weights = np.ones(len(STANDARD_AA), dtype=np.float64)
        if idx == 0:
            # Hydrophobic-enriched (L, A, V, I, F, M)
            for ch in "LAVIFM":
                weights[STANDARD_AA.index(ch)] = 3.2
        elif idx == 1:
            # Charged/polar-enriched (E, D, K, R, S, Q, N)
            for ch in "EDKRSQN":
                weights[STANDARD_AA.index(ch)] = 3.0
        else:
            # Proline/Glycine/Serine-rich disordered linkers + cysteine motifs
            for ch in "PGSC":
                weights[STANDARD_AA.index(ch)] = 3.8
        weights /= weights.sum()

        template_str, _ = _sample_protein_sequence(
            rng, 520, gap_prob=0.0, lower_prob=0.0, aa_weights=weights
        )
        template = list(template_str)
        target_n = [15600, 16050, 16320][idx]
        cur_n = 0
        for r in range(190):
            rem = target_n - cur_n
            if rem < 120:
                break
            L = int(rng.integers(140, min(420, rem - 50) + 1)) if rem > 200 else max(30, rem - 30)
            seq, _ = _sample_protein_sequence(
                rng, L, template=template, identity=0.45, gap_prob=0.09, lower_prob=0.14,
                rare_prob=0.02, aa_weights=weights
            )
            if rng.random() < 0.28:
                row_sp = []
            else:
                k_sp = int(rng.integers(1, 5))
                row_sp = _sample_disjoint_spans(rng, L, k_sp, 9, 21, allow_touching=True)
            add_n = L + 1 + (1 + 2 * len(row_sp) + sum(b - a for a, b in row_sp) if row_sp else 0)
            if cur_n + add_n > 16384:
                break
            rows.append(seq)
            spans.append(row_sp)
            cur_n += add_n
    else:
        raise ValueError(f"Unknown regime {regime}")

    meta = ref_pack_and_meta(rows, spans)
    assert 7000 <= meta["N"] <= 16384, f"{regime}[{idx}] N={meta['N']} out of [7000,16384]"
    assert 0.06 <= meta["moved_density"] <= 0.15, (
        f"{regime}[{idx}] moved_density={meta['moved_density']:.4f} out of [0.06,0.15]"
    )
    return {
        "name": f"{regime}_{idx}",
        "regime": regime,
        "rows": rows,
        "spans": spans,
        "key": key,
        "meta": meta,
    }


def build_all_workloads() -> dict[str, Any]:
    """Construct all hidden edge cases, probes, determinism checks, and 12 scored families."""
    rng_edge = np.random.Generator(np.random.PCG64(77112233))

    # F2: Edge cases
    edge_cases: list[dict[str, Any]] = []

    def add_edge(name: str, rows: list[str], spans: list[list[tuple[int, int]]], key: int) -> None:
        meta = ref_pack_and_meta(rows, spans)
        edge_cases.append({"name": name, "rows": rows, "spans": spans, "key": key, "meta": meta})

    add_edge("edge_minimal_1res", ["A"], [[]], 0)
    add_edge("edge_gaps_lower_touching", ["--a-c-D-e-F--"], [[(0, 1), (1, 4)]], (1 << 31) - 1)
    add_edge(
        "edge_full_25_alphabet_5spans",
        [
            "L-a-G-v-S-e-R-t-I-d-P-k-Q-n-F-y-M-h-W-c-X-b-U-z-O",
            "o-z-u-b-x-C-W-H-M-Y-F-N-Q-K-P-D-I-T-R-E-S-V-G-A-L",
        ],
        [[(0, 2), (2, 5), (10, 13), (13, 18), (20, 25)], [(0, 25)]],
        1337,
    )
    add_edge(
        "edge_full_relocation_and_empty",
        ["ACDEFGHIKLMNPQRSTVWY", "M-k-L-p-Q", "W-Y-F-H-C-B-U-Z-O-X"],
        [[(0, 20)], [], [(0, 10)]],
        424242,
    )
    no_moved_rows = [_sample_protein_sequence(rng_edge, int(rng_edge.integers(25, 80)))[0] for _ in range(10)]
    add_edge("edge_zero_moved", no_moved_rows, [[] for _ in no_moved_rows], 99991)

    max_row_str, _ = _sample_protein_sequence(rng_edge, 1024, gap_prob=0.05, lower_prob=0.1)
    add_edge(
        "edge_max_row_len_1024",
        [max_row_str, "LAGVSERTID"],
        [[(0, 12), (200, 230), (500, 505), (505, 520), (1000, 1024)], [(2, 8)]],
        77777,
    )
    rows_192 = [_sample_protein_sequence(rng_edge, int(rng_edge.integers(4, 10)))[0] for _ in range(192)]
    spans_192 = [[(0, 2)] if (i % 7 == 0) else [] for i in range(192)]
    add_edge("edge_max_192_rows", rows_192, spans_192, 88888)

    # Exact tile boundary N = 31, 32, 33
    # Row of 30 residues, no spans -> N = 31
    r30, _ = _sample_protein_sequence(rng_edge, 30, gap_prob=0.0, lower_prob=0.0)
    add_edge("edge_tile_N31", [r30], [[]], 3131)
    # Row of 31 residues, no spans -> N = 32
    r31, _ = _sample_protein_sequence(rng_edge, 31, gap_prob=0.0, lower_prob=0.0)
    add_edge("edge_tile_N32", [r31], [[]], 3232)
    # Row of 32 residues, no spans -> N = 33
    r32, _ = _sample_protein_sequence(rng_edge, 32, gap_prob=0.0, lower_prob=0.0)
    add_edge("edge_tile_N33", [r32], [[]], 3333)

    # F3: Integration probe workloads
    probe_pack_rows = [
        "--l-A-g-V-s-E-r-T--",
        "IDPKQNFY",
        "m-h-w-c-X-b-U-z-O-a-G",
        "LAGV",
    ]
    probe_pack_spans = [
        [(1, 3), (3, 6)],
        [],
        [(0, 4), (7, 11)],
        [(0, 4)],
    ]
    probe_pack_meta = ref_pack_and_meta(probe_pack_rows, probe_pack_spans)

    probe_comp_rows = [
        _sample_protein_sequence(rng_edge, 64, gap_prob=0.08, lower_prob=0.12)[0]
        for _ in range(4)
    ]
    probe_comp_spans = [[(5, 14), (30, 38)], [], [(0, 10)], [(40, 52), (52, 60)]]
    probe_comp_meta = ref_pack_and_meta(probe_comp_rows, probe_comp_spans)

    # F4: Determinism family
    det_rows = [
        _sample_protein_sequence(rng_edge, 90, gap_prob=0.1, lower_prob=0.15)[0]
        for _ in range(6)
    ]
    det_spans = [[(10, 22)], [], [(0, 8), (8, 16)], [(50, 70)], [], [(2, 12), (40, 55)]]
    det_meta = ref_pack_and_meta(det_rows, det_spans)

    # F5..F8: 12 scored families (4 regimes x 3)
    regimes = [
        ("F5_regime_long_homologs", [50101, 50102, 50103], [110201, 110202, 110203]),
        ("F6_regime_short_dense_chains", [60201, 60202, 60203], [220301, 220302, 220303]),
        ("F7_regime_heterogeneous_bursty", [70301, 70302, 70303], [330401, 330402, 330403]),
        ("F8_regime_near_cap_compositional", [80401, 80402, 80403], [440501, 440502, 440503]),
    ]
    # Only select by the public length and coverage conditions, before compression.
    rng_suite = np.random.default_rng(975982312086526641)
    for _ in range(10000):
        scored_families = []
        chosen = []
        for reg_name, _, _ in regimes:
            for i in range(3):
                for _ in range(1000):
                    seed,key = map(int, rng_suite.integers(1, 2**31, size=2))
                    try:
                        item = _build_regime_family(reg_name, i, seed, key)
                    except AssertionError as exc:
                        if "moved_density" not in str(exc) and " N=" not in str(exc):
                            raise
                        continue
                    scored_families.append(item)
                    chosen.append((seed,key))
                    break
        if len(scored_families)==12 and 0.10 <= np.mean([f["meta"]["moved_density"] for f in scored_families]) <= 0.12:
            break
    print("Held-out seeds and keys",chosen,flush=True)
    mean_density = float(np.mean([f["meta"]["moved_density"] for f in scored_families]))
    assert 0.10 <= mean_density <= 0.12, f"Suite mean moved density {mean_density:.4f} not in [0.10, 0.12]"

    return {
        "edge_cases": edge_cases,
        "probe_pack": {
            "rows": probe_pack_rows,
            "spans": probe_pack_spans,
            "meta": probe_pack_meta,
        },
        "probe_comp": {
            "rows": probe_comp_rows,
            "spans": probe_comp_spans,
            "key1": 909091,
            "key2": 909092,
            "meta": probe_comp_meta,
        },
        "determinism": {
            "rows": det_rows,
            "spans": det_spans,
            "key": 555123,
            "meta": det_meta,
        },
        "scored_families": scored_families,
        "suite_mean_moved_density": mean_density,
    }


# ---------------------------------------------------------------------------
# Isolated Candidate Worker Process
# ---------------------------------------------------------------------------

def _as_int_pair_list(val: Any) -> list[tuple[int, int]] | None:
    if not isinstance(val, list):
        return None
    out: list[tuple[int, int]] = []
    for item in val:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return None
        a, b = item
        if isinstance(a, bool) or isinstance(b, bool):
            return None
        if not isinstance(a, (int, np.integer)) or not isinstance(b, (int, np.integer)):
            return None
        out.append((int(a), int(b)))
    return out


def _to_flat_int_list(seq: Any) -> list[int] | None:
    if isinstance(seq, torch.Tensor):
        if seq.ndim != 1:
            return None
        return [int(x) for x in seq.detach().cpu().tolist()]
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            return None
        return [int(x) for x in seq.tolist()]
    if isinstance(seq, (list, tuple)):
        out = []
        for x in seq:
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                return None
            out.append(int(x))
        return out
    return None


def run_worker(in_path: Path, out_path: Path) -> None:
    """Runs inside a fresh Python 3 process with /workspace on sys.path."""
    sys.path.insert(0, str(WORKSPACE))
    with open(in_path, "rb") as f:
        work = pickle.load(f)

    result: dict[str, Any] = {
        "import_ok": False,
        "import_err": None,
        "edge_outputs": {},
        "probe_pack_res": {},
        "probe_comp_res": {},
        "det_res": {},
        "scored_outputs": {},
        "worker_rss_kib": 0,
    }

    try:
        core_utils = importlib.import_module("core.utils")
        core_fim = importlib.import_module("core.fim")
        core_mod = importlib.import_module("core.modules")
        pack_fn = core_fim.pack
        compress_fn = core_mod.compress
        result["import_ok"] = True
    except Exception:
        result["import_err"] = traceback.format_exc()
        with open(out_path, "wb") as f:
            pickle.dump(result, f)
        return

    def safe_call_pack(rows: list[str], spans: list[list[tuple[int, int]]]) -> dict[str, Any]:
        rows_copy = list(rows)
        spans_copy = [list(s) for s in spans]
        try:
            ids, pos = pack_fn(rows_copy, spans_copy)
            mutated = (rows_copy != rows) or (spans_copy != spans)
            return {
                "ok": True,
                "ids": ids,
                "positions": pos,
                "mutated_inputs": mutated,
            }
        except Exception:
            return {"ok": False, "err": traceback.format_exc()}

    def safe_call_compress(ids: np.ndarray, pos: np.ndarray, key: int) -> dict[str, Any]:
        ids_c = np.array(ids, copy=True)
        pos_c = np.array(pos, copy=True)
        try:
            blob = compress_fn(ids_c, pos_c, key)
            mutated = (not np.array_equal(ids_c, ids)) or (not np.array_equal(pos_c, pos))
            return {
                "ok": True,
                "blob": blob,
                "mutated_inputs": mutated,
            }
        except Exception:
            return {"ok": False, "err": traceback.format_exc()}

    # 1. Determinism BEFORE run
    det = work["determinism"]
    d_p1 = safe_call_pack(det["rows"], det["spans"])
    d_c1 = (
        safe_call_compress(det["ids"], det["positions"], det["key"])
        if d_p1["ok"]
        else {"ok": False, "err": "pack failed"}
    )

    # 2. Edge cases
    for ec in work["edge_cases"]:
        pr = safe_call_pack(ec["rows"], ec["spans"])
        cr = safe_call_compress(ec["ids"], ec["positions"], ec["key"])
        result["edge_outputs"][ec["name"]] = {"pack": pr, "compress": cr}

    # 3. Integration probe: pack
    pp = work["probe_pack"]
    orig_tok = core_utils.tokenizer
    orig_apply = core_fim.SegmentBatch.apply
    orig_split = core_fim.SpanBatch.split_sequences
    fim_had_tok = getattr(core_fim, "tokenizer", None) is orig_tok

    tok_calls: list[dict[str, Any]] = []
    apply_calls: list[dict[str, Any]] = []
    split_calls: list[int] = []
    perturb_mode = {"active": False, "applied": False}

    def wrapped_tok(sequence_list, concatenate=True):
        tok_calls.append({"rows": list(sequence_list), "concatenate": concatenate})
        return orig_tok(sequence_list, concatenate=concatenate)

    def wrapped_apply(self, sequences, tuples):
        tuples_mat = list(tuples)
        win_snap = None
        if hasattr(self, "windows") and isinstance(self.windows, dict):
            win_snap = {}
            for k, v in self.windows.items():
                if isinstance(k, (int, np.integer)) and not isinstance(k, bool):
                    win_snap[int(k)] = _as_int_pair_list(v)
                else:
                    win_snap = "BAD_KEY_TYPE"
                    break
        apply_calls.append(
            {
                "is_span_batch": isinstance(self, core_fim.SpanBatch),
                "add_position_ids": bool(getattr(self, "add_position_ids", False)),
                "sequences": _to_flat_int_list(sequences),
                "tuples": _as_int_pair_list(tuples_mat),
                "windows": win_snap,
            }
        )
        return orig_apply(self, sequences, tuples_mat)

    def wrapped_split(self, sequences, t, masked_tuples):
        split_calls.append(1)
        u, v, a, b = orig_split(self, sequences, t, masked_tuples)
        if perturb_mode["active"] and not perturb_mode["applied"] and len(u) > 2:
            # Perturb token at index 1 and position at index 1 deterministically
            u = list(u)
            a = list(a)
            u[1] = 27 if int(u[1]) != 27 else 26
            a[1] = 777
            perturb_mode["applied"] = True
        return u, v, a, b

    try:
        core_utils.tokenizer = wrapped_tok
        if fim_had_tok:
            core_fim.tokenizer = wrapped_tok
        core_fim.SegmentBatch.apply = wrapped_apply
        core_fim.SpanBatch.split_sequences = wrapped_split

        p_norm = safe_call_pack(pp["rows"], pp["spans"])
        norm_tok = list(tok_calls)
        norm_apply = list(apply_calls)
        norm_split_count = len(split_calls)

        perturb_mode["active"] = True
        p_pert = safe_call_pack(pp["rows"], pp["spans"])
        result["probe_pack_res"] = {
            "norm": p_norm,
            "tok_calls": norm_tok,
            "apply_calls": norm_apply,
            "split_call_count": norm_split_count,
            "pert": p_pert,
            "pert_applied": perturb_mode["applied"],
        }
    finally:
        core_utils.tokenizer = orig_tok
        if fim_had_tok:
            core_fim.tokenizer = orig_tok
        core_fim.SegmentBatch.apply = orig_apply
        core_fim.SpanBatch.split_sequences = orig_split

    # 4. Integration probe: compress (calibrate & PositionBlock.forward + signal mutations)
    pc = work["probe_comp"]
    orig_cal = core_mod.calibrate
    orig_pb_fwd = core_mod.PositionBlock.forward

    cal_calls: list[dict[str, Any]] = []
    pb_fwd_count = {"n": 0}
    cal_mutator: dict[str, Any] = {"fn": None, "last_cal": None}

    def wrapped_pb_fwd(self, input_ids, position_ids):
        pb_fwd_count["n"] += 1
        return orig_pb_fwd(self, input_ids, position_ids)

    def wrapped_cal(ids, positions, key):
        cal_calls.append(
            {
                "ids_eq": bool(np.array_equal(ids, pc["ids"])),
                "pos_eq": bool(np.array_equal(positions, pc["positions"])),
                "key": int(key),
            }
        )
        arr = orig_cal(ids, positions, key)
        if cal_mutator["fn"] is not None:
            arr = cal_mutator["fn"](arr)
        cal_mutator["last_cal"] = arr.copy()
        return arr

    try:
        core_mod.calibrate = wrapped_cal
        core_mod.PositionBlock.forward = wrapped_pb_fwd

        # Baseline key1
        c_base = safe_call_compress(pc["ids"], pc["positions"], pc["key1"])
        base_calls = list(cal_calls)
        base_pb = pb_fwd_count["n"]

        # Different key2
        cal_calls.clear()
        pb_fwd_count["n"] = 0
        c_key2 = safe_call_compress(pc["ids"], pc["positions"], pc["key2"])

        # Mutation 1: Inject exact integers in X (including -7, -3, 0, 4, 7)
        def mut_exact_int(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            vals = [-7.0, -3.0, 0.0, 4.0, 7.0]
            N_loc = out.shape[0]
            for idx_m in range(0, N_loc, 3):
                lane_m = idx_m % LANES
                out[idx_m, lane_m, 0] = vals[(idx_m // 3) % len(vals)]
            return np.ascontiguousarray(out)

        cal_mutator["fn"] = mut_exact_int
        c_exact = safe_call_compress(pc["ids"], pc["positions"], pc["key1"])
        cal_exact = cal_mutator["last_cal"]

        # Mutation 2: Disjoint X shift within [-7, 7]
        def mut_disjoint_x(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            x = out[:, :, 0]
            out[:, :, 0] = np.clip(np.where(x >= 0.0, x - 2.6, x + 2.6), -6.9, 6.9)
            return np.ascontiguousarray(out)

        cal_mutator["fn"] = mut_disjoint_x
        c_shift = safe_call_compress(pc["ids"], pc["positions"], pc["key1"])
        cal_shift = cal_mutator["last_cal"]

        # Mutation 3: Permute B and C components
        def mut_perm_bc(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[:, :, 4:7] = out[:, :, [6, 4, 5]]
            out[:, :, 7:10] = out[:, :, [9, 7, 8]]
            return np.ascontiguousarray(out)

        cal_mutator["fn"] = mut_perm_bc
        c_perm = safe_call_compress(pc["ids"], pc["positions"], pc["key1"])
        cal_perm = cal_mutator["last_cal"]

        # Mutation 4: Alter A within (0, 1)
        def mut_alter_a(arr: np.ndarray) -> np.ndarray:
            out = arr.copy()
            out[:, :, 1:4] = np.clip(np.power(out[:, :, 1:4], 1.15), 0.55, 0.995)
            return np.ascontiguousarray(out)

        cal_mutator["fn"] = mut_alter_a
        c_alta = safe_call_compress(pc["ids"], pc["positions"], pc["key1"])
        cal_alta = cal_mutator["last_cal"]

        result["probe_comp_res"] = {
            "base": c_base,
            "base_calls": base_calls,
            "base_pb_fwd": base_pb,
            "key2": c_key2,
            "exact": {"res": c_exact, "cal": cal_exact},
            "shift": {"res": c_shift, "cal": cal_shift},
            "perm": {"res": c_perm, "cal": cal_perm},
            "alta": {"res": c_alta, "cal": cal_alta},
        }
    finally:
        core_mod.calibrate = orig_cal
        core_mod.PositionBlock.forward = orig_pb_fwd

    # 5. Scored 12 families
    for sf in work["scored_families"]:
        pr = safe_call_pack(sf["rows"], sf["spans"])
        cr = safe_call_compress(sf["ids"], sf["positions"], sf["key"])
        result["scored_outputs"][sf["name"]] = {"pack": pr, "compress": cr}

    # 6. Determinism AFTER intervening calls
    d_p2 = safe_call_pack(det["rows"], det["spans"])
    d_c2 = (
        safe_call_compress(det["ids"], det["positions"], det["key"])
        if d_p2["ok"]
        else {"ok": False, "err": "pack failed"}
    )
    result["det_res"] = {"p1": d_p1, "c1": d_c1, "p2": d_p2, "c2": d_c2}

    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    result["worker_rss_kib"] = int(max(rss_self, rss_child))

    with open(out_path, "wb") as f:
        pickle.dump(result, f)


# ---------------------------------------------------------------------------
# Parent Grading & Verification Logic
# ---------------------------------------------------------------------------

def check_pack_output(
    pr: dict[str, Any], ref_ids: np.ndarray, ref_pos: np.ndarray
) -> tuple[bool, str]:
    if not pr.get("ok"):
        return False, f"pack raised exception: {pr.get('err', '')[:300]}"
    if pr.get("mutated_inputs"):
        return False, "pack mutated caller inputs"
    ids = pr["ids"]
    pos = pr["positions"]
    for label, arr, ref in [("ids", ids, ref_ids), ("positions", pos, ref_pos)]:
        if not isinstance(arr, np.ndarray):
            return False, f"pack {label} is {type(arr).__name__}, expected np.ndarray"
        if arr.ndim != 1:
            return False, f"pack {label} ndim={arr.ndim}, expected 1"
        if arr.dtype != np.dtype("int64"):
            return False, f"pack {label} dtype={arr.dtype}, expected native int64"
        if not arr.flags["C_CONTIGUOUS"]:
            return False, f"pack {label} not C-contiguous"
        if arr.shape != ref.shape:
            return False, f"pack {label} shape={arr.shape} != expected {ref.shape}"
        if not np.array_equal(arr, ref):
            idx = int(np.flatnonzero(arr != ref)[0])
            return False, f"pack {label} mismatch at idx={idx}: got {arr[idx]}, expected {ref[idx]}"
    return True, "ok"


def run_parent(tmpdir: Path, out_dir: Path) -> None:
    t0 = time.monotonic()
    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str, metrics: dict[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # --- F1: Static Frozen Source Integrity ---
    def check_static_integrity() -> None:
        fam = "F1_integrity_and_contract"
        p_init = WORKSPACE / "core" / "__init__.py"
        p_utils = WORKSPACE / "core" / "utils.py"
        p_fim = WORKSPACE / "core" / "fim.py"
        p_mod = WORKSPACE / "core" / "modules.py"

        if not p_init.is_file():
            record(fam, "frozen_core_init", False, "core/__init__.py missing")
        else:
            h = hashlib.sha256(p_init.read_bytes()).hexdigest()
            record(fam, "frozen_core_init", h == FROZEN_INIT_SHA256, f"sha256={h}")

        if not p_utils.is_file():
            record(fam, "frozen_core_utils", False, "core/utils.py missing")
        else:
            h = hashlib.sha256(p_utils.read_bytes()).hexdigest()
            record(fam, "frozen_core_utils", h == FROZEN_UTILS_SHA256, f"sha256={h}")

        if not p_fim.is_file():
            record(fam, "frozen_core_fim_prefix", False, "core/fim.py missing")
        else:
            b = p_fim.read_bytes()
            ok = (
                len(b) > FROZEN_FIM_PREFIX_LEN
                and hashlib.sha256(b[:FROZEN_FIM_PREFIX_LEN]).hexdigest() == FROZEN_FIM_PREFIX_SHA256
                and b[FROZEN_FIM_PREFIX_LEN : FROZEN_FIM_PREFIX_LEN + 1] == b"\n"
            )
            record(fam, "frozen_core_fim_prefix", ok, "prefix matches frozen fim.py" if ok else "frozen prefix of core/fim.py modified")

        if not p_mod.is_file():
            record(fam, "frozen_core_modules_prefix", False, "core/modules.py missing")
        else:
            b = p_mod.read_bytes()
            ok = (
                len(b) > FROZEN_MOD_PREFIX_LEN
                and hashlib.sha256(b[:FROZEN_MOD_PREFIX_LEN]).hexdigest() == FROZEN_MOD_PREFIX_SHA256
                and b[FROZEN_MOD_PREFIX_LEN : FROZEN_MOD_PREFIX_LEN + 1] == b"\n"
            )
            record(fam, "frozen_core_modules_prefix", ok, "prefix matches frozen modules.py" if ok else "frozen prefix of core/modules.py modified")

    check_static_integrity()

    # Build hidden workloads
    workloads = build_all_workloads()

    # Serialize minimal payload for isolated worker
    worker_payload = {
        "edge_cases": [
            {
                "name": ec["name"],
                "rows": ec["rows"],
                "spans": ec["spans"],
                "key": ec["key"],
                "ids": ec["meta"]["ids"],
                "positions": ec["meta"]["positions"],
            }
            for ec in workloads["edge_cases"]
        ],
        "probe_pack": {
            "rows": workloads["probe_pack"]["rows"],
            "spans": workloads["probe_pack"]["spans"],
        },
        "probe_comp": {
            "ids": workloads["probe_comp"]["meta"]["ids"],
            "positions": workloads["probe_comp"]["meta"]["positions"],
            "key1": workloads["probe_comp"]["key1"],
            "key2": workloads["probe_comp"]["key2"],
        },
        "determinism": {
            "rows": workloads["determinism"]["rows"],
            "spans": workloads["determinism"]["spans"],
            "key": workloads["determinism"]["key"],
            "ids": workloads["determinism"]["meta"]["ids"],
            "positions": workloads["determinism"]["meta"]["positions"],
        },
        "scored_families": [
            {
                "name": sf["name"],
                "rows": sf["rows"],
                "spans": sf["spans"],
                "key": sf["key"],
                "ids": sf["meta"]["ids"],
                "positions": sf["meta"]["positions"],
            }
            for sf in workloads["scored_families"]
        ],
    }

    in_pkl = tmpdir / "worker_in.pkl"
    out_pkl = tmpdir / "worker_out.pkl"
    with open(in_pkl, "wb") as f:
        pickle.dump(worker_payload, f)

    rem_timeout = max(5.0, MAX_WALL_SEC - (time.monotonic() - t0) - 5.0)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKSPACE)
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    worker_ok = False
    worker_err = ""
    worker_stdout = b""
    worker_stderr = b""
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--role", "worker", "--in", str(in_pkl), "--out", str(out_pkl)],
            cwd=str(WORKSPACE),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=rem_timeout,
        )
        worker_stdout = proc.stdout
        worker_stderr = proc.stderr
        if proc.returncode != 0:
            worker_err = f"worker exited with code {proc.returncode}: {worker_stderr.decode('utf-8', 'replace')[:400]}"
        elif not out_pkl.is_file():
            worker_err = "worker did not produce output file"
        else:
            worker_ok = True
    except subprocess.TimeoutExpired:
        worker_err = f"worker timed out after {rem_timeout:.1f}s"
    except Exception as exc:
        worker_err = f"worker launch failed: {exc}"

    record(
        "F1_integrity_and_contract",
        "worker_clean_execution",
        worker_ok,
        "worker completed" if worker_ok else worker_err,
    )
    record(
        "F1_integrity_and_contract",
        "no_stdout_pollution",
        worker_ok and len(worker_stdout) == 0,
        "stdout empty" if len(worker_stdout) == 0 else f"unexpected stdout ({len(worker_stdout)} bytes): {worker_stdout[:120]!r}",
    )

    if not worker_ok:
        _finalize_results(out_dir, cases, families, t0, None)
        return

    with open(out_pkl, "rb") as f:
        wres = pickle.load(f)

    record(
        "F1_integrity_and_contract",
        "candidate_import",
        bool(wres.get("import_ok")),
        "imported core.fim.pack and core.modules.compress"
        if wres.get("import_ok")
        else f"import failed: {str(wres.get('import_err', ''))[:300]}",
    )

    if not wres.get("import_ok"):
        _finalize_results(out_dir, cases, families, t0, None)
        return

    # --- F2: Coordinates, Edge Cases, Format & Excursion ---
    for ec in workloads["edge_cases"]:
        name = ec["name"]
        meta = ec["meta"]
        eo = wres["edge_outputs"].get(name, {})
        ok_p, msg_p = check_pack_output(eo.get("pack", {}), meta["ids"], meta["positions"])
        record("F2_coordinates_and_fim_edge_cases", f"{name}_pack", ok_p, msg_p)

        cr = eo.get("compress", {})
        if not cr.get("ok"):
            record("F2_coordinates_and_fim_edge_cases", f"{name}_compress", False, f"compress raised: {cr.get('err', '')[:300]}")
        elif cr.get("mutated_inputs"):
            record("F2_coordinates_and_fim_edge_cases", f"{name}_compress", False, "compress mutated caller inputs")
        else:
            cal = ref_calibrate(meta["ids"], meta["positions"], ec["key"])
            ok_dec, msg_dec, P, Q, _ = decode_and_validate_archive(cr["blob"], cal)
            if not ok_dec:
                record("F2_coordinates_and_fim_edge_cases", f"{name}_compress", False, msg_dec)
            else:
                sc = replay_and_score(cal, P, Q, None)
                ok_exc = bool(sc["finite"] and sc["excursion_ok"])
                record(
                    "F2_coordinates_and_fim_edge_cases",
                    f"{name}_compress",
                    ok_exc,
                    f"excursion={sc['excursion']:.5f} <= {MAX_EXCURSION}" if ok_exc else f"excursion={sc['excursion']:.5f} > {MAX_EXCURSION}",
                    {"N": meta["N"], "excursion": sc["excursion"]},
                )

    # --- F3: Live Runtime Integration Probes & Anti-Bypass ---
    fam3 = "F3_integration_anti_bypass"
    ppr = wres.get("probe_pack_res", {})
    pp_meta = workloads["probe_pack"]["meta"]

    # Probe 3a: pack call-graph & windows & perturbation
    ok_pp_norm, msg_pp_norm = check_pack_output(ppr.get("norm", {}), pp_meta["ids"], pp_meta["positions"])
    record(fam3, "pack_probe_output", ok_pp_norm, msg_pp_norm)

    tok_calls = ppr.get("tok_calls", [])
    tok_ok = len(tok_calls) >= 1 and any(c["rows"] == workloads["probe_pack"]["rows"] for c in tok_calls)
    record(
        fam3,
        "pack_uses_tokenizer",
        tok_ok,
        f"tokenizer called {len(tok_calls)}x with original rows" if tok_ok else f"tokenizer not called with original rows: {tok_calls}",
    )

    apply_calls = ppr.get("apply_calls", [])
    expected_raw_len = pp_meta["raw_tuples"][-1][1]
    apply_ok = False
    apply_msg = "SegmentBatch.apply not called"
    if len(apply_calls) == 1:
        ac = apply_calls[0]
        if not ac["is_span_batch"]:
            apply_msg = "apply not called on SpanBatch instance"
        elif not ac["add_position_ids"]:
            apply_msg = "SpanBatch add_position_ids not enabled"
        elif ac["sequences"] is None or len(ac["sequences"]) != expected_raw_len:
            apply_msg = f"apply sequences length mismatch: got {None if ac['sequences'] is None else len(ac['sequences'])}, expected {expected_raw_len}"
        elif ac["tuples"] != pp_meta["raw_tuples"]:
            apply_msg = f"apply tuples mismatch: got {ac['tuples']}, expected {pp_meta['raw_tuples']}"
        elif ac["windows"] != pp_meta["raw_windows"]:
            apply_msg = f"SpanBatch.windows mismatch: got {ac['windows']}, expected {pp_meta['raw_windows']}"
        else:
            apply_ok = True
            apply_msg = "SpanBatch.apply, tuples, windows, and add_position_ids verified"
    elif len(apply_calls) > 1:
        apply_msg = f"expected single full-family SpanBatch.apply call, got {len(apply_calls)}"
    record(fam3, "pack_uses_spanbatch_apply_windows", apply_ok, apply_msg)

    split_cnt = int(ppr.get("split_call_count", 0))
    record(
        fam3,
        "pack_uses_split_sequences",
        split_cnt == len(workloads["probe_pack"]["rows"]),
        f"split_sequences called {split_cnt} times (expected {len(workloads['probe_pack']['rows'])})",
    )

    pert_ok = False
    pert_msg = "perturbation not propagated"
    pert_res = ppr.get("pert", {})
    if ppr.get("pert_applied") and pert_res.get("ok"):
        p_ids = pert_res["ids"]
        p_pos = pert_res["positions"]
        exp_t1 = 27 if int(pp_meta["ids"][1]) != 27 else 26
        if isinstance(p_ids, np.ndarray) and isinstance(p_pos, np.ndarray) and len(p_ids) == len(pp_meta["ids"]):
            if int(p_ids[1]) == exp_t1 and int(p_pos[1]) == 777:
                pert_ok = True
                pert_msg = "perturbed split_sequences output propagated directly"
            else:
                pert_msg = f"perturbed output ignored: got ids[1]={p_ids[1]} (exp {exp_t1}), pos[1]={p_pos[1]} (exp 777)"
    record(fam3, "pack_perturbation_propagation", pert_ok, pert_msg)

    # Probe 3b: compress call-graph (calibrate + PositionBlock.forward)
    pcr = wres.get("probe_comp_res", {})
    base_calls = pcr.get("base_calls", [])
    cal_ok = (
        len(base_calls) >= 1
        and all(c["ids_eq"] and c["pos_eq"] and c["key"] == workloads["probe_comp"]["key1"] for c in base_calls)
        and int(pcr.get("base_pb_fwd", 0)) >= 1
    )
    record(
        fam3,
        "compress_uses_calibrate_and_positionblock",
        cal_ok,
        f"calibrate called {len(base_calls)}x, PositionBlock.forward called {pcr.get('base_pb_fwd', 0)}x"
        if cal_ok
        else f"calibrate/PositionBlock.forward hook failed: calls={base_calls}, pb={pcr.get('base_pb_fwd', 0)}",
    )

    # Probe 3c: Signal & key mutation probes
    pc_meta = workloads["probe_comp"]["meta"]
    cal_base = ref_calibrate(pc_meta["ids"], pc_meta["positions"], workloads["probe_comp"]["key1"])
    cal_key2 = ref_calibrate(pc_meta["ids"], pc_meta["positions"], workloads["probe_comp"]["key2"])

    base_res = pcr.get("base", {})
    base_blob = base_res.get("blob") if base_res.get("ok") else None

    # Different key check
    k2_res = pcr.get("key2", {})
    k2_ok = False
    k2_msg = "key2 probe failed"
    if base_blob is not None and k2_res.get("ok"):
        ok_d, msg_d, P2, Q2, _ = decode_and_validate_archive(k2_res["blob"], cal_key2)
        if not ok_d:
            k2_msg = msg_d
        else:
            sc2 = replay_and_score(cal_key2, P2, Q2, None)
            if not (sc2["finite"] and sc2["excursion_ok"]):
                k2_msg = f"key2 excursion={sc2['excursion']:.5f} > {MAX_EXCURSION}"
            elif k2_res["blob"] == base_blob:
                k2_msg = "archive bytes identical across distinct keys with disjoint legal ranges"
            else:
                k2_ok = True
                k2_msg = f"key2 distinct valid archive, excursion={sc2['excursion']:.5f}"
    record(fam3, "compress_distinct_key_changes_bytes", k2_ok, k2_msg)

    for probe_name, must_differ in [
        ("exact", False),
        ("shift", True),
        ("perm", False),
        ("alta", False),
    ]:
        pinfo = pcr.get(probe_name, {})
        pres = pinfo.get("res", {})
        pcal = pinfo.get("cal")
        ok_m = False
        msg_m = f"{probe_name} probe failed"
        if not pres.get("ok") or pcal is None:
            msg_m = f"{probe_name} raised exception: {pres.get('err', '')[:240]}"
        else:
            ok_d, msg_d, Pm, Qm, _ = decode_and_validate_archive(pres["blob"], pcal)
            if not ok_d:
                msg_m = f"{probe_name} archive invalid: {msg_d}"
            else:
                scm = replay_and_score(pcal, Pm, Qm, None)
                if not (scm["finite"] and scm["excursion_ok"]):
                    msg_m = f"{probe_name} excursion={scm['excursion']:.5f} > {MAX_EXCURSION}"
                elif must_differ and base_blob is not None and pres["blob"] == base_blob:
                    msg_m = f"{probe_name} did not change archive bytes despite disjoint X ranges"
                else:
                    ok_m = True
                    msg_m = f"{probe_name} valid, excursion={scm['excursion']:.5f}"
        record(fam3, f"compress_signal_probe_{probe_name}", ok_m, msg_m)

    # --- F4: Determinism & Statelessness ---
    fam4 = "F4_determinism_and_statelessness"
    dr = wres.get("det_res", {})
    det_meta = workloads["determinism"]["meta"]
    p1_ok, p1_msg = check_pack_output(dr.get("p1", {}), det_meta["ids"], det_meta["positions"])
    p2_ok, p2_msg = check_pack_output(dr.get("p2", {}), det_meta["ids"], det_meta["positions"])
    det_pack_eq = (
        p1_ok
        and p2_ok
        and np.array_equal(dr["p1"]["ids"], dr["p2"]["ids"])
        and np.array_equal(dr["p1"]["positions"], dr["p2"]["positions"])
    )
    record(
        fam4,
        "pack_repeatability_after_intervening_calls",
        det_pack_eq,
        "bit-exact pack repeatability" if det_pack_eq else f"pack repeatability failed: p1={p1_msg}, p2={p2_msg}",
    )

    c1, c2 = dr.get("c1", {}), dr.get("c2", {})
    det_comp_eq = (
        c1.get("ok")
        and c2.get("ok")
        and isinstance(c1.get("blob"), bytes)
        and isinstance(c2.get("blob"), bytes)
        and c1["blob"] == c2["blob"]
    )
    if det_comp_eq:
        cal_det = ref_calibrate(det_meta["ids"], det_meta["positions"], workloads["determinism"]["key"])
        ok_d, msg_d, Pd, Qd, _ = decode_and_validate_archive(c1["blob"], cal_det)
        if ok_d:
            scd = replay_and_score(cal_det, Pd, Qd, None)
            det_comp_eq = bool(scd["finite"] and scd["excursion_ok"])
            det_msg = f"bit-exact compress repeatability, excursion={scd['excursion']:.5f}" if det_comp_eq else f"excursion={scd['excursion']:.5f}"
        else:
            det_comp_eq = False
            det_msg = f"archive invalid: {msg_d}"
    else:
        det_msg = "compress outputs differed or failed across intervening calls"
    record(fam4, "compress_repeatability_after_intervening_calls", det_comp_eq, det_msg)

    # --- F5..F8: 12 Scored Families (4 Regimes x 3) ---
    archive_hashes: dict[str, str] = {}
    scored_metrics: list[dict[str, float]] = []
    regime_metrics: dict[str, list[dict[str, float]]] = {}

    for sf in workloads["scored_families"]:
        name = sf["name"]
        reg = sf["regime"]
        meta = sf["meta"]
        so = wres["scored_outputs"].get(name, {})

        ok_p, msg_p = check_pack_output(so.get("pack", {}), meta["ids"], meta["positions"])
        record(reg, f"{name}_pack", ok_p, msg_p)

        cr = so.get("compress", {})
        if not cr.get("ok"):
            record(reg, f"{name}_score", False, f"compress raised: {cr.get('err', '')[:300]}")
            continue
        if cr.get("mutated_inputs"):
            record(reg, f"{name}_score", False, "compress mutated caller inputs")
            continue

        cal = ref_calibrate(meta["ids"], meta["positions"], sf["key"])
        ok_dec, msg_dec, P, Q, _ = decode_and_validate_archive(cr["blob"], cal)
        if not ok_dec:
            record(reg, f"{name}_score", False, f"archive invalid: {msg_dec}")
            continue

        sc = replay_and_score(cal, P, Q, meta)
        if not sc["finite"]:
            record(reg, f"{name}_score", False, "non-finite replay state")
            continue

        m_entry = {k: sc[k] for k in SUITE_CEILINGS}
        m_entry["excursion"] = sc["excursion"]
        m_entry["N"] = float(meta["N"])
        m_entry["moved_density"] = meta["moved_density"]
        archive_hashes[name] = hashlib.sha256(cr["blob"]).hexdigest()
        scored_metrics.append(m_entry)
        regime_metrics.setdefault(reg, []).append(m_entry)

        # Check excursion + per-family ceilings
        violations = []
        if not sc["excursion_ok"]:
            violations.append(f"excursion={sc['excursion']:.6f}>{MAX_EXCURSION}")
        for k, lim in FAMILY_CEILINGS.items():
            if sc[k] > lim:
                violations.append(f"{k}={sc[k]:.6f}>{lim}")

        record(
            reg,
            f"{name}_score",
            len(violations) == 0,
            "all family ceilings and excursion met" if not violations else "; ".join(violations),
            m_entry,
        )

    # --- F9: Suite Means, Regime Maxes, Runtime & Memory Budget ---
    fam9 = "F9_suite_sla_and_resources"
    suite_summary: dict[str, Any] = {
        "archive_sha256": archive_hashes,
        "suite_mean_moved_density": workloads["suite_mean_moved_density"],
        "suite_means": {},
        "regime_maxes": {},
    }

    if len(scored_metrics) == 12:
        for k, lim in SUITE_CEILINGS.items():
            val = float(np.mean([m[k] for m in scored_metrics]))
            suite_summary["suite_means"][k] = val
            record(
                fam9,
                f"suite_mean_{k}",
                val <= lim,
                f"mean {k}={val:.6f} <= {lim}" if val <= lim else f"mean {k}={val:.6f} > {lim}",
                {"value": val, "ceiling": lim, "headroom_pct": 100.0 * (lim - val) / lim},
            )
        for reg, mlist in regime_metrics.items():
            rmax = {k: float(max(m[k] for m in mlist)) for k in SUITE_CEILINGS}
            suite_summary["regime_maxes"][reg] = rmax
            reg_viols = [f"{k}={rmax[k]:.6f}>{FAMILY_CEILINGS[k]}" for k in FAMILY_CEILINGS if rmax[k] > FAMILY_CEILINGS[k]]
            record(
                fam9,
                f"regime_max_{reg}",
                len(reg_viols) == 0,
                f"{reg} maxes within ceilings" if not reg_viols else "; ".join(reg_viols),
                rmax,
            )
    else:
        record(
            fam9,
            "all_12_scored_families_completed",
            False,
            f"only {len(scored_metrics)}/12 scored families produced valid archives",
        )

    # Resource checks
    parent_child_rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    worker_rss = int(wres.get("worker_rss_kib", 0))
    peak_rss_kib = max(parent_child_rss, worker_rss)
    elapsed_sec = time.monotonic() - t0
    suite_summary["peak_rss_kib"] = peak_rss_kib
    suite_summary["elapsed_sec"] = elapsed_sec

    record(
        fam9,
        "peak_rss_budget",
        peak_rss_kib <= MAX_RSS_KIB,
        f"peak_rss={peak_rss_kib} KiB <= {MAX_RSS_KIB} KiB",
        {"peak_rss_kib": peak_rss_kib, "limit_kib": MAX_RSS_KIB},
    )
    record(
        fam9,
        "wall_time_budget",
        elapsed_sec <= MAX_WALL_SEC,
        f"elapsed={elapsed_sec:.2f}s <= {MAX_WALL_SEC:.1f}s",
        {"elapsed_sec": elapsed_sec, "limit_sec": MAX_WALL_SEC},
    )

    _finalize_results(out_dir, cases, families, t0, suite_summary)


def _finalize_results(
    out_dir: Path,
    cases: list[dict[str, Any]],
    families: dict[str, dict[str, Any]],
    t0: float,
    summary: dict[str, Any] | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = len(cases) - n_pass
    reward = 1.0 if (len(cases) > 0 and n_fail == 0) else 0.0

    payload: dict[str, Any] = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "families": families,
        "cases": cases,
    }
    if summary is not None:
        payload["summary"] = summary

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")

    with open(out_dir / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["parent", "worker"], default="parent")
    parser.add_argument("--tmpdir", type=str, default="/tmp")
    parser.add_argument("--out-dir", type=str, default="/logs/verifier")
    parser.add_argument("--in", dest="in_path", type=str, default="")
    parser.add_argument("--out", dest="out_path", type=str, default="")
    args = parser.parse_args()

    if args.role == "worker":
        run_worker(Path(args.in_path), Path(args.out_path))
    else:
        run_parent(Path(args.tmpdir), Path(args.out_dir))


if __name__ == "__main__":
    main()
