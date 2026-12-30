#!/usr/bin/env python3
"""Hidden verifier for protein context archive task."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Ensure workspace is first on import path
WORKSPACE = pathlib.Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

RESULTS_PATH = pathlib.Path(os.environ.get("VERIFIER_RESULTS_JSON", "/logs/verifier/results.json"))
REWARD_PATH = pathlib.Path(os.environ.get("VERIFIER_REWARD_TXT", "/logs/verifier/reward.txt"))

# Frozen file expectations from starter workspace
FROZEN_FULL = {
    "core/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "core/utils.py": (2289, "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16"),
}
FROZEN_PREFIX = {
    "core/fim.py": (4239, "62cdcca62c2d354a76d8e7e4ecf9389979acf2eea41f510bb1d2653d79b25763"),
    "core/modules.py": (1898, "651915892913d361132a2e8df4ff18c3d699844a60331fa07bd1f7be71be1dd5"),
}

AA_ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
AA_STANDARD = "LAGVSERTIDPKQNFYMHWC"
AA_RARE = "XBUZO"
AA_TO_ID = {ch: 4 + i for i, ch in enumerate(AA_ALPHABET)}

LANES = 12
TILE_SIZE = 32
LANE_TILE_BYTES = 19
MAX_EXCURSION = 1.56
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 580.0

SUITE_CEILINGS = {
    "switch": 0.00295,
    "preview": 0.0675,
    "full": 0.0533,
    "shared": 0.0375,
    "moved": 0.0350,
    "handoff": 0.0396,
}

FAMILY_CEILINGS = {
    "switch": 0.00315,
    "preview": 0.0695,
    "full": 0.0546,
    "shared": 0.0385,
    "moved": 0.0360,
    "handoff": 0.0418,
}


# ---------------------------------------------------------------------------
# Independent Reference Implementations (Packer, Decoder, Float64 Replay)
# ---------------------------------------------------------------------------

def ref_pack(rows: List[str], spans: List[List[Tuple[int, int]]]) -> Dict[str, Any]:
    """Independent reference implementation of sequence packing & index maps."""
    assert 1 <= len(rows) <= 192, f"Invalid row count {len(rows)}"
    assert len(spans) == len(rows), "spans length mismatch"

    all_ids: List[int] = []
    all_pos: List[int] = []
    handoff_idx: List[int] = []
    moved_prev_idx: List[int] = []
    expected_windows: Dict[int, List[Tuple[int, int]]] = {}
    raw_starts: List[int] = []
    raw_ids = []
    raw_cursor = 0
    total_moved = 0

    for r_idx, (raw_row, row_spans) in enumerate(zip(rows, spans)):
        cleaned = raw_row.replace("-", "").upper()
        L = len(cleaned)
        assert 1 <= L <= 1024, f"Row {r_idx} cleaned length {L} out of [1, 1024]"
        assert 0 <= len(row_spans) <= 5, f"Row {r_idx} span count {len(row_spans)} > 5"

        raw_starts.append(raw_cursor)
        win_list: List[Tuple[int, int]] = []
        prev_b = 0
        for a, b in row_spans:
            assert 0 <= a < b <= L, f"Invalid span {(a, b)} for L={L}"
            assert a >= prev_b, f"Unsorted/overlapping spans {(a, b)} after {prev_b}"
            prev_b = b
            win_list.append((raw_cursor + 1 + a, raw_cursor + 1 + b))
            total_moved += (b - a)
        expected_windows[raw_cursor] = win_list
        raw_cursor += 1 + L

        toks = [AA_TO_ID[ch] for ch in cleaned]
        raw_ids.extend([0]+toks)
        body_ids = [0]
        body_pos = [0]
        app_ids: List[int] = []
        app_pos: List[int] = []

        cur = 0
        for sp_i, (a, b) in enumerate(row_spans):
            mask_id = 33 + sp_i
            for i in range(cur, a):
                body_ids.append(toks[i])
                body_pos.append(i + 1)
            body_ids.append(mask_id)
            body_pos.append(a + 1)

            app_ids.append(mask_id)
            app_pos.append(a + 1)
            for i in range(a, b):
                app_ids.append(toks[i])
                app_pos.append(i + 1)
            cur = b

        for i in range(cur, L):
            body_ids.append(toks[i])
            body_pos.append(i + 1)

        if len(row_spans) > 0:
            body_ids.append(2)
            body_pos.append(0)

        row_base = len(all_ids)
        app_base = row_base + len(body_ids)
        # Track moved_prev_idx directly from span blocks
        p = app_base
        for a, b in row_spans:
            span_len = b - a
            # p is marker; p+1 .. p+span_len are appended residues
            # token immediately before each appended residue is p .. p+span_len-1
            for k in range(span_len):
                moved_prev_idx.append(p + k)
            p += 1 + span_len

        all_ids.extend(body_ids)
        all_ids.extend(app_ids)
        all_pos.extend(body_pos)
        all_pos.extend(app_pos)
        handoff_idx.append(len(all_ids) - 1)

    ids_arr = np.asarray(all_ids, dtype=np.int64)
    pos_arr = np.asarray(all_pos, dtype=np.int64)
    N = len(ids_arr)
    assert N <= 16384, f"Packed length {N} exceeds 16384"

    # Cross-check moved_prev_idx & handoff_idx from serialized token stream alone
    stream_handoff = [t - 1 for t in range(1, N) if ids_arr[t] == 0] + [N - 1]
    assert stream_handoff == handoff_idx, "Internal cross-check failed: handoff_idx"

    stream_moved_prev: List[int] = []
    in_appended = False
    for t in range(N):
        tok = int(ids_arr[t])
        if tok == 0:
            in_appended = False
        elif tok == 2:
            in_appended = True
        elif in_appended and 4 <= tok <= 28:
            stream_moved_prev.append(t - 1)
    assert stream_moved_prev == moved_prev_idx, "Internal cross-check failed: moved_prev_idx"

    return {
        "ids": ids_arr,
        "positions": pos_arr,
        "N": N,
        "num_rows": len(rows),
        "total_moved": total_moved,
        "density": total_moved / float(N),
        "handoff_idx": np.asarray(handoff_idx, dtype=np.int64),
        "moved_prev_idx": np.asarray(moved_prev_idx, dtype=np.int64),
        "expected_windows": expected_windows,
        "raw_starts": raw_starts,
        "raw_ids": raw_ids,
    }


def decode_and_validate_archive(blob: Any, X: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Strictly decode and validate archive bytes against X (N, 12)."""
    if type(blob) is not bytes:
        return None, f"compress must return exact Python bytes, got {type(blob).__name__}"

    N, lanes = X.shape
    if lanes != LANES:
        return None, f"Internal error: X lanes {lanes} != {LANES}"
    n_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    expected_bytes = n_tiles * LANES * LANE_TILE_BYTES
    if len(blob) != expected_bytes:
        return None, f"Archive length {len(blob)} != expected {expected_bytes} for N={N}"

    raw = np.frombuffer(blob, dtype=np.uint8).reshape(n_tiles, LANES, LANE_TILE_BYTES)

    # Signed 4-bit two's complement nibbles: even -> low nibble, odd -> high nibble
    nib_bytes = raw[:, :, :16]
    lo = (nib_bytes & 0x0F).astype(np.int16)
    hi = ((nib_bytes >> 4) & 0x0F).astype(np.int16)
    nib = np.empty((n_tiles, LANES, TILE_SIZE), dtype=np.int16)
    nib[:, :, 0::2] = lo
    nib[:, :, 1::2] = hi
    signed = np.where(nib >= 8, nib - 16, nib)

    # Little-endian 24-bit unsigned word in bytes 16..18
    word = (
        raw[:, :, 16].astype(np.uint32)
        | (raw[:, :, 17].astype(np.uint32) << 8)
        | (raw[:, :, 18].astype(np.uint32) << 16)
    )
    k = word & 0x7
    if np.any(k > 4):
        bad = np.argwhere(k > 4)[0]
        return None, f"Invalid refinement count k={int(k[bad[0], bad[1]])} > 4 at tile={bad[0]}, lane={bad[1]}"

    # All bits at and above 3 + 5*k must be zero
    shifts = (3 + 5 * k).astype(np.uint32)
    high_bits = word >> shifts
    if np.any(high_bits != 0):
        bad = np.argwhere(high_bits != 0)[0]
        t_i, l_i = int(bad[0]), int(bad[1])
        return None, (
            f"Non-zero reserved bits above 3+5k at tile={t_i}, lane={l_i}, "
            f"k={int(k[t_i, l_i])}, word=0x{int(word[t_i, l_i]):06x}"
        )

    # Extract strictly increasing refinement offsets
    ref_mask = np.zeros((n_tiles, LANES, TILE_SIZE), dtype=bool)
    prev_off = np.full((n_tiles, LANES), -1, dtype=np.int32)
    tile_idx_grid, lane_idx_grid = np.meshgrid(
        np.arange(n_tiles, dtype=np.int64),
        np.arange(LANES, dtype=np.int64),
        indexing="ij",
    )
    for j in range(4):
        active = k > j
        if not np.any(active):
            continue
        off_j = ((word >> (3 + 5 * j)) & 0x1F).astype(np.int32)
        if j > 0:
            not_inc = active & (off_j <= prev_off)
            if np.any(not_inc):
                bad = np.argwhere(not_inc)[0]
                t_i, l_i = int(bad[0]), int(bad[1])
                return None, (
                    f"Refinement offsets not strictly increasing at tile={t_i}, lane={l_i}: "
                    f"prev={int(prev_off[t_i, l_i])}, curr={int(off_j[t_i, l_i])}"
                )
        ref_mask[tile_idx_grid[active], lane_idx_grid[active], off_j[active]] = True
        prev_off = np.where(active, off_j, prev_off)

    signed_flat = signed.transpose(0, 2, 1).reshape(n_tiles * TILE_SIZE, LANES)
    ref_flat = ref_mask.transpose(0, 2, 1).reshape(n_tiles * TILE_SIZE, LANES)

    # Unused tail offsets must have zero nibbles and no refinements
    if n_tiles * TILE_SIZE > N:
        if np.any(signed_flat[N:] != 0):
            bad = np.argwhere(signed_flat[N:] != 0)[0]
            return None, f"Non-zero nibble in unused tail offset t={N + int(bad[0])}, lane={int(bad[1])}"
        if np.any(ref_flat[N:]):
            bad = np.argwhere(ref_flat[N:])[0]
            return None, f"Refinement set on unused tail offset t={N + int(bad[0])}, lane={int(bad[1])}"

    signed_live = signed_flat[:N]
    ref_live = ref_flat[:N]
    Q = signed_live.astype(np.float64) + 0.5 * ref_live.astype(np.float64)

    fx = np.floor(X)
    cx = np.ceil(X)
    out_of_bounds = (Q < fx) | (Q > cx)
    if np.any(out_of_bounds):
        bad = np.argwhere(out_of_bounds)[0]
        t_i, l_i = int(bad[0]), int(bad[1])
        return None, (
            f"Decoded Q out of [floor(X), ceil(X)] at t={t_i}, lane={l_i}: "
            f"X={X[t_i, l_i]:.6f}, Q={Q[t_i, l_i]:.1f}"
        )

    is_int = X == fx
    if np.any(is_int):
        bad_val = is_int & (Q != X)
        if np.any(bad_val):
            bad = np.argwhere(bad_val)[0]
            t_i, l_i = int(bad[0]), int(bad[1])
            return None, f"Integer X={X[t_i, l_i]:.1f} decoded as Q={Q[t_i, l_i]:.1f} at t={t_i}, lane={l_i}"
        bad_ref = is_int & ref_live
        if np.any(bad_ref):
            bad = np.argwhere(bad_ref)[0]
            t_i, l_i = int(bad[0]), int(bad[1])
            return None, f"Integer X={X[t_i, l_i]:.1f} illegally refined at t={t_i}, lane={l_i}"

    return Q, None


def evaluate_replay(
    cal: np.ndarray,
    Q: np.ndarray,
    moved_prev_idx: np.ndarray,
    handoff_idx: np.ndarray,
) -> Dict[str, float]:
    """Compare both decoder precisions and the six shared downstream channels."""
    n = len(Q)
    preview_and_full = np.stack([np.floor(Q), Q], axis=1)
    drive = (preview_and_full - cal[:, None, :, 0])[..., None] * cal[:, None, :, 4:7]
    for t in range(1, n):
        drive[t] += cal[t, :, 1:4] * drive[t-1]
    read = (drive[:, 1] * cal[:, :, 7:10]).sum(-1)
    shared = (read[:, 0::2] + read[:, 1::2]) / np.sqrt(2.)
    for t in range(1, n):
        shared[t] += .985 * shared[t-1]
    moved = read[moved_prev_idx] + .65 * shared[moved_prev_idx].repeat(2, axis=1)
    energy = np.square(drive)
    joint = np.square(shared)
    per_token = (energy.sum((1, 2, 3)) + joint.sum(1)) / 78
    tail = np.zeros(n)
    first = 0
    for last in handoff_idx:
        tail[max(first, last-3):last] = 1
        tail[last] = 4
        first = last+1
    checkpoints = (np.arange(n) % 32 == 31) | (tail == 4)
    return {
        "switch": float(np.square(drive[checkpoints,0]-drive[checkpoints,1]).mean()),
        "finite": bool(np.isfinite(drive).all() and np.isfinite(shared).all()),
        "max_abs_E": float(max(np.abs(drive).max(), np.abs(shared).max())),
        "preview": float(energy[:, 0].mean()),
        "full": float(energy[:, 1].mean()),
        "shared": float(joint.mean()),
        "moved": float(np.square(moved).mean()) if moved.size else 0.,
        "handoff": float(np.dot(tail, per_token) / tail.sum()),
    }

# ---------------------------------------------------------------------------
# Synthetic Homologous Protein Family Generators (Deterministic Hidden Suite)
# ---------------------------------------------------------------------------

def _make_homolog_row(
    rng: np.random.Generator,
    consensus: List[str],
    target_len: int,
    sub_rate: float = 0.25,
    gap_prob: float = 0.12,
    lower_prob: float = 0.10,
    rare_prob: float = 0.015,
    repeat_motif: Optional[str] = None,
) -> str:
    """Create a realistic unaligned/gapped homologous protein chain."""
    out: List[str] = []
    clen = len(consensus)
    if repeat_motif is not None:
        m = list(repeat_motif)
        mlen = len(m)
        chars = [m[i % mlen] for i in range(target_len)]
        for i in range(target_len):
            if rng.random() < sub_rate:
                chars[i] = AA_RARE[int(rng.integers(len(AA_RARE)))] if rng.random() < rare_prob else AA_STANDARD[int(rng.integers(len(AA_STANDARD)))]
    else:
        # Sample contiguous/mutated segment from consensus + insertions
        start = int(rng.integers(0, max(1, clen)))
        chars = []
        for i in range(target_len):
            base = consensus[(start + i) % clen]
            if rng.random() < sub_rate:
                if rng.random() < rare_prob:
                    base = AA_RARE[int(rng.integers(len(AA_RARE)))]
                else:
                    base = AA_STANDARD[int(rng.integers(len(AA_STANDARD)))]
            chars.append(base)

    for ch in chars:
        if rng.random() < gap_prob:
            out.append("-" * int(rng.integers(1, 4)))
        if rng.random() < lower_prob:
            out.append(ch.lower())
        else:
            out.append(ch)
    if rng.random() < gap_prob:
        out.append("-")
    return "".join(out)


def _sample_disjoint_spans(
    rng: np.random.Generator,
    L: int,
    n_spans: int,
    total_target: int,
    touching: bool = False,
    pin_edges: bool = False,
) -> List[Tuple[int, int]]:
    """Sample n_spans disjoint nonempty sorted spans [a, b) inside [0, L)."""
    if n_spans <= 0 or total_target <= 0 or L <= 0:
        return []
    n_spans = min(n_spans, 5, L)
    total_target = max(n_spans, min(total_target, L))

    # Partition total_target into n_spans positive lengths
    if n_spans == 1:
        lengths = [total_target]
    else:
        cuts = sorted(rng.choice(np.arange(1, total_target), size=n_spans - 1, replace=False).tolist())
        lengths = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [total_target - cuts[-1]]

    if touching or total_target == L:
        start = 0 if total_target == L else int(rng.integers(0, L - total_target + 1))
        spans = []
        cur = start
        for ln in lengths:
            spans.append((cur, cur + ln))
            cur += ln
        return spans

    slack = L - total_target
    # Distribute slack across n_spans + 1 gaps (interior gaps >= 1 if possible)
    if pin_edges and n_spans >= 2 and slack >= n_spans - 1:
        # Pin first span at 0 and last span at L
        rem = slack - (n_spans - 1)
        weights = rng.dirichlet(np.ones(n_spans - 1))
        gaps = [0] + [1 + int(math.floor(w * rem)) for w in weights] + [0]
        diff = slack - sum(gaps)
        for idx in range(1, len(gaps) - 1):
            if diff <= 0:
                break
            gaps[idx] += 1
            diff -= 1
    else:
        weights = rng.dirichlet(np.ones(n_spans + 1))
        gaps = [int(math.floor(w * slack)) for w in weights]
        rem = slack - sum(gaps)
        for idx in rng.permutation(n_spans + 1)[:rem]:
            gaps[int(idx)] += 1

    spans = []
    cur = gaps[0]
    for i, ln in enumerate(lengths):
        spans.append((cur, cur + ln))
        cur += ln + gaps[i + 1]
    return spans


def _packed_len(cleaned_lens: List[int], spans: List[List[Tuple[int, int]]]) -> Tuple[int, int]:
    """Compute exact packed length N and total moved residues."""
    N = 0
    moved = 0
    for L, sp in zip(cleaned_lens, spans):
        k = len(sp)
        if k == 0:
            N += 1 + L
        else:
            # body: 1 (<cls>) + (L - m) + k + 1 (<eos>); appended: k + m => total = L + 2 + 2*k
            N += L + 2 + 2 * k
            moved += sum(b - a for a, b in sp)
    return N, moved


def build_scored_suite() -> List[Dict[str, Any]]:
    """Build 12 deterministic hidden families across 4 adversarial regimes."""
    rng = np.random.Generator(np.random.PCG64(7925697486367610463))

    def rand_consensus(length: int) -> List[str]:
        return [AA_STANDARD[int(i)] for i in rng.integers(0, len(AA_STANDARD), size=length)]

    specs = []

    # ---- Regime 1: Short multi-chain handoff stress (S01, S02, S03) ----
    # S01: 162 short gapped chains, frequent handoffs
    cons = rand_consensus(96)
    rows, spans = [], []
    for i in range(162):
        L = int(rng.integers(52, 84))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.28, gap_prob=0.22, lower_prob=0.18, rare_prob=0.02))
        if i % 5 == 0:
            spans.append([])
        else:
            ns = int(rng.integers(1, 3))
            tgt = max(ns, int(round(L * rng.uniform(0.11, 0.16))))
            spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
    specs.append(("S01_short_gapped_162", "regime_short_multi_chain_handoff", rows, spans))

    # S02: Exact max 192 short chains, tight handoff budget
    cons = rand_consensus(80)
    rows, spans = [], []
    for i in range(192):
        L = int(rng.integers(44, 66))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.32, gap_prob=0.15, lower_prob=0.12, rare_prob=0.025))
        ns = int(rng.integers(1, 4)) if (i % 7 != 0) else 0
        tgt = max(ns, int(round(L * rng.uniform(0.12, 0.16)))) if ns > 0 else 0
        spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
    specs.append(("S02_short_maxrows_192", "regime_short_multi_chain_handoff", rows, spans))

    # S03: 138 unequal short chains, mix of unmasked and 2-4 span rows
    cons = rand_consensus(110)
    rows, spans = [], []
    for i in range(138):
        L = int(rng.integers(24, 104))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.24, gap_prob=0.18, lower_prob=0.15, rare_prob=0.01))
        if i % 3 == 0:
            spans.append([])
        else:
            ns = int(rng.integers(2, 5))
            tgt = max(ns, int(round(L * rng.uniform(0.12, 0.18))))
            spans.append(_sample_disjoint_spans(rng, L, ns, tgt, pin_edges=(i % 4 == 1)))
    specs.append(("S03_short_unequal_138", "regime_short_multi_chain_handoff", rows, spans))

    # ---- Regime 2: Long homolog slow-timescale drift (S04, S05, S06) ----
    # S04: 15 long chains including exact max cleaned length 1024
    cons = rand_consensus(1024)
    rows, spans = [], []
    lens_s04 = [1024, 1024, 980, 950, 910, 880, 860, 840, 820, 790, 760, 720, 690, 650, 610]
    for i, L in enumerate(lens_s04):
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.22, gap_prob=0.10, lower_prob=0.08, rare_prob=0.01))
        ns = int(rng.integers(2, 5))
        tgt = max(ns, int(round(L * rng.uniform(0.075, 0.11))))
        spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
    specs.append(("S04_long_maxrow1024", "regime_long_homolog_slow_drift", rows, spans))

    # S05: Exact maximum packed length N = 16384 (512 full tiles!)
    cons = rand_consensus(960)
    rows, spans = [], []
    # 19 chains: 18 of length 850..870 + final adjusted chain so N == 16384 exactly
    base_lens = [860, 855, 870, 845, 880, 850, 865, 840, 875, 852, 868, 848, 862, 858, 872, 844, 866, 854]
    total_n = 0
    for i, L in enumerate(base_lens):
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.20, gap_prob=0.08, lower_prob=0.06, rare_prob=0.015))
        ns = 3 if i % 2 == 0 else 2
        tgt = int(round(L * 0.105))
        sp = _sample_disjoint_spans(rng, L, ns, tgt)
        spans.append(sp)
        total_n += L + 2 + 2 * ns
    # Adjust final row length with 3 spans (overhead = 2 + 2*3 = 8) so total_n == 16384
    rem_L = 16384 - total_n - 8
    assert 1 <= rem_L <= 1024, f"rem_L={rem_L}"
    rows.append(_make_homolog_row(rng, cons, rem_L, sub_rate=0.20, gap_prob=0.08, lower_prob=0.06))
    spans.append(_sample_disjoint_spans(rng, rem_L, 3, int(round(rem_L * 0.105))))
    specs.append(("S05_long_exact_N16384", "regime_long_homolog_slow_drift", rows, spans))

    # S06: 11 long sparse-masked chains, low density (~7.4%)
    cons = rand_consensus(920)
    rows, spans = [], []
    for i in range(11):
        L = int(rng.integers(760, 960))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.26, gap_prob=0.14, lower_prob=0.10, rare_prob=0.02))
        if i in (2, 7):
            spans.append([])
        else:
            ns = int(rng.integers(1, 4))
            tgt = max(ns, int(round(L * rng.uniform(0.075, 0.10))))
            spans.append(_sample_disjoint_spans(rng, L, ns, tgt, pin_edges=(i % 3 == 0)))
    specs.append(("S06_long_sparse_drift", "regime_long_homolog_slow_drift", rows, spans))

    # ---- Regime 3: Clustered dense FIM blocks (S07, S08, S09) ----
    # S07: Heterogeneous coverage with 100% full-relocation rows creating multi-tile moved blocks
    cons = rand_consensus(240)
    rows, spans = [], []
    for i in range(56):
        L = int(rng.integers(160, 250))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.25, gap_prob=0.12, lower_prob=0.10))
        if i % 9 == 0:
            # 100% full relocation split into 4 touching spans!
            spans.append(_sample_disjoint_spans(rng, L, 4, L, touching=True))
        elif i % 3 == 0:
            spans.append([])
        else:
            spans.append(_sample_disjoint_spans(rng, L, 1, max(4, int(round(L * 0.03)))))
    specs.append(("S07_clustered_full_reloc", "regime_clustered_dense_fim_blocks", rows, spans))

    # S08: 46 chains, half with 5 touching spans (~28% covered), half unmasked
    cons = rand_consensus(280)
    rows, spans = [], []
    for i in range(46):
        L = int(rng.integers(200, 290))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.27, gap_prob=0.16, lower_prob=0.14, rare_prob=0.02))
        if i % 2 == 0:
            tgt = int(round(L * rng.uniform(0.25, 0.30)))
            spans.append(_sample_disjoint_spans(rng, L, 5, tgt, touching=True))
        else:
            spans.append([])
    specs.append(("S08_clustered_5touch", "regime_clustered_dense_fim_blocks", rows, spans))

    # S09: 38 chains with long contiguous appended blocks deliberately crossing tile boundaries
    cons = rand_consensus(310)
    rows, spans = [], []
    for i in range(38):
        L = int(rng.integers(220, 340))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.23, gap_prob=0.10, lower_prob=0.09))
        if i % 4 == 0:
            # Single giant moved span of 70-100 aa -> spans 3+ consecutive tiles!
            tgt = int(rng.integers(70, min(105, L - 10)))
            spans.append(_sample_disjoint_spans(rng, L, 1, tgt))
        elif i % 4 == 1:
            tgt = int(round(L * 0.14))
            spans.append(_sample_disjoint_spans(rng, L, 3, tgt, touching=False))
        else:
            tgt = int(round(L * 0.05))
            spans.append(_sample_disjoint_spans(rng, L, 2, tgt))
    specs.append(("S09_clustered_multitile", "regime_clustered_dense_fim_blocks", rows, spans))

    # ---- Regime 4: Bimodal non-stationary & repetitive motifs (S10, S11, S12) ----
    # S10: Periodic coiled-coil / poly-Q / poly-G repeats + rare residues X,B,U,Z,O
    motifs = ["LKEAQEL", "QQQQQQP", "GGSGGSG", "DEKKRRE", "AVILMFW", "XBUZOLAG"]
    rows, spans = [], []
    for i in range(48):
        L = int(rng.integers(150, 240))
        motif = motifs[i % len(motifs)]
        rows.append(
            _make_homolog_row(
                rng,
                [],
                L,
                sub_rate=0.10,
                gap_prob=0.12,
                lower_prob=0.10,
                rare_prob=0.15,
                repeat_motif=motif,
            )
        )
        ns = int(rng.integers(1, 5))
        tgt = max(ns, int(round(L * rng.uniform(0.095, 0.145))))
        spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
    specs.append(("S10_repeat_lowcomplex", "regime_bimodal_nonstationary_repeats", rows, spans))

    # S11: Bimodal mix of 78 tiny motif fragments (12-28 aa) and 13 giant homologs (560-920 aa)
    cons_short = rand_consensus(40)
    cons_long = rand_consensus(920)
    rows, spans = [], []
    for i in range(91):
        if i % 7 == 0:
            L = int(rng.integers(560, 920))
            rows.append(_make_homolog_row(rng, cons_long, L, sub_rate=0.25, gap_prob=0.12, lower_prob=0.11, rare_prob=0.02))
            ns = int(rng.integers(2, 5))
            tgt = max(ns, int(round(L * rng.uniform(0.095, 0.13))))
            spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
        else:
            L = int(rng.integers(12, 29))
            rows.append(_make_homolog_row(rng, cons_short, L, sub_rate=0.30, gap_prob=0.20, lower_prob=0.15, rare_prob=0.03))
            if i % 2 == 0:
                ns = int(rng.integers(1, 3))
                tgt = max(ns, int(round(L * 0.22)))
                spans.append(_sample_disjoint_spans(rng, L, ns, tgt))
            else:
                spans.append([])
    specs.append(("S11_bimodal_frag_giant", "regime_bimodal_nonstationary_repeats", rows, spans))

    # S12: Lower scored length boundary (N ~ 7250), edge-pinned spans at [0, k) and [L-k, L)
    cons = rand_consensus(220)
    rows, spans = [], []
    for i in range(42):
        L = int(rng.integers(140, 200))
        rows.append(_make_homolog_row(rng, cons, L, sub_rate=0.29, gap_prob=0.18, lower_prob=0.20, rare_prob=0.04))
        ns = int(rng.integers(2, 5))
        tgt = max(ns, int(round(L * rng.uniform(0.085, 0.125))))
        spans.append(_sample_disjoint_spans(rng, L, ns, tgt, pin_edges=True))
    specs.append(("S12_boundary_shortN", "regime_bimodal_nonstationary_repeats", rows, spans))

    suite = []
    for name, regime, r_list, sp_list in specs:
        key = int(rng.integers(0, 2**31))
        ref = ref_pack(r_list, sp_list)
        assert 7000 <= ref["N"] <= 16384, f"{name}: N={ref['N']} outside [7000, 16384]"
        assert 0.06 <= ref["density"] <= 0.15, f"{name}: density={ref['density']:.4f} outside [0.06, 0.15]"
        suite.append({
            "name": name,
            "regime": regime,
            "rows": r_list,
            "spans": sp_list,
            "key": key,
            "ref": ref,
        })

    mean_density = sum(item["ref"]["density"] for item in suite) / len(suite)
    assert len(suite) == 12, f"Expected 12 scored families, got {len(suite)}"
    assert 0.10 <= mean_density <= 0.12, f"Suite mean density {mean_density:.5f} outside [0.10, 0.12]"
    return suite


def build_edge_cases() -> List[Dict[str, Any]]:
    """Build non-MSE edge/coordinate/format/excursion cases across the full domain."""
    rng = np.random.Generator(np.random.PCG64(987654321))
    cases = []

    # 1. Minimum single residue (N = 2, 30 unused tail slots)
    cases.append({
        "name": "edge_min_single_residue",
        "rows": ["A"],
        "spans": [[]],
        "key": 0,
    })

    # 2. All 25 residues (4..28) with heavy gaps and lowercase insertions
    cases.append({
        "name": "edge_all_25_aa_gaps_lower",
        "rows": [
            "--lagvsertidpkqnfymhwcxbuzo---",
            "-L-A-G-v-s-e-r-t-i-d-p-k-q-n-f-y-m-h-w-c-x-b-u-z-o-",
            "---oZuBxCwHmYfNqKpDiTrEsVgAl---",
        ],
        "spans": [
            [(0, 3), (3, 7), (20, 25)],
            [(1, 2)],
            [],
        ],
        "key": 2147483647,  # 2^31 - 1
    })

    # 3. 5 touching spans covering 100% of row (complete relocation + all 5 markers)
    cases.append({
        "name": "edge_5_touching_full_reloc",
        "rows": ["LAGVSERTIDPKQNFYMHWC", "A", "MKV---llg"],
        "spans": [
            [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20)],
            [(0, 1)],
            [(0, 2), (2, 4), (4, 6)],
        ],
        "key": 17,
    })

    # 4. Exact max cleaned length 1024 with spans at 0, middle, and exact end 1024
    long1024 = "".join(AA_ALPHABET[int(i)] for i in rng.integers(0, len(AA_ALPHABET), size=1024))
    long1024_gapped = "---" + long1024[:512].lower() + "----" + long1024[512:] + "--"
    cases.append({
        "name": "edge_max_row_len_1024",
        "rows": [long1024_gapped],
        "spans": [[(0, 1), (510, 520), (1023, 1024)]],
        "key": 4096,
    })

    # 5. Exact max row count 192 with mixed masked/unmasked tiny chains
    rows192 = [
        "".join(AA_STANDARD[int(i)] for i in rng.integers(0, len(AA_STANDARD), size=int(rng.integers(3, 12))))
        for _ in range(192)
    ]
    spans192 = [[(0, 2)] if (idx % 3 == 0) else [] for idx in range(192)]
    cases.append({
        "name": "edge_max_rows_192",
        "rows": rows192,
        "spans": spans192,
        "key": 192192,
    })

    # 6. Family with ZERO moved residues across multiple rows
    rows_nomove = [
        "".join(AA_STANDARD[int(i)] for i in rng.integers(0, len(AA_STANDARD), size=int(rng.integers(20, 60))))
        for _ in range(12)
    ]
    cases.append({
        "name": "edge_no_moved_residues",
        "rows": rows_nomove,
        "spans": [[] for _ in rows_nomove],
        "key": 777,
    })

    # 7. Exact tile boundaries N=32, N=33, N=64
    # N=32: 1 row of 31 residues, 0 spans -> N=32
    cases.append({
        "name": "edge_exact_tile_N32",
        "rows": ["LAGVSERTIDPKQNFYMHWC" + "LAGVSERTIDP"],
        "spans": [[]],
        "key": 32,
    })
    # N=33: 1 row of 28 residues, 2 spans -> 28 + 2 + 4 = 34? Let's do 29 residues, 1 span -> 29 + 2 + 2 = 33!
    cases.append({
        "name": "edge_tile_plus1_N33",
        "rows": ["LAGVSERTIDPKQNFYMHWC" + "LAGVSERTI"],
        "spans": [[(5, 12)]],
        "key": 33,
    })
    # N=64: 2 rows: row0 len 30 with 1 span (34) + row1 len 29 no spans (30) -> 64!
    cases.append({
        "name": "edge_exact_2tiles_N64",
        "rows": [
            "LAGVSERTIDPKQNFYMHWCLAGVSERTID",
            "LAGVSERTIDPKQNFYMHWCLAGVSERTI",
        ],
        "spans": [[(0, 10)], []],
        "key": 64,
    })

    for c in cases:
        c["ref"] = ref_pack(c["rows"], c["spans"])
    return cases


# ---------------------------------------------------------------------------
# Instrumentation / Anti-Bypass Call Observer
# ---------------------------------------------------------------------------

class IntegrationObserver:
    """Wraps frozen core entry points to verify genuine upstream execution."""

    def __init__(self, core_utils, core_fim, core_modules):
        self.core_utils = core_utils
        self.core_fim = core_fim
        self.core_modules = core_modules

        self.orig_tokenizer = core_utils.tokenizer
        self.orig_apply = core_fim.SegmentBatch.apply
        self.orig_split = core_fim.SpanBatch.split_sequences
        self.orig_calibrate = core_modules.calibrate
        self.orig_pos_forward = core_modules.PositionBlock.forward

        self._installed = False
        self.reset()

    def reset(self):
        self.tokenizer_calls: List[Any] = []
        self.apply_calls: List[Dict[str, Any]] = []
        self.split_calls: int = 0
        self.calibrate_calls: List[Dict[str, Any]] = []
        self.pos_forward_calls: int = 0
        self.calibrate_override: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self.apply_perturb: Optional[Callable[[List[int], List[int]], Tuple[List[int], List[int]]]] = None

    def _patch_aliases(self, orig_fn, wrapped_fn, attr_name: str):
        """Patch module-level imports of orig_fn in loaded workspace modules."""
        for mod_name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            try:
                if getattr(mod, attr_name, None) is orig_fn:
                    setattr(mod, attr_name, wrapped_fn)
            except Exception:
                pass

    def install(self):
        if self._installed:
            return
        obs = self

        def wrapped_tokenizer(sequence_list, concatenate=True):
            obs.tokenizer_calls.append((list(sequence_list), bool(concatenate)))
            return obs.orig_tokenizer(sequence_list, concatenate=concatenate)

        def wrapped_apply(batch_self, sequences, tuples):
            tuples = list(tuples)
            out = obs.orig_apply(batch_self, sequences, tuples)
            win_snapshot = None
            if hasattr(batch_self, "windows") and isinstance(batch_self.windows, dict):
                win_snapshot = {
                    int(k): [tuple(int(x) for x in pair) for pair in v] if isinstance(v, list) else v
                    for k, v in batch_self.windows.items()
                }
            # Inspect sequences[t[0]] if possible
            starts_are_cls = True
            try:
                for t in tuples:
                    if int(sequences[t[0]]) != 0:
                        starts_are_cls = False
                        break
            except Exception:
                starts_are_cls = False
            obs.apply_calls.append({
                "raw_ids": np.asarray(sequences).copy(),
                "is_span_batch": isinstance(batch_self, obs.core_fim.SpanBatch),
                "add_position_ids": bool(getattr(batch_self, "add_position_ids", False)),
                "windows_is_dict": hasattr(batch_self, "windows") and isinstance(batch_self.windows, dict),
                "windows": win_snapshot,
                "windows_raw": getattr(batch_self, "windows", None),
                "tuples": [(int(a), int(b)) for a, b in tuples],
                "starts_are_cls": starts_are_cls,
                "out_len": len(out[0]) if out and out[0] is not None else -1,
                "pos_not_none": out is not None and len(out) == 2 and out[1] is not None,
                "pos_len": len(out[1]) if (out and len(out) == 2 and out[1] is not None) else -1,
            })
            if obs.apply_perturb is not None and out[1] is not None:
                return obs.apply_perturb(list(out[0]), list(out[1]))
            return out

        def wrapped_split(batch_self, sequences, t, masked_tuples):
            obs.split_calls += 1
            return obs.orig_split(batch_self, sequences, t, masked_tuples)

        def wrapped_calibrate(ids, positions, key):
            pos_before = obs.pos_forward_calls
            res = obs.orig_calibrate(ids, positions, key)
            pos_after = obs.pos_forward_calls
            if obs.calibrate_override is not None:
                res = obs.calibrate_override(res)
            obs.calibrate_calls.append({
                "ids": np.array(ids, copy=True),
                "positions": np.array(positions, copy=True),
                "key": key,
                "pos_forward_delta": pos_after - pos_before,
                "result": res.copy(),
            })
            return res

        def wrapped_pos_forward(mod_self, input_ids, position_ids):
            obs.pos_forward_calls += 1
            return obs.orig_pos_forward(mod_self, input_ids, position_ids)

        self._wrapped_tokenizer = wrapped_tokenizer
        self._wrapped_calibrate = wrapped_calibrate

        self.core_utils.tokenizer = wrapped_tokenizer
        self._patch_aliases(self.orig_tokenizer, wrapped_tokenizer, "tokenizer")

        self.core_fim.SegmentBatch.apply = wrapped_apply
        self.core_fim.SpanBatch.split_sequences = wrapped_split

        self.core_modules.calibrate = wrapped_calibrate
        self._patch_aliases(self.orig_calibrate, wrapped_calibrate, "calibrate")

        self.core_modules.PositionBlock.forward = wrapped_pos_forward
        self._installed = True

    def check_pack_trace(self, rows: List[str], ref: Dict[str, Any]) -> Optional[str]:
        if len(self.tokenizer_calls) < 1:
            return "core.utils.tokenizer was not called during pack()"
        if not any(seq_list == rows for seq_list, _ in self.tokenizer_calls):
            return "core.utils.tokenizer was not called with the original rows in order"

        if len(self.apply_calls) < 1:
            return "SegmentBatch.apply was not called during pack()"

        # Find a valid full-family apply call
        valid_apply = None
        for call in self.apply_calls:
            if (
                call["is_span_batch"]
                and call["add_position_ids"]
                and call["pos_not_none"]
                and call["out_len"] == ref["N"]
                and call["pos_len"] == ref["N"]
            ):
                valid_apply = call
                break
        if valid_apply is None:
            return (
                f"No SegmentBatch.apply call on SpanBatch with add_position_ids=True "
                f"returned full family length N={ref['N']} (calls={len(self.apply_calls)})"
            )
        starts = ref["raw_starts"]
        stops = starts[1:] + [len(ref["raw_ids"])]
        if valid_apply["tuples"] != list(zip(starts, stops)):
            return "SegmentBatch.apply must use the full raw row intervals"
        if not np.array_equal(valid_apply["raw_ids"], ref["raw_ids"]):
            return "Incorrect tokenized family passed to SegmentBatch.apply"
        if not valid_apply["starts_are_cls"]:
            return "SegmentBatch.apply raw start indices do not point to <cls> (token 0)"
        if not valid_apply["windows_is_dict"]:
            return "SpanBatch.windows is missing or not a dict"

        # Validate windows structure: list of integer pairs for each raw start
        raw_win = valid_apply["windows_raw"]
        for k, v in raw_win.items():
            if not isinstance(k, (int, np.integer)):
                return f"SpanBatch.windows key {k!r} is not an integer"
            if not isinstance(v, list):
                return f"SpanBatch.windows[{k}] must be a list, got {type(v).__name__}"
            for pair in v:
                if (
                    not isinstance(pair, (tuple, list))
                    or len(pair) != 2
                    or not all(isinstance(x, (int, np.integer)) for x in pair)
                ):
                    return f"SpanBatch.windows[{k}] entry {pair!r} is not an integer pair"

        if valid_apply["windows"] != ref["expected_windows"]:
            return (
                f"SpanBatch.windows mismatch: expected {len(ref['expected_windows'])} entries "
                f"covering full family"
            )
        if self.split_calls < ref["num_rows"]:
            return f"SpanBatch.split_sequences called {self.split_calls} times < num_rows {ref['num_rows']}"
        return None

    def check_compress_trace(self, ids: np.ndarray, positions: np.ndarray, key: int) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if len(self.calibrate_calls) < 1:
            return None, "core.modules.calibrate was not called during compress()"
        matched = None
        for call in self.calibrate_calls:
            if (
                call["key"] == key
                and np.array_equal(call["ids"], ids)
                and np.array_equal(call["positions"], positions)
                and call["pos_forward_delta"] >= 1
            ):
                matched = call
                break
        if matched is None:
            return None, (
                "core.modules.calibrate was not called with exact (ids, positions, key) "
                "through PositionBlock.forward"
            )
        return matched["result"], None


# ---------------------------------------------------------------------------
# Main Verifier Runner
# ---------------------------------------------------------------------------

def check_pack_output(ids: Any, pos: Any, ref: Dict[str, Any]) -> Optional[str]:
    for label, arr in (("ids", ids), ("positions", pos)):
        if not isinstance(arr, np.ndarray):
            return f"{label} is not a numpy.ndarray (got {type(arr).__name__})"
        if arr.ndim != 1:
            return f"{label} is not 1D (shape={arr.shape})"
        if arr.dtype != np.dtype("int64") or not arr.dtype.isnative:
            return f"{label} dtype is {arr.dtype}, expected native int64"
        if not arr.flags["C_CONTIGUOUS"]:
            return f"{label} is not C-contiguous"
    if ids.shape != ref["ids"].shape or pos.shape != ref["positions"].shape:
        return f"Shape mismatch: got ({ids.shape}, {pos.shape}), expected ({ref['ids'].shape}, {ref['positions'].shape})"
    if not np.array_equal(ids, ref["ids"]):
        diff = int(np.flatnonzero(ids != ref["ids"])[0])
        return f"ids mismatch at index {diff}: got {int(ids[diff])}, expected {int(ref['ids'][diff])}"
    if not np.array_equal(pos, ref["positions"]):
        diff = int(np.flatnonzero(pos != ref["positions"])[0])
        return f"positions mismatch at index {diff}: got {int(pos[diff])}, expected {int(ref['positions'][diff])}"
    return None


def call_no_stdout(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fn(*args, **kwargs)
    return res, buf.getvalue()


def main() -> int:
    t0 = time.monotonic()
    cases_log: List[Dict[str, Any]] = []
    families_summary: Dict[str, Dict[str, int]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", metrics: Optional[Dict[str, Any]] = None):
        entry: Dict[str, Any] = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fs = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fs["total"] += 1
        if passed:
            fs["pass"] += 1
        else:
            fs["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Frozen source integrity & basic import/interface checks
    # ------------------------------------------------------------------
    fam1 = "frozen_integrity_and_interface"
    for rel, (exp_len, exp_sha) in FROZEN_FULL.items():
        p = WORKSPACE / rel
        if not p.is_file():
            record(fam1, f"frozen_{rel}", False, f"Missing file {rel}")
        else:
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            ok = (len(data) == exp_len) and (sha == exp_sha)
            record(fam1, f"frozen_{rel}", ok, "" if ok else f"Modified frozen file {rel}: len={len(data)} sha={sha[:12]}")

    for rel, (pref_len, exp_sha) in FROZEN_PREFIX.items():
        p = WORKSPACE / rel
        if not p.is_file():
            record(fam1, f"frozen_prefix_{rel}", False, f"Missing file {rel}")
        else:
            data = p.read_bytes()
            if len(data) < pref_len:
                record(fam1, f"frozen_prefix_{rel}", False, f"File {rel} shorter than frozen prefix ({len(data)} < {pref_len})")
            else:
                sha = hashlib.sha256(data[:pref_len]).hexdigest()
                ok = sha == exp_sha
                record(fam1, f"frozen_prefix_{rel}", ok, "" if ok else f"Modified frozen prefix of {rel}: sha={sha[:12]}")

    # Import candidate modules
    core_utils = core_fim = core_modules = None
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            import core.utils as core_utils  # type: ignore
            import core.fim as core_fim  # type: ignore
            import core.modules as core_modules  # type: ignore
        import_stdout = buf.getvalue()
        ok = (
            callable(getattr(core_fim, "pack", None))
            and callable(getattr(core_modules, "compress", None))
            and import_stdout == ""
        )
        detail = "" if ok else f"Import check failed (stdout_len={len(import_stdout)})"
        record(fam1, "import_entrypoints", ok, detail)
    except Exception as exc:
        record(fam1, "import_entrypoints", False, f"Import failed: {type(exc).__name__}: {exc}")

    if core_utils is None or core_fim is None or core_modules is None:
        return _finalize(cases_log, families_summary, {}, t0)

    observer = IntegrationObserver(core_utils, core_fim, core_modules)
    observer.install()

    # ------------------------------------------------------------------
    # Family 2: Anti-bypass integration & signal perturbation checks
    # ------------------------------------------------------------------
    fam2 = "anti_bypass_integration"

    # 2a. Pack pipeline trace + apply-return-value sensitivity check
    try:
        rows_ab = ["A-cD", "G--H", "mKVl"]
        spans_ab = [[(1, 2)], [], [(0, 2), (2, 4)]]
        ref_ab = ref_pack(rows_ab, spans_ab)

        observer.reset()
        (ids_ab, pos_ab), out_s = call_no_stdout(core_fim.pack, rows_ab, spans_ab)
        err = check_pack_output(ids_ab, pos_ab, ref_ab)
        if err is None and out_s != "":
            err = f"pack() wrote to stdout: {out_s[:80]!r}"
        if err is None:
            err = observer.check_pack_trace(rows_ab, ref_ab)
        record(fam2, "pack_upstream_trace", err is None, err or "")

        # Anti-bypass: perturb apply() return token 5->6 and verify pack reflects it
        def _perturb_apply(seq_ids: List[int], seq_pos: List[int]):
            mod_ids = list(seq_ids)
            if len(mod_ids) > 1 and mod_ids[1] == 5:
                mod_ids[1] = 6
            return mod_ids, seq_pos

        observer.reset()
        observer.apply_perturb = _perturb_apply
        try:
            (ids_p, pos_p), _ = call_no_stdout(core_fim.pack, rows_ab, spans_ab)
            ok_p = isinstance(ids_p, np.ndarray) and len(ids_p) == ref_ab["N"] and int(ids_p[1]) == 6
            record(
                fam2,
                "pack_uses_apply_output",
                ok_p,
                "" if ok_p else "pack() ignored SegmentBatch.apply return value (bypass detected)",
            )
        finally:
            observer.apply_perturb = None
    except Exception as exc:
        record(fam2, "pack_upstream_trace", False, f"Exception: {type(exc).__name__}: {exc}")
        record(fam2, "pack_uses_apply_output", False, "Skipped due to pack_upstream_trace exception")

    # 2b. Compress signal-perturbation anti-bypass checks
    try:
        rng_ab = np.random.Generator(np.random.PCG64(5551234))
        rows_c = [
            "".join(AA_STANDARD[int(i)] for i in rng_ab.integers(0, len(AA_STANDARD), size=80))
            for _ in range(8)
        ]
        spans_c = [[(10, 22), (45, 55)] if i % 2 == 0 else [(20, 30)] for i in range(8)]
        ref_c = ref_pack(rows_c, spans_c)
        ids_c, pos_c = ref_c["ids"].copy(), ref_c["positions"].copy()
        key_c = 88881

        # Original run
        observer.reset()
        blob_orig, out_c = call_no_stdout(core_modules.compress, ids_c, pos_c, key_c)
        cal_orig, tr_err = observer.check_compress_trace(ids_c, pos_c, key_c)
        if tr_err is None and out_c != "":
            tr_err = f"compress() wrote to stdout: {out_c[:80]!r}"
        if tr_err is None:
            q_orig, fmt_err = decode_and_validate_archive(blob_orig, cal_orig[:, :, 0])
            tr_err = fmt_err
            if tr_err is None:
                ev = evaluate_replay(cal_orig, q_orig, ref_c["moved_prev_idx"], ref_c["handoff_idx"])
                if not ev["finite"] or ev["max_abs_E"] > MAX_EXCURSION:
                    tr_err = "Invalid state or excursion in integration probe"
        record(fam2, "compress_upstream_trace", tr_err is None, tr_err or "")

        # Perturbation 1: negated & shifted X + altered A, B, C
        def _mod_signal_neg_shift(cal_in: np.ndarray) -> np.ndarray:
            out = cal_in.copy()
            out[:, :, 0] = np.clip(-0.82 * out[:, :, 0] + 0.43, -6.75, 6.75)
            # Slightly alter retention factors and swap/rotate B, C components
            out[:, :, 1:4] = np.clip(out[:, :, 1:4] ** 0.9, 0.50, 0.997)
            out[:, :, 4:7] = np.roll(out[:, :, 4:7], 1, axis=-1)
            out[:, :, 7:10] = np.roll(out[:, :, 7:10], 2, axis=-1)
            return np.ascontiguousarray(out)

        observer.reset()
        observer.calibrate_override = _mod_signal_neg_shift
        try:
            blob_mod, _ = call_no_stdout(core_modules.compress, ids_c, pos_c, key_c)
            cal_mod, err_m = observer.check_compress_trace(ids_c, pos_c, key_c)
            if err_m is None:
                if blob_mod == blob_orig:
                    err_m = "compress() output unchanged when calibrate() signal was altered (bypass detected)"
                else:
                    q_mod, err_m = decode_and_validate_archive(blob_mod, cal_mod[:, :, 0])
                    if err_m is None:
                        ev_mod = evaluate_replay(cal_mod, q_mod, ref_c["moved_prev_idx"], ref_c["handoff_idx"])
                        if not ev_mod["finite"] or ev_mod["max_abs_E"] > MAX_EXCURSION:
                            err_m = f"Modified signal excursion {ev_mod['max_abs_E']:.4f} > {MAX_EXCURSION}"
            record(fam2, "compress_signal_perturbation_response", err_m is None, err_m or "")
        finally:
            observer.calibrate_override = None

        # Perturbation 2: exact integer X injection (-7..7) -> Q==X & no refinement allowed
        def _mod_signal_integers(cal_in: np.ndarray) -> np.ndarray:
            out = cal_in.copy()
            r_int = np.random.Generator(np.random.PCG64(777333))
            mask = r_int.random(out[:, :, 0].shape) < 0.25
            ints = r_int.integers(-7, 8, size=out[:, :, 0].shape).astype(np.float64)
            out[:, :, 0] = np.where(mask, ints, out[:, :, 0])
            return np.ascontiguousarray(out)

        observer.reset()
        observer.calibrate_override = _mod_signal_integers
        try:
            blob_int, _ = call_no_stdout(core_modules.compress, ids_c, pos_c, key_c)
            cal_int, err_i = observer.check_compress_trace(ids_c, pos_c, key_c)
            if err_i is None:
                q_int, err_i = decode_and_validate_archive(blob_int, cal_int[:, :, 0])
                if err_i is None:
                    ev_int = evaluate_replay(cal_int, q_int, ref_c["moved_prev_idx"], ref_c["handoff_idx"])
                    if not ev_int["finite"] or ev_int["max_abs_E"] > MAX_EXCURSION:
                        err_i = f"Integer-X signal excursion {ev_int['max_abs_E']:.4f} > {MAX_EXCURSION}"
            record(fam2, "compress_exact_integer_X_invariant", err_i is None, err_i or "")
        finally:
            observer.calibrate_override = None
    except Exception as exc:
        record(fam2, "compress_upstream_trace", False, f"Exception: {type(exc).__name__}: {exc}")
        record(fam2, "compress_signal_perturbation_response", False, "Skipped due to compress_upstream_trace exception")
        record(fam2, "compress_exact_integer_X_invariant", False, "Skipped due to compress_upstream_trace exception")

    # ------------------------------------------------------------------
    # Family 3: Sequence coordinates, boundary & full-domain edge cases
    # ------------------------------------------------------------------
    fam3 = "sequence_coordinates_and_edge_cases"
    edge_cases = build_edge_cases()
    for ec in edge_cases:
        cname = ec["name"]
        try:
            rows_in = copy.deepcopy(ec["rows"])
            spans_in = copy.deepcopy(ec["spans"])
            ref = ec["ref"]

            observer.reset()
            (ids_e, pos_e), out_p = call_no_stdout(core_fim.pack, rows_in, spans_in)
            err = check_pack_output(ids_e, pos_e, ref)
            if err is None and (rows_in != ec["rows"] or spans_in != ec["spans"]):
                err = "pack() mutated caller's rows or spans"
            if err is None and out_p != "":
                err = f"pack() wrote to stdout: {out_p[:80]!r}"
            if err is None:
                err = observer.check_pack_trace(ec["rows"], ref)

            if err is None:
                ids_snap = ids_e.copy()
                pos_snap = pos_e.copy()
                observer.reset()
                blob_e, out_c = call_no_stdout(core_modules.compress, ids_e, pos_e, ec["key"])
                if not (np.array_equal(ids_e, ids_snap) and np.array_equal(pos_e, pos_snap)):
                    err = "compress() mutated caller's ids or positions"
                elif out_c != "":
                    err = f"compress() wrote to stdout: {out_c[:80]!r}"
                else:
                    cal_e, err = observer.check_compress_trace(ids_snap, pos_snap, ec["key"])
                if err is None:
                    q_e, err = decode_and_validate_archive(blob_e, cal_e[:, :, 0])
                if err is None:
                    ev_e = evaluate_replay(cal_e, q_e, ref["moved_prev_idx"], ref["handoff_idx"])
                    if not ev_e["finite"] or ev_e["max_abs_E"] > MAX_EXCURSION:
                        err = f"Excursion {ev_e['max_abs_E']:.5f} > {MAX_EXCURSION}"
                    record(fam3, cname, err is None, err or "", {"N": ref["N"], "max_abs_E": ev_e["max_abs_E"]})
                    continue
            record(fam3, cname, False, err or "Unknown failure")
        except Exception as exc:
            record(fam3, cname, False, f"Exception: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 4: Determinism & inter-call statelessness
    # ------------------------------------------------------------------
    fam4 = "determinism_and_statelessness"
    try:
        rows_a = ["LAGV--sertIDPK", "QNFYM--HWCX", "BUZOl--agv"]
        spans_a = [[(2, 6)], [(0, 3), (5, 8)], []]
        rows_b = ["M" * 60 + "---" + "K" * 50, "W" * 90]
        spans_b = [[(10, 40)], [(0, 15), (60, 75)]]
        key_a1, key_a2, key_b = 31337, 99991, 4242

        (ids_a1, pos_a1), _ = call_no_stdout(core_fim.pack, rows_a, spans_a)
        blob_a1, _ = call_no_stdout(core_modules.compress, ids_a1, pos_a1, key_a1)

        # Intervening call with different family & key
        (ids_b, pos_b), _ = call_no_stdout(core_fim.pack, rows_b, spans_b)
        _blob_b, _ = call_no_stdout(core_modules.compress, ids_b, pos_b, key_b)

        # Same (ids_a, pos_a) with different key must differ
        blob_a_diffkey, _ = call_no_stdout(core_modules.compress, ids_a1, pos_a1, key_a2)

        # Re-run family A with original key
        (ids_a2, pos_a2), _ = call_no_stdout(core_fim.pack, rows_a, spans_a)
        blob_a2, _ = call_no_stdout(core_modules.compress, ids_a2, pos_a2, key_a1)

        ok_det = (
            np.array_equal(ids_a1, ids_a2)
            and np.array_equal(pos_a1, pos_a2)
            and (blob_a1 == blob_a2)
            and (blob_a1 != blob_a_diffkey)
        )
        detail = "" if ok_det else "Determinism or key-sensitivity check failed across intervening calls"
        record(fam4, "determinism_after_intervening_calls", ok_det, detail)
    except Exception as exc:
        record(fam4, "determinism_after_intervening_calls", False, f"Exception: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Families 5-8: 12-Family Scored MSE Suite (4 distinct regimes)
    # ------------------------------------------------------------------
    suite = build_scored_suite()
    scored_metrics: List[Dict[str, float]] = []
    per_family_report: Dict[str, Dict[str, Any]] = {}

    for item in suite:
        sname = item["name"]
        regime = item["regime"]
        ref = item["ref"]
        try:
            t_start = time.monotonic()
            observer.reset()
            rows_s, spans_s = copy.deepcopy((item["rows"], item["spans"]))
            (ids_s, pos_s), out_p = call_no_stdout(core_fim.pack, rows_s, spans_s)
            if rows_s != item["rows"] or spans_s != item["spans"]:
                record(regime, sname, False, "pack mutated rows or spans")
                continue
            err = check_pack_output(ids_s, pos_s, ref)
            if err is None and out_p != "":
                err = f"pack() wrote to stdout: {out_p[:80]!r}"
            if err is None:
                err = observer.check_pack_trace(item["rows"], ref)

            if err is not None:
                record(regime, sname, False, err)
                continue

            observer.reset()
            blob_s, out_c = call_no_stdout(core_modules.compress, ids_s, pos_s, item["key"])
            if out_c != "":
                record(regime, sname, False, f"compress() wrote to stdout: {out_c[:80]!r}")
                continue
            if check_pack_output(ids_s, pos_s, ref) is not None:
                record(regime, sname, False, "compress mutated ids or positions")
                continue
            cal_s, err = observer.check_compress_trace(ref["ids"], ref["positions"], item["key"])
            if err is not None:
                record(regime, sname, False, err)
                continue
            q_s, err = decode_and_validate_archive(blob_s, cal_s[:, :, 0])
            if err is not None:
                record(regime, sname, False, err)
                continue

            ev = evaluate_replay(cal_s, q_s, ref["moved_prev_idx"], ref["handoff_idx"])
            elapsed = time.monotonic() - t_start

            violations = []
            if not ev["finite"]:
                violations.append("non-finite replay")
            if ev["max_abs_E"] > MAX_EXCURSION:
                violations.append(f"peak={ev['max_abs_E']:.5f}>{MAX_EXCURSION}")
            for metric_key, ceil_val in FAMILY_CEILINGS.items():
                if ev[metric_key] > ceil_val:
                    violations.append(f"{metric_key}={ev[metric_key]:.6f}>{ceil_val}")

            metrics_out = {
                "N": ref["N"],
                "num_rows": ref["num_rows"],
                "sha256": hashlib.sha256(blob_s).hexdigest(),
                "density": round(ref["density"], 6),
                "elapsed_sec": round(elapsed, 3),
                "max_abs_E": ev["max_abs_E"],
                "switch": ev["switch"],
                "preview": ev["preview"],
                "full": ev["full"],
                "shared": ev["shared"],
                "moved": ev["moved"],
                "handoff": ev["handoff"],
            }
            per_family_report[sname] = metrics_out
            scored_metrics.append(ev)
            record(regime, sname, len(violations) == 0, "; ".join(violations), metrics_out)
        except Exception as exc:
            record(regime, sname, False, f"Exception: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 9: Suite aggregate means & resource budget checks
    # ------------------------------------------------------------------
    fam9 = "suite_aggregate_and_resources"
    suite_summary: Dict[str, Any] = {
        "scored_families_completed": len(scored_metrics),
        "per_family": per_family_report,
    }
    if len(scored_metrics) == 12:
        # The family checks enforce the maximum within every regime.
        # Preserve the maxima explicitly so a pooled pass cannot mask a failure.
        suite_summary["worst_by_regime"] = {
            label: {
                k: max(per_family_report[d["name"]][k] for d in suite if d["regime"] == label)
                for k in FAMILY_CEILINGS
            } for label in sorted({d["regime"] for d in suite})
        }
        suite_summary["family_ceilings"] = FAMILY_CEILINGS
        suite_summary["excursion_ceiling"] = MAX_EXCURSION
        means = {}
        for metric_key, ceil_val in SUITE_CEILINGS.items():
            val = sum(m[metric_key] for m in scored_metrics) / 12.0
            means[metric_key] = val
            ok = val <= ceil_val
            headroom_pct = (ceil_val - val) / ceil_val * 100.0
            record(
                fam9,
                f"suite_mean_{metric_key}",
                ok,
                "" if ok else f"suite {metric_key}={val:.6f} > ceiling {ceil_val}",
                {"value": val, "ceiling": ceil_val, "headroom_pct": round(headroom_pct, 2)},
            )
        suite_summary["means"] = means
        suite_summary["ceilings"] = SUITE_CEILINGS
        suite_summary["max_abs_E_overall"] = max(m["max_abs_E"] for m in scored_metrics)
    else:
        for metric_key in SUITE_CEILINGS:
            record(
                fam9,
                f"suite_mean_{metric_key}",
                False,
                f"Only {len(scored_metrics)}/12 scored families completed validly",
            )

    # Resource checks include scoring, before report serialization
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss_kib = max(rss_self, rss_child)
    wall_sec = time.monotonic() - t0
    record(
        fam9,
        "memory_budget_3gib",
        peak_rss_kib <= MAX_RSS_KIB,
        "" if peak_rss_kib <= MAX_RSS_KIB else f"Peak RSS {peak_rss_kib / 1024:.1f} MiB > 3072 MiB",
        {"peak_rss_mib": round(peak_rss_kib / 1024.0, 2)},
    )
    record(
        fam9,
        "wall_time_budget",
        wall_sec <= MAX_WALL_SEC,
        "" if wall_sec <= MAX_WALL_SEC else f"Elapsed {wall_sec:.2f}s > {MAX_WALL_SEC}s",
        {"wall_sec": round(wall_sec, 3)},
    )

    return _finalize(cases_log, families_summary, suite_summary, t0)


def _finalize(
    cases_log: List[Dict[str, Any]],
    families_summary: Dict[str, Dict[str, int]],
    suite_summary: Dict[str, Any],
    t0: float,
) -> int:
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    rss_kib = max(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families_summary,
        "cases": cases_log,
        "suite_metrics": suite_summary,
        "resources": {
            "wall_sec": round(time.monotonic() - t0, 3),
            "peak_rss_mib": round(rss_kib / 1024.0, 2),
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"[verifier] pass={passed}/{total} fail={failed} reward={reward:.1f} wall={payload['resources']['wall_sec']}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{
                "family": "verifier_fatal",
                "name": "unhandled_exception",
                "passed": False,
                "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
            }],
        }
        RESULTS_PATH.write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        REWARD_PATH.write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
