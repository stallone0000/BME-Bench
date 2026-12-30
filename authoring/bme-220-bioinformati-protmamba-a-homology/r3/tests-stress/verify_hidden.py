#!/usr/bin/env python3
"""Hidden verifier for progressive protein context archiving."""

import copy
import hashlib
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np

# Frozen workspace integrity expectations (derived strictly from starter environment)
FROZEN_FULL_SHA256 = {
    "core/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "core/utils.py": "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16",
}
FROZEN_PREFIX_SPECS = {
    "core/fim.py": (
        4238,
        "5e5cded2c8d1562341d1ddbe4d9e58df6986530b6e61bfbb7310b9078dd2b4df",
    ),
    "core/modules.py": (
        1897,
        "142b51ae48e0a5c4672588a30e9df8247b9df3b7eb9b7e863eb2af6fbb57d757",
    ),
}

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
CORE_AA = "LAGVSERTIDPKQNFYMHWC"
RARE_AA = "XBUZO"
AA_TO_ID = {aa: i + 4 for i, aa in enumerate(ALPHABET)}

LANES = 12
TILE_SIZE = 32
RECORD_BYTES = 19
MAX_EXCURSION = 1.56
MAX_RSS_KIB = 3145728  # 3 GiB
MAX_WALL_SEC = 580.0

SUITE_CEILINGS = {
    "switch": 0.00363,
    "preview": 1.29e-13,
    "full": 1.30e-13,
    "shared": 0.0492,
    "moved": 0.0608,
    "handoff": 0.0499,
}
FAMILY_CEILINGS = {
    "switch": 0.00433,
    "preview": 1.33e-13,
    "full": 1.34e-13,
    "shared": 0.0547,
    "moved": 0.0635,
    "handoff": 0.0526,
}


def ref_pack(rows, spans):
    """Independent reference sequence packer derived directly from CONTRACT.md."""
    out_ids = []
    out_pos = []
    chain_ends = []
    moved_preceding = []
    raw_starts = []
    raw_tuples = []
    raw_flat = []
    expected_windows = {}

    raw_cursor = 0
    for row, row_spans in zip(rows, spans):
        cleaned = row.replace("-", "").upper()
        L = len(cleaned)
        raw_row = [0] + [AA_TO_ID[ch] for ch in cleaned]
        r_start = raw_cursor
        r_end = raw_cursor + len(raw_row)
        raw_starts.append(r_start)
        raw_tuples.append((r_start, r_end))
        raw_flat.extend(raw_row)
        expected_windows[r_start] = [(r_start + 1 + a, r_start + 1 + b) for a, b in row_spans]
        raw_cursor = r_end

        body_ids = [0]
        body_pos = [0]
        tail_ids = []
        tail_pos = []
        cur = 0
        for idx, (a, b) in enumerate(row_spans):
            marker = 33 + idx
            for i in range(cur, a):
                body_ids.append(AA_TO_ID[cleaned[i]])
                body_pos.append(i + 1)
            body_ids.append(marker)
            body_pos.append(a + 1)
            tail_ids.append(marker)
            tail_pos.append(a + 1)
            for i in range(a, b):
                tail_ids.append(AA_TO_ID[cleaned[i]])
                tail_pos.append(i + 1)
            cur = b
        for i in range(cur, L):
            body_ids.append(AA_TO_ID[cleaned[i]])
            body_pos.append(i + 1)

        base_offset = len(out_ids)
        if row_spans:
            body_ids.append(2)
            body_pos.append(0)
            out_ids.extend(body_ids)
            out_pos.extend(body_pos)
            # Track indices of tokens immediately preceding each appended residue
            tail_cursor = base_offset + len(body_ids)
            for a, b in row_spans:
                span_len = b - a
                # marker is at tail_cursor, residues at tail_cursor+1 .. tail_cursor+span_len
                for k in range(span_len):
                    moved_preceding.append(tail_cursor + k)
                tail_cursor += 1 + span_len
            out_ids.extend(tail_ids)
            out_pos.extend(tail_pos)
        else:
            out_ids.extend(body_ids)
            out_pos.extend(body_pos)
        chain_ends.append(len(out_ids) - 1)

    meta = {
        "chain_ends": chain_ends,
        "moved_preceding": np.asarray(moved_preceding, dtype=np.int64),
        "raw_flat": raw_flat,
        "raw_tuples": raw_tuples,
        "expected_windows": expected_windows,
    }
    return (
        np.asarray(out_ids, dtype=np.int64),
        np.asarray(out_pos, dtype=np.int64),
        meta,
    )


def decode_and_validate_archive(blob, X):
    """Strictly validate 19-byte/lane tile format and bounds against X (shape (N, 12))."""
    N = X.shape[0]
    if type(blob) is not bytes:
        return False, f"expected bytes, got {type(blob).__name__}", None, None
    n_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    expected_len = n_tiles * LANES * RECORD_BYTES
    if len(blob) != expected_len:
        return False, f"bad archive length {len(blob)} != {expected_len}", None, None

    raw = np.frombuffer(blob, dtype=np.uint8).reshape(n_tiles, LANES, RECORD_BYTES)
    lo = raw[:, :, :16] & 0x0F
    hi = (raw[:, :, :16] >> 4) & 0x0F
    nib = np.empty((n_tiles, LANES, TILE_SIZE), dtype=np.uint8)
    nib[:, :, 0::2] = lo
    nib[:, :, 1::2] = hi
    signed_nib = np.where(nib >= 8, nib.astype(np.int8) - 16, nib.astype(np.int8))

    w = (
        raw[:, :, 16].astype(np.uint32)
        | (raw[:, :, 17].astype(np.uint32) << 8)
        | (raw[:, :, 18].astype(np.uint32) << 16)
    )
    k = w & 0x7
    if np.any(k > 4):
        bad = np.argwhere(k > 4)[0]
        return False, f"refinement count k={int(k[bad[0], bad[1]])} > 4 at tile={bad[0]} lane={bad[1]}", None, None

    # All bits at and above 3 + 5*k must be zero
    shifts = 3 + 5 * k
    upper = w >> shifts
    if np.any(upper != 0):
        bad = np.argwhere(upper != 0)[0]
        return False, f"nonzero upper bits in refinement word at tile={bad[0]} lane={bad[1]}", None, None

    refined = np.zeros((n_tiles, LANES, TILE_SIZE), dtype=bool)
    prev_off = np.full((n_tiles, LANES), -1, dtype=np.int32)
    for j in range(4):
        active = j < k
        off = ((w >> (3 + 5 * j)) & 0x1F).astype(np.int32)
        if np.any(active & (off <= prev_off)):
            bad = np.argwhere(active & (off <= prev_off))[0]
            return False, f"refinement offsets not strictly increasing at tile={bad[0]} lane={bad[1]}", None, None
        prev_off = np.where(active, off, prev_off)
        if np.any(active):
            t_idx, l_idx = np.nonzero(active)
            refined[t_idx, l_idx, off[t_idx, l_idx]] = True

    P_all = signed_nib.transpose(0, 2, 1).reshape(n_tiles * TILE_SIZE, LANES)
    ref_all = refined.transpose(0, 2, 1).reshape(n_tiles * TILE_SIZE, LANES)

    # Check unused padding offsets in last tile
    if n_tiles * TILE_SIZE > N:
        if np.any(P_all[N:] != 0):
            return False, "nonzero nibble in unused padding offset", None, None
        if np.any(ref_all[N:]):
            return False, "refinement flag set in unused padding offset", None, None

    P = P_all[:N].astype(np.float64)
    ref_live = ref_all[:N]
    Q = P + 0.5 * ref_live.astype(np.float64)

    fl = np.floor(X)
    ce = np.ceil(X)
    if np.any(Q < fl) or np.any(Q > ce):
        bad = np.argwhere((Q < fl) | (Q > ce))[0]
        t0, l0 = int(bad[0]), int(bad[1])
        return (
            False,
            f"Q out of [floor(X), ceil(X)] at t={t0} l={l0}: X={X[t0,l0]}, Q={Q[t0,l0]}",
            None,
            None,
        )

    exact_int = X == fl
    if np.any(exact_int & (Q != X)):
        bad = np.argwhere(exact_int & (Q != X))[0]
        return False, f"exact integer X violated at t={bad[0]} l={bad[1]}", None, None
    if np.any(exact_int & ref_live):
        bad = np.argwhere(exact_int & ref_live)[0]
        return False, f"exact integer offset refined at t={bad[0]} l={bad[1]}", None, None

    return True, "ok", P, Q


def replay_and_score(P, Q, sig, chain_ends, moved_preceding, compute_six=True):
    """Exact sequential float64 replay of U, V, R, Z, Y and 6 metrics."""
    N = sig.shape[0]
    X = sig[:, :, 0]
    A = sig[:, :, 1:4]
    B = sig[:, :, 4:7]
    C = sig[:, :, 7:10]

    dU = B * (P - X)[:, :, None]
    dV = B * (Q - X)[:, :, None]

    U = np.empty((N, LANES, 3), dtype=np.float64)
    V = np.empty((N, LANES, 3), dtype=np.float64)
    u = np.zeros((LANES, 3), dtype=np.float64)
    v = np.zeros((LANES, 3), dtype=np.float64)
    for t in range(N):
        At = A[t]
        u = At * u + dU[t]
        v = At * v + dV[t]
        U[t] = u
        V[t] = v

    R = np.einsum("tlj,tlj->tl", C, V)
    pair_in = (R[:, 0::2] + R[:, 1::2]) / math.sqrt(2.0)

    Z = np.empty((N, 6), dtype=np.float64)
    z = np.zeros((6,), dtype=np.float64)
    for t in range(N):
        z = 0.985 * z + pair_in[t]
        Z[t] = z

    finite_ok = bool(np.all(np.isfinite(U)) and np.all(np.isfinite(V)) and np.all(np.isfinite(Z)))
    max_u = float(np.max(np.abs(U))) if N > 0 else 0.0
    max_v = float(np.max(np.abs(V))) if N > 0 else 0.0
    max_z = float(np.max(np.abs(Z))) if N > 0 else 0.0
    max_abs = max(max_u, max_v, max_z)

    out = {
        "finite": finite_ok,
        "max_u": max_u,
        "max_v": max_v,
        "max_z": max_z,
        "max_abs": max_abs,
    }
    if not compute_six:
        return out

    # Y[t, l] = R[t, l] + 0.65 * Z[t, l // 2]
    Y = R + 0.65 * np.repeat(Z, 2, axis=1)

    # K: union of final live tokens of tiles and final serialized tokens of chains
    n_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    tile_ends = [min(TILE_SIZE * tau + TILE_SIZE - 1, N - 1) for tau in range(n_tiles)]
    K = np.asarray(sorted(set(tile_ends) | set(chain_ends)), dtype=np.int64)
    switch_mse = float(np.mean((U[K] - V[K]) ** 2))

    # Dp = {27, 43, 59, ...} ∩ [0, N)
    Dp = np.arange(27, N, 16, dtype=np.int64)
    dp_err = np.einsum("tlj,tlj->tl", C[Dp], U[Dp - 16])
    preview_mse = float(np.mean(dp_err.sum(axis=1) ** 2) / LANES)

    # Dq = {35, 51, 67, ...} ∩ [0, N)
    Dq = np.arange(35, N, 16, dtype=np.int64)
    dq_err = np.einsum("tlj,tlj->tl", C[Dq], V[Dq - 16])
    full_mse = float(np.mean(dq_err.sum(axis=1) ** 2) / LANES)

    # Shared: mean of Z^2 over 6N entries
    shared_mse = float(np.mean(Z ** 2))

    # Moved: mean of Y^2 at t in M across all 12 lanes
    moved_mse = float(np.mean(Y[moved_preceding] ** 2))

    # Handoff: weighted average of G[t]
    h = np.zeros(N, dtype=np.float64)
    prev_start = 0
    for c_end in chain_ends:
        h[c_end] = 4.0
        lo = max(prev_start, c_end - 3)
        if lo < c_end:
            h[lo:c_end] = 1.0
        prev_start = c_end + 1
    G = (np.sum(U ** 2, axis=(1, 2)) + np.sum(V ** 2, axis=(1, 2)) + np.sum(Z ** 2, axis=1)) / 78.0
    handoff_mse = float(np.sum(h * G) / np.sum(h))

    out["metrics"] = {
        "switch": switch_mse,
        "preview": preview_mse,
        "full": full_mse,
        "shared": shared_mse,
        "moved": moved_mse,
        "handoff": handoff_mse,
    }
    return out


# ---------------- Synthetic Hidden Family Generators ----------------

def _decorate_msa_row(rng, clean_seq, gap_prob, lower_prob):
    chars = []
    for ch in clean_seq:
        if rng.random() < gap_prob:
            chars.append("-" * int(rng.integers(1, 4)))
        if rng.random() < lower_prob:
            chars.append(ch.lower())
        else:
            chars.append(ch)
    if rng.random() < gap_prob:
        chars.append("-")
    return "".join(chars)


def _sample_disjoint_spans(rng, L, target_cov, max_spans=5, allow_touching=False):
    if L < 2 or target_cov <= 0.0:
        return []
    n_spans = int(rng.integers(1, min(max_spans, L) + 1))
    total_len = max(1, min(L, int(round(L * target_cov))))
    if total_len < n_spans:
        n_spans = total_len

    # Partition total_len into n_spans positive lengths
    cuts = sorted(rng.choice(np.arange(1, total_len), size=n_spans - 1, replace=False).tolist()) if n_spans > 1 else []
    pts = [0] + cuts + [total_len]
    lengths = [pts[i + 1] - pts[i] for i in range(n_spans)]

    slack = L - total_len
    if allow_touching:
        # Distribute slack across n_spans + 1 gaps (>= 0)
        gaps = rng.multinomial(slack, [1.0 / (n_spans + 1)] * (n_spans + 1)).tolist()
    else:
        min_inner = max(0, n_spans - 1)
        if slack >= min_inner:
            extra = rng.multinomial(slack - min_inner, [1.0 / (n_spans + 1)] * (n_spans + 1)).tolist()
            gaps = [extra[0]] + [1 + extra[i] for i in range(1, n_spans)] + [extra[n_spans]]
        else:
            gaps = rng.multinomial(slack, [1.0 / (n_spans + 1)] * (n_spans + 1)).tolist()

    spans = []
    pos = gaps[0]
    for i, slen in enumerate(lengths):
        a = pos
        b = a + slen
        spans.append((int(a), int(b)))
        pos = b + gaps[i + 1]
    return spans


def _mutate_from_ancestor(rng, ancestor, target_len, sub_rate, rare_prob):
    # Resize via random indel/slice from ancestor then point-mutate
    seq = list(ancestor)
    while len(seq) < target_len:
        idx = int(rng.integers(0, len(seq) + 1))
        aa = RARE_AA[int(rng.integers(0, len(RARE_AA)))] if rng.random() < rare_prob else CORE_AA[int(rng.integers(0, len(CORE_AA)))]
        seq.insert(idx, aa)
    while len(seq) > target_len:
        idx = int(rng.integers(0, len(seq)))
        seq.pop(idx)
    for i in range(target_len):
        if rng.random() < sub_rate:
            seq[i] = RARE_AA[int(rng.integers(0, len(RARE_AA)))] if rng.random() < rare_prob else CORE_AA[int(rng.integers(0, len(CORE_AA)))]
    return "".join(seq)


def _calibrate_family_density(rows, spans, target_density):
    """Verify and compute serialized N and moved density for a generated family."""
    n_tok = 0
    moved = 0
    for r, sp in zip(rows, spans):
        L = len(r.replace("-", ""))
        if sp:
            n_tok += 1 + L + 1 + 2 * len(sp)
            moved += sum(b - a for a, b in sp)
        else:
            n_tok += 1 + L
    return n_tok, moved, moved / n_tok


def generate_scored_suite():
    """Generate 12 independent hidden scored families across 4 biological regimes."""
    specs = [
        # Regime 1: Short dense homolog chains (high handoff & checkpoint frequency)
        ("short_dense_chains", "R1_F1", 20260101, 410011, 150, (48, 86), 0.078, 0.14, 0.18, 0.02, False, "short"),
        ("short_dense_chains", "R1_F2", 20260102, 410029, 175, (52, 92), 0.112, 0.10, 0.22, 0.03, True, "short"),
        ("short_dense_chains", "R1_F3", 20260103, 410047, 130, (60, 108), 0.140, 0.16, 0.15, 0.04, True, "short"),
        # Regime 2: Long multidomain homologs (long uninterrupted runs + cross-tile blocks)
        ("long_homologs", "R2_F1", 20260201, 520103, 14, (740, 1010), 0.084, 0.08, 0.10, 0.02, False, "long"),
        ("long_homologs", "R2_F2", 20260202, 520127, 18, (640, 920), 0.115, 0.12, 0.12, 0.03, False, "long"),
        ("long_homologs", "R2_F3", 20260203, 520151, 19, (740, 990), 0.138, 0.06, 0.08, 0.01, True, "long"),
        # Regime 3: Heterogeneous bimodal lengths & touching-span bursts
        ("heterogeneous_bursts", "R3_F1", 20260301, 630211, 62, (12, 680), 0.068, 0.15, 0.20, 0.05, True, "bimodal"),
        ("heterogeneous_bursts", "R3_F2", 20260302, 630239, 74, (10, 590), 0.108, 0.11, 0.16, 0.04, True, "bimodal"),
        ("heterogeneous_bursts", "R3_F3", 20260303, 630263, 56, (15, 760), 0.136, 0.09, 0.25, 0.06, True, "bimodal"),
        # Regime 4: Low-complexity tandem repeats, conserved motifs & rare alphabet
        ("low_complexity_repeats", "R4_F1", 20260401, 740309, 32, (190, 275), 0.073, 0.24, 0.28, 0.18, False, "repeat"),
        ("low_complexity_repeats", "R4_F2", 20260402, 740333, 48, (220, 340), 0.113, 0.20, 0.22, 0.22, True, "repeat"),
        ("low_complexity_repeats", "R4_F3", 20260403, 740357, 28, (360, 540), 0.136, 0.18, 0.30, 0.25, True, "repeat"),
    ]

    # Choose the first valid draw in each stratum, checking only public input bounds.
    gen=np.random.default_rng(9001316657444004151)
    for _ in range(100):
        families=[]
        chosen=[]
        for spec in specs:
            for _ in range(1000):
                seed,key=map(int,gen.integers(0,2**31,size=2))
                try:
                    draw([(*spec[:2],seed,key,*spec[4:])],families)
                except AssertionError as exc:
                    if 'out of' not in str(exc): raise
                    continue
                chosen.append((seed,key))
                break
        if len(families)==12 and .10<=np.mean([f["density"] for f in families])<=.12:
            print("Seeds and keys",chosen,flush=True)
            return families
    raise RuntimeError("input bounds")

def draw(specs,families):
    for regime, fid, seed, key, n_rows, len_range, target_dens, gap_p, lower_p, rare_p, touch, mode in specs:
        rng = np.random.Generator(np.random.PCG64(seed))
        lo_len, hi_len = len_range

        # Build ancestral template
        if mode == "repeat":
            motif_len = int(rng.integers(7, 17))
            motif = "".join(ALPHABET[int(rng.integers(0, len(ALPHABET)))] for _ in range(motif_len))
            anc_len = (lo_len + hi_len) // 2
            ancestor = (motif * (anc_len // motif_len + 2))[:anc_len]
        else:
            anc_len = (lo_len + hi_len) // 2
            ancestor = "".join(CORE_AA[int(rng.integers(0, len(CORE_AA)))] for _ in range(anc_len))

        clean_rows = []
        raw_rows = []
        for r_idx in range(n_rows):
            if mode == "bimodal":
                if r_idx % 4 == 0:
                    L = int(rng.integers(int(hi_len * 0.55), hi_len + 1))
                else:
                    L = int(rng.integers(lo_len, min(60, hi_len) + 1))
            else:
                L = int(rng.integers(lo_len, hi_len + 1))
            L = max(1, min(1024, L))
            sub_rate = 0.08 if mode == "repeat" else (0.18 if mode == "long" else 0.25)
            cseq = _mutate_from_ancestor(rng, ancestor, L, sub_rate, rare_p)
            clean_rows.append(cseq)
            raw_rows.append(_decorate_msa_row(rng, cseq, gap_p, lower_p))

        # Assign spans to hit target_dens cleanly while mixing 0-span and high-coverage rows
        spans = []
        for r_idx, cseq in enumerate(clean_rows):
            L = len(cseq)
            if mode == "bimodal":
                # Mix unmasked rows and heavily masked rows (up to 65% coverage)
                if r_idx % 5 == 1:
                    spans.append([])
                elif r_idx % 5 == 2 and L >= 20:
                    cov = min(0.65, target_dens * 2.2)
                    spans.append(_sample_disjoint_spans(rng, L, cov, max_spans=5, allow_touching=True))
                else:
                    cov = target_dens * float(rng.uniform(0.5, 1.3))
                    spans.append(_sample_disjoint_spans(rng, L, cov, max_spans=4, allow_touching=touch))
            else:
                if r_idx % 6 == 0:
                    spans.append([])
                else:
                    cov = min(0.50, target_dens * float(rng.uniform(0.85, 1.55)))
                    spans.append(_sample_disjoint_spans(rng, L, cov, max_spans=5, allow_touching=touch))

        # Ensure exact contract invariants (7000 <= N <= 16384, density in [0.06, 0.15])
        N, moved, dens = _calibrate_family_density(raw_rows, spans, target_dens)
        # Trim rows if N > 16384
        while N > 16384 and len(raw_rows) > 1:
            raw_rows.pop()
            clean_rows.pop()
            spans.pop()
            N, moved, dens = _calibrate_family_density(raw_rows, spans, target_dens)
        assert 7000 <= N <= 16384, f"{fid}: N={N} out of [7000, 16384]"
        assert 0.06 <= dens <= 0.15, f"{fid}: density={dens:.4f} out of [0.06, 0.15]"

        families.append({
            "regime": regime,
            "id": fid,
            "rows": raw_rows,
            "spans": spans,
            "key": key,
            "N": N,
            "moved": moved,
            "density": dens,
        })

def generate_boundary_cases():
    """Diverse boundary, full-domain, and format-edge test cases."""
    rng = np.random.Generator(np.random.PCG64(20269999))
    cases = []

    # 1. Minimal single-row 1 residue, no spans (N=2, 30 unused padding slots)
    cases.append(("min_1res_nospan", ["L"], [[]], 0))

    # 2. Minimal single-row 1 residue, complete relocation (N=5)
    cases.append(("min_1res_fullreloc", ["-a-"], [[(0, 1)]], (1 << 31) - 1))

    # 3. Full 25-AA alphabet, gaps, lowercase, 5 touching spans covering 100%
    cases.append((
        "all25_touching_5spans",
        ["--lAgV-sErTiDpK-qNfYmHwCxBuZo--"],
        [[(0, 3), (3, 7), (7, 12), (12, 18), (18, 25)]],
        12345,
    ))

    # 4. Exact tile boundary N=31, N=32, N=33
    cases.append(("tile_N31", ["A" * 30], [[]], 3131))
    cases.append(("tile_N32", ["G" * 31], [[]], 3232))
    cases.append(("tile_N33", ["V" * 32], [[]], 3333))

    # 5. Max row length 1024 with gaps, lowercase, 5 spans including end=1024
    seq1024 = "".join(ALPHABET[int(rng.integers(0, len(ALPHABET)))] for _ in range(1024))
    raw1024 = _decorate_msa_row(rng, seq1024, 0.08, 0.25)
    cases.append((
        "max_row_1024",
        [raw1024],
        [[(0, 40), (40, 85), (300, 450), (700, 750), (980, 1024)]],
        10241024,
    ))

    # 6. Max row count 192 short rows with mixed spans
    rows192 = []
    spans192 = []
    for i in range(192):
        L = int(rng.integers(5, 25))
        c = "".join(CORE_AA[int(rng.integers(0, len(CORE_AA)))] for _ in range(L))
        rows192.append(_decorate_msa_row(rng, c, 0.1, 0.2))
        if i % 3 == 0:
            spans192.append([])
        elif i % 3 == 1:
            spans192.append([(0, L)])
        else:
            m = max(1, L // 2)
            spans192.append([(0, m), (m, L)])
    cases.append(("max_rows_192", rows192, spans192, 192192))

    # 7. Zero moved residues across 40 chains (N ~ 1000)
    rows_nomove = [
        "".join(CORE_AA[int(rng.integers(0, len(CORE_AA)))] for _ in range(24))
        for _ in range(40)
    ]
    cases.append(("zero_moved_multi", rows_nomove, [[] for _ in range(40)], 987654))

    return cases


# ---------------- Verification Runner ----------------

def check_frozen_integrity(workspace):
    errors = []
    for rel, expected_sha in FROZEN_FULL_SHA256.items():
        p = workspace / rel
        if not p.is_file():
            errors.append(f"missing {rel}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected_sha:
            errors.append(f"modified frozen file {rel}: {actual} != {expected_sha}")

    for rel, (plen, expected_sha) in FROZEN_PREFIX_SPECS.items():
        p = workspace / rel
        if not p.is_file():
            errors.append(f"missing {rel}")
            continue
        data = p.read_bytes()
        if len(data) < plen + 1:
            errors.append(f"truncated frozen prefix in {rel}")
            continue
        actual = hashlib.sha256(data[:plen]).hexdigest()
        if actual != expected_sha or data[plen:plen + 1] != b"\n":
            errors.append(f"frozen prefix altered in {rel}")
    return len(errors) == 0, "; ".join(errors) if errors else "ok"


def run_all_checks():
    t_start = time.monotonic()
    workspace = pathlib.Path(os.environ.get("VERIFY_WORKSPACE", "/workspace")).resolve()
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))

    cases_log = []
    families_summary = {}

    def record(family, name, passed, detail="", metrics=None):
        entry = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fsum = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fsum["total"] += 1
        if passed:
            fsum["pass"] += 1
        else:
            fsum["fail"] += 1

    # ---- Family 1: Integrity, Interface, Immutability, Determinism ----
    ok_frozen, frozen_msg = check_frozen_integrity(workspace)
    record("integrity_and_contract", "frozen_source_hashes", ok_frozen, frozen_msg)
    if not ok_frozen:
        return finalize_results(cases_log, families_summary, t_start)

    try:
        import core.utils as core_utils
        import core.fim as core_fim
        import core.modules as core_modules
    except Exception as exc:
        record("integrity_and_contract", "import_modules", False, f"import failed: {exc}")
        return finalize_results(cases_log, families_summary, t_start)
    record("integrity_and_contract", "import_modules", True, "ok")

    # Immutability + Determinism across intervening call
    try:
        rows_a = ["A-cDefG", "HIK-lmn", "PQ--RS"]
        spans_a = [[(1, 3), (4, 6)], [], [(0, 2)]]
        rows_a_snap = copy.deepcopy(rows_a)
        spans_a_snap = copy.deepcopy(spans_a)

        ids_a1, pos_a1 = core_fim.pack(rows_a, spans_a)
        mut_pack = (rows_a != rows_a_snap) or (spans_a != spans_a_snap)
        type_ok = (
            isinstance(ids_a1, np.ndarray)
            and isinstance(pos_a1, np.ndarray)
            and ids_a1.ndim == 1
            and pos_a1.ndim == 1
            and ids_a1.dtype == np.dtype("int64")
            and pos_a1.dtype == np.dtype("int64")
            and ids_a1.flags["C_CONTIGUOUS"]
            and pos_a1.flags["C_CONTIGUOUS"]
        )
        ids_a1_copy = ids_a1.copy()
        pos_a1_copy = pos_a1.copy()
        blob_a1 = core_modules.compress(ids_a1, pos_a1, 7771)
        mut_comp = (not np.array_equal(ids_a1, ids_a1_copy)) or (not np.array_equal(pos_a1, pos_a1_copy))

        record(
            "integrity_and_contract",
            "types_and_immutability",
            (not mut_pack) and (not mut_comp) and type_ok and (type(blob_a1) is bytes),
            f"mut_pack={mut_pack} mut_comp={mut_comp} type_ok={type_ok} bytes={type(blob_a1) is bytes}",
        )

        # Intervening unrelated call
        ids_b, pos_b = core_fim.pack(["WWWWYYYY", "CCCCDDDD", "EEEEFFFF"], [[(0, 4)], [(2, 6)], []])
        _ = core_modules.compress(ids_b, pos_b, 99991)

        # Repeat A
        ids_a2, pos_a2 = core_fim.pack(rows_a, spans_a)
        blob_a2 = core_modules.compress(ids_a2, pos_a2, 7771)
        det_ok = np.array_equal(ids_a1, ids_a2) and np.array_equal(pos_a1, pos_a2) and (blob_a1 == blob_a2)
        record("integrity_and_contract", "determinism_after_intervening", det_ok, "ok" if det_ok else "non-deterministic output")
    except Exception as exc:
        record("integrity_and_contract", "types_and_immutability", False, f"exception: {exc}")

    # ---- Family 2: Anti-bypass Integration Probes ----
    # 2A: Pack upstream path observation + return pass-through
    try:
        probe_rows = ["A-cDeF", "GH-iK", "KLMN-op"]
        probe_spans = [[(1, 3)], [], [(0, 2), (3, 6)]]
        exp_ids, exp_pos, exp_meta = ref_pack(probe_rows, probe_spans)

        tok_calls = []
        apply_calls = []
        split_calls = []

        orig_tok = core_utils.tokenizer
        orig_apply = core_fim.SegmentBatch.apply
        orig_split = core_fim.SpanBatch.split_sequences

        def spy_tok(seq_list, *args, **kwargs):
            batch = list(seq_list)
            tok_calls.append(batch.copy())
            return orig_tok(batch, *args, **kwargs)

        def spy_apply(self, sequences, tuples):
            win_snap = copy.deepcopy(getattr(self, "windows", None))
            seq_flat = np.asarray(sequences, dtype=np.int64).reshape(-1).tolist()
            tup_snap = [(int(a), int(b)) for a, b in tuples]
            apply_calls.append({
                "is_span_batch": isinstance(self, core_fim.SpanBatch),
                "add_position_ids": bool(getattr(self, "add_position_ids", False)),
                "windows": win_snap,
                "seq_flat": seq_flat,
                "tuples": tup_snap,
            })
            return orig_apply(self, sequences, tup_snap)

        def spy_split(self, sequences, t, masked_tuples):
            split_calls.append((tuple(int(x) for x in t), [(int(a), int(b)) for a, b in masked_tuples]))
            return orig_split(self, sequences, t, masked_tuples)

        # Patch tokenizer both on core.utils and on any workspace module holding orig_tok
        patched_tok_mods = []
        core_utils.tokenizer = spy_tok
        for mod in list(sys.modules.values()):
            if mod is not None and getattr(mod, "__name__", "").startswith("core"):
                if getattr(mod, "tokenizer", None) is orig_tok:
                    setattr(mod, "tokenizer", spy_tok)
                    patched_tok_mods.append(mod)
        core_fim.SegmentBatch.apply = spy_apply
        core_fim.SpanBatch.split_sequences = spy_split
        try:
            got_ids, got_pos = core_fim.pack(probe_rows, probe_spans)
        finally:
            core_utils.tokenizer = orig_tok
            for mod in patched_tok_mods:
                setattr(mod, "tokenizer", orig_tok)
            core_fim.SegmentBatch.apply = orig_apply
            core_fim.SpanBatch.split_sequences = orig_split

        flat_tok_rows = [r for call in tok_calls for r in call]
        tok_ok = len(tok_calls) >= 1 and flat_tok_rows == probe_rows
        apply_ok = False
        apply_detail = ""
        if len(apply_calls) == 1:
            ac = apply_calls[0]
            win = ac["windows"]
            win_ok = (
                isinstance(win, dict)
                and set(win.keys()) == set(exp_meta["expected_windows"].keys())
                and all(
                    isinstance(win[k], list)
                    and [(int(a), int(b)) for a, b in win[k]] == exp_meta["expected_windows"][k]
                    for k in exp_meta["expected_windows"]
                )
            )
            apply_ok = (
                ac["is_span_batch"]
                and ac["add_position_ids"]
                and ac["seq_flat"] == exp_meta["raw_flat"]
                and ac["tuples"] == exp_meta["raw_tuples"]
                and win_ok
            )
            if not apply_ok:
                apply_detail = f"span={ac['is_span_batch']} pos={ac['add_position_ids']} seq={ac['seq_flat']==exp_meta['raw_flat']} tup={ac['tuples']==exp_meta['raw_tuples']} win={win_ok}"
        else:
            apply_detail = f"apply_calls={len(apply_calls)}"

        split_ok = len(split_calls) == len(probe_rows)
        val_ok = np.array_equal(got_ids, exp_ids) and np.array_equal(got_pos, exp_pos)
        record(
            "anti_bypass_integration",
            "pack_upstream_path_observation",
            tok_ok and apply_ok and split_ok and val_ok,
            f"tok={tok_ok} apply={apply_ok}({apply_detail}) split={split_ok} val={val_ok}",
        )

        # Return-value pass-through probe on SegmentBatch.apply
        def perturb_apply(self, sequences, tuples):
            out_i, out_p = orig_apply(self, sequences, tuples)
            out_i = list(out_i)
            out_p = list(out_p)
            out_i[1] = 28 if out_i[1] != 28 else 27
            out_p[1] = 7
            return out_i, out_p

        core_fim.SegmentBatch.apply = perturb_apply
        try:
            p_ids, p_pos = core_fim.pack(probe_rows, probe_spans)
        finally:
            core_fim.SegmentBatch.apply = orig_apply

        exp_alt_i = 28 if exp_ids[1] != 28 else 27
        passthrough_ok = (int(p_ids[1]) == exp_alt_i) and (int(p_pos[1]) == 7)
        record(
            "anti_bypass_integration",
            "pack_return_passthrough",
            passthrough_ok,
            f"got=({p_ids[1]}, {p_pos[1]}) expected=({exp_alt_i}, 7)",
        )
    except Exception as exc:
        record("anti_bypass_integration", "pack_upstream_path_observation", False, f"exception: {exc}")

    # 2B: Compress upstream calibration observation + perturbation probes
    try:
        p_rows = ["LAGVSERTIDPKQNFYMHWC" * 4, "MKQNFYMHWCXBUZOLAGVS" * 3]
        p_spans = [[(5, 18), (40, 52)], [(10, 22)]]
        p_ids, p_pos, p_meta = ref_pack(p_rows, p_spans)
        base_key = 54321

        orig_cal = core_modules.calibrate
        orig_fwd = core_modules.PositionBlock.forward

        def patch_calibrate(fn):
            patched = []
            core_modules.calibrate = fn
            for mod in list(sys.modules.values()):
                if mod is not None and getattr(mod, "__name__", "").startswith("core"):
                    if getattr(mod, "calibrate", None) is orig_cal:
                        setattr(mod, "calibrate", fn)
                        patched.append(mod)
            return patched

        def unpatch_calibrate(patched):
            core_modules.calibrate = orig_cal
            for mod in patched:
                setattr(mod, "calibrate", orig_cal)

        # Probe 1: calibrate & PositionBlock.forward called with exact inputs
        cal_calls = []
        fwd_calls = [0]

        def spy_cal(ids_in, pos_in, key_in):
            cal_calls.append((np.array_equal(ids_in, p_ids), np.array_equal(pos_in, p_pos), key_in == base_key))
            return orig_cal(ids_in, pos_in, key_in)

        def spy_fwd(self, input_ids, position_ids):
            fwd_calls[0] += 1
            return orig_fwd(self, input_ids, position_ids)

        patched = patch_calibrate(spy_cal)
        core_modules.PositionBlock.forward = spy_fwd
        try:
            base_blob = core_modules.compress(p_ids, p_pos, base_key)
        finally:
            unpatch_calibrate(patched)
            core_modules.PositionBlock.forward = orig_fwd

        base_sig = orig_cal(p_ids, p_pos, base_key)
        ok_fmt, fmt_msg, P_base, Q_base = decode_and_validate_archive(base_blob, base_sig[:, :, 0])
        rep_base = replay_and_score(P_base, Q_base, base_sig, p_meta["chain_ends"], p_meta["moved_preceding"], compute_six=False) if ok_fmt else {"finite": False, "max_abs": 99.0}
        cal_ok = (
            len(cal_calls) >= 1
            and all(all(c) for c in cal_calls)
            and fwd_calls[0] >= 1
            and ok_fmt
            and rep_base["finite"]
            and rep_base["max_abs"] <= MAX_EXCURSION
        )
        record(
            "anti_bypass_integration",
            "compress_calibrate_observation",
            cal_ok,
            f"cal_calls={cal_calls} fwd={fwd_calls[0]} fmt={fmt_msg} max_abs={rep_base['max_abs']:.4f}",
        )

        # Probe 2: Signal X shift + exact integer injections
        int_positions = [
            (0, 0, -7.0), (1, 1, 7.0), (7, 2, 0.0), (15, 3, -3.0), (31, 4, 4.0),
            (32, 5, -1.0), (45, 6, 2.0), (63, 7, -6.0), (80, 8, 5.0), (99, 9, -2.0),
            (111, 10, 1.0), (127, 11, -5.0), (140, 0, 3.0), (155, 6, 0.0),
        ]

        def int_shift_cal(ids_in, pos_in, key_in):
            sig = orig_cal(ids_in, pos_in, key_in).copy()
            # Shift X so many legal ranges are disjoint from base_sig
            x = sig[:, :, 0]
            sig[:, :, 0] = np.where(x >= 0.0, np.maximum(-6.8, x - 2.3), np.minimum(6.8, x + 2.3))
            for t_i, l_i, val in int_positions:
                if t_i < sig.shape[0]:
                    sig[t_i, l_i, 0] = val
            return sig

        patched = patch_calibrate(int_shift_cal)
        try:
            int_blob = core_modules.compress(p_ids, p_pos, base_key)
        finally:
            unpatch_calibrate(patched)

        int_sig = int_shift_cal(p_ids, p_pos, base_key)
        ok_int_fmt, int_msg, P_int, Q_int = decode_and_validate_archive(int_blob, int_sig[:, :, 0])
        rep_int = replay_and_score(P_int, Q_int, int_sig, p_meta["chain_ends"], p_meta["moved_preceding"], compute_six=False) if ok_int_fmt else {"finite": False, "max_abs": 99.0}
        changed_sig = int_blob != base_blob
        record(
            "anti_bypass_integration",
            "compress_signal_shift_and_exact_integers",
            ok_int_fmt and changed_sig and rep_int["finite"] and rep_int["max_abs"] <= MAX_EXCURSION,
            f"fmt={int_msg} changed={changed_sig} max_abs={rep_int['max_abs']:.4f}",
        )

        # Probe 3: Permute B & C and alter A within (0, 1)
        def abc_perturb_cal(ids_in, pos_in, key_in):
            sig = orig_cal(ids_in, pos_in, key_in).copy()
            # Alter A strictly within (0, 1) and permute B and C components
            sig[:, :, 1:4] = np.clip(0.86 * sig[:, :, [3, 1, 2]] + 0.06, 0.05, 0.992)
            sig[:, :, 4:7] = sig[:, :, [6, 4, 5]]
            sig[:, :, 7:10] = sig[:, :, [8, 9, 7]]
            return sig

        patched = patch_calibrate(abc_perturb_cal)
        try:
            abc_blob = core_modules.compress(p_ids, p_pos, base_key)
        finally:
            unpatch_calibrate(patched)

        abc_sig = abc_perturb_cal(p_ids, p_pos, base_key)
        ok_abc_fmt, abc_msg, P_abc, Q_abc = decode_and_validate_archive(abc_blob, abc_sig[:, :, 0])
        rep_abc = replay_and_score(P_abc, Q_abc, abc_sig, p_meta["chain_ends"], p_meta["moved_preceding"], compute_six=False) if ok_abc_fmt else {"finite": False, "max_abs": 99.0}
        record(
            "anti_bypass_integration",
            "compress_abc_perturbation",
            ok_abc_fmt and rep_abc["finite"] and rep_abc["max_abs"] <= MAX_EXCURSION,
            f"fmt={abc_msg} max_abs={rep_abc['max_abs']:.4f}",
        )

        # Probe 4: Key change with disjoint legal decoded ranges must change bytes
        alt_key = 987654321
        alt_blob = core_modules.compress(p_ids, p_pos, alt_key)
        alt_sig = orig_cal(p_ids, p_pos, alt_key)
        ok_alt_fmt, alt_msg, P_alt, Q_alt = decode_and_validate_archive(alt_blob, alt_sig[:, :, 0])
        rep_alt = replay_and_score(P_alt, Q_alt, alt_sig, p_meta["chain_ends"], p_meta["moved_preceding"], compute_six=False) if ok_alt_fmt else {"finite": False, "max_abs": 99.0}
        disjoint_exists = bool(np.any((np.floor(base_sig[:, :, 0]) > np.ceil(alt_sig[:, :, 0])) | (np.floor(alt_sig[:, :, 0]) > np.ceil(base_sig[:, :, 0]))))
        key_changed = (alt_blob != base_blob) if disjoint_exists else True
        record(
            "anti_bypass_integration",
            "compress_key_sensitivity",
            ok_alt_fmt and key_changed and rep_alt["finite"] and rep_alt["max_abs"] <= MAX_EXCURSION,
            f"disjoint={disjoint_exists} changed={alt_blob != base_blob} fmt={alt_msg} max_abs={rep_alt['max_abs']:.4f}",
        )
    except Exception as exc:
        record("anti_bypass_integration", "compress_integration_probes", False, f"exception: {exc}")

    # ---- Family 3: Coordinates, Boundaries, Format & Excursion Stress ----
    for cname, rows, spans, key in generate_boundary_cases():
        try:
            exp_ids, exp_pos, meta = ref_pack(rows, spans)
            got_ids, got_pos = core_fim.pack(rows, spans)
            pack_ok = (
                isinstance(got_ids, np.ndarray)
                and isinstance(got_pos, np.ndarray)
                and got_ids.dtype == np.dtype("int64")
                and got_pos.dtype == np.dtype("int64")
                and got_ids.flags["C_CONTIGUOUS"]
                and got_pos.flags["C_CONTIGUOUS"]
                and np.array_equal(got_ids, exp_ids)
                and np.array_equal(got_pos, exp_pos)
            )
            if not pack_ok:
                record("coordinates_and_boundaries", cname, False, "pack mismatch or bad array metadata")
                continue

            blob = core_modules.compress(got_ids, got_pos, key)
            sig = core_modules.calibrate(got_ids, got_pos, key)
            ok_fmt, fmt_msg, P, Q = decode_and_validate_archive(blob, sig[:, :, 0])
            if not ok_fmt:
                record("coordinates_and_boundaries", cname, False, fmt_msg)
                continue
            rep = replay_and_score(P, Q, sig, meta["chain_ends"], meta["moved_preceding"], compute_six=False)
            exc_ok = rep["finite"] and rep["max_abs"] <= MAX_EXCURSION
            record(
                "coordinates_and_boundaries",
                cname,
                exc_ok,
                f"N={len(got_ids)} max_abs={rep['max_abs']:.4f}",
                metrics={"N": int(len(got_ids)), "max_abs": rep["max_abs"]},
            )
        except Exception as exc:
            record("coordinates_and_boundaries", cname, False, f"exception: {exc}")

    # ---- Families 4..7: 12 Scored Families Across 4 Biological Regimes ----
    scored_families = generate_scored_suite()
    all_family_metrics = []

    for fam in scored_families:
        fid = fam["id"]
        regime = fam["regime"]
        fam_name = f"regime_{regime}"
        try:
            exp_ids, exp_pos, meta = ref_pack(fam["rows"], fam["spans"])
            got_ids, got_pos = core_fim.pack(fam["rows"], fam["spans"])
            if not (np.array_equal(got_ids, exp_ids) and np.array_equal(got_pos, exp_pos)):
                record(fam_name, fid, False, "pack mismatch on scored family")
                continue

            blob = core_modules.compress(got_ids, got_pos, fam["key"])
            sig = core_modules.calibrate(got_ids, got_pos, fam["key"])
            ok_fmt, fmt_msg, P, Q = decode_and_validate_archive(blob, sig[:, :, 0])
            if not ok_fmt:
                record(fam_name, fid, False, fmt_msg)
                continue

            rep = replay_and_score(P, Q, sig, meta["chain_ends"], meta["moved_preceding"], compute_six=True)
            m = rep["metrics"]
            all_family_metrics.append(m)

            fails = []
            if not rep["finite"] or rep["max_abs"] > MAX_EXCURSION:
                fails.append(f"excursion={rep['max_abs']:.6f}>{MAX_EXCURSION}")
            for k_name, ceil_val in FAMILY_CEILINGS.items():
                if m[k_name] > ceil_val:
                    fails.append(f"{k_name}={m[k_name]:.8g}>{ceil_val}")

            detail = "ok" if not fails else "; ".join(fails)
            record(
                fam_name,
                fid,
                len(fails) == 0,
                f"N={fam['N']} dens={fam['density']:.4f} max_abs={rep['max_abs']:.4f} {detail}",
                metrics={**m, "archive_sha256": hashlib.sha256(blob).hexdigest(), "max_abs": rep["max_abs"], "N": fam["N"], "density": fam["density"]},
            )
        except Exception as exc:
            record(fam_name, fid, False, f"exception: {exc}")

    # ---- Family 8: Suite Means & Resource Budgets ----
    if len(all_family_metrics) == len(scored_families):
        suite_means = {
            k_name: float(np.mean([m[k_name] for m in all_family_metrics]))
            for k_name in SUITE_CEILINGS
        }
        suite_fails = [
            f"{k_name}={suite_means[k_name]:.8g}>{ceil_val}"
            for k_name, ceil_val in SUITE_CEILINGS.items()
            if suite_means[k_name] > ceil_val
        ]
        record(
            "suite_and_resources",
            "suite_mean_ceilings",
            len(suite_fails) == 0,
            "ok" if not suite_fails else "; ".join(suite_fails),
            metrics=suite_means,
        )
    else:
        record(
            "suite_and_resources",
            "suite_mean_ceilings",
            False,
            f"only {len(all_family_metrics)}/{len(scored_families)} scored families completed",
        )

    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss_kib = int(max(rss_self, rss_child))
    elapsed = float(time.monotonic() - t_start)

    record(
        "suite_and_resources",
        "peak_rss_limit",
        peak_rss_kib <= MAX_RSS_KIB,
        f"peak_rss_kib={peak_rss_kib} <= {MAX_RSS_KIB}",
        metrics={"peak_rss_kib": peak_rss_kib, "rss_self_kib": int(rss_self), "rss_child_kib": int(rss_child)},
    )
    record(
        "suite_and_resources",
        "wall_time_limit",
        elapsed <= MAX_WALL_SEC,
        f"elapsed_sec={elapsed:.2f} <= {MAX_WALL_SEC}",
        metrics={"elapsed_sec": elapsed},
    )

    return finalize_results(cases_log, families_summary, t_start)


def finalize_results(cases_log, families_summary, t_start):
    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": float(time.monotonic() - t_start),
        "families": families_summary,
        "cases": cases_log,
    }
    out_dir = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    try:
        res = run_all_checks()
        sys.stderr.write(
            f"[verifier] pass={res['counts']['pass']}/{res['counts']['total']} "
            f"reward={res['reward']:.1f} elapsed={res['elapsed_sec']:.2f}s\n"
        )
    except Exception as exc:
        out_dir = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
        out_dir.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "name": "unhandled_exception", "passed": False, "detail": str(exc)}],
        }
        (out_dir / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        traceback.print_exc(file=sys.stderr)
    sys.exit(0)
