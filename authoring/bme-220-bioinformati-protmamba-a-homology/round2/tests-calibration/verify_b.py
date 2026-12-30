#!/usr/bin/env python3
"""Independent hidden verifier for the progressive protein context archive task."""

import copy
import hashlib
import io
import json
import math
import os
import resource
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

# Frozen source checksums from the starter workspace contract.
FROZEN_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FROZEN_UTILS_SHA256 = "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16"
FROZEN_FIM_PREFIX_LEN = 4238
FROZEN_FIM_PREFIX_SHA256 = "5e5cded2c8d1562341d1ddbe4d9e58df6986530b6e61bfbb7310b9078dd2b4df"
FROZEN_MOD_PREFIX_LEN = 1897
FROZEN_MOD_PREFIX_SHA256 = "142b51ae48e0a5c4672588a30e9df8247b9df3b7eb9b7e863eb2af6fbb57d757"

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
AA_ID = {ch: 4 + i for i, ch in enumerate(ALPHABET)}
COMMON_AA = "LAGVSERTIDPKQNFYMHWC"
RARE_AA = "XBUZOWCMHYF"

EXCURSION_LIMIT = 1.56
RSS_LIMIT_KIB = 3145728  # 3 GiB
RUNTIME_LIMIT_SEC = 580.0
SOFT_DEADLINE_SEC = RUNTIME_LIMIT_SEC

SUITE_CEILINGS = {
    "Switch": 0.00363,
    "Preview": 1.25e-7,
    "Full": 1.25e-7,
    "Shared": 0.0492,
    "Moved": 0.0608,
    "Handoff": 0.0499,
}

FAMILY_CEILINGS = {
    "Switch": 0.00433,
    "Preview": 1.30e-7,
    "Full": 1.30e-7,
    "Shared": 0.0547,
    "Moved": 0.0635,
    "Handoff": 0.0526,
}

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT12 = 1.0 / math.sqrt(12.0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Independent reference packer & metadata builder (strictly from CONTRACT.md)
# ---------------------------------------------------------------------------

def ref_pack_and_meta(rows, spans):
    assert 1 <= len(rows) <= 192
    assert len(spans) == len(rows)

    raw_ids = []
    raw_tuples = []
    expected_windows = {}

    packed_ids = []
    packed_pos = []
    chain_ends = []
    chain_bounds = []
    moved_targets = []
    moved_res_count = 0

    raw_cursor = 0
    for row, row_spans in zip(rows, spans):
        cleaned = row.replace("-", "").upper()
        L = len(cleaned)
        assert 1 <= L <= 1024
        row_raw = [0] + [AA_ID[ch] for ch in cleaned]
        raw_start = raw_cursor
        raw_end = raw_start + len(row_raw)
        raw_ids.extend(row_raw)
        raw_tuples.append((raw_start, raw_end))

        # Validate spans and build expected absolute raw windows
        assert 0 <= len(row_spans) <= 5
        win_list = []
        prev_b = -1
        for a, b in row_spans:
            assert 0 <= a < b <= L
            assert a >= prev_b
            prev_b = b
            win_list.append((raw_start + 1 + a, raw_start + 1 + b))
        expected_windows[raw_start] = win_list

        # Independent serialization per CONTRACT.md
        chain_start = len(packed_ids)
        body_ids = [0]
        body_pos = [0]
        appended_ids = []
        appended_pos = []
        cursor = 0
        for idx, (a, b) in enumerate(row_spans):
            marker = 33 + idx
            for i in range(cursor, a):
                body_ids.append(AA_ID[cleaned[i]])
                body_pos.append(i + 1)
            body_ids.append(marker)
            body_pos.append(a + 1)

            appended_ids.append(marker)
            appended_pos.append(a + 1)
            for i in range(a, b):
                appended_ids.append(AA_ID[cleaned[i]])
                appended_pos.append(i + 1)
            moved_res_count += (b - a)
            cursor = b

        for i in range(cursor, L):
            body_ids.append(AA_ID[cleaned[i]])
            body_pos.append(i + 1)

        if row_spans:
            body_ids.append(2)
            body_pos.append(0)
            # Record M indices (immediately preceding each appended residue)
            app_offset = chain_start + len(body_ids)
            for a, b in row_spans:
                span_len = b - a
                # marker is at app_offset; residues are at app_offset+1 .. app_offset+span_len
                for k in range(span_len):
                    moved_targets.append(app_offset + k)
                app_offset += 1 + span_len

        packed_ids.extend(body_ids)
        packed_pos.extend(body_pos)
        packed_ids.extend(appended_ids)
        packed_pos.extend(appended_pos)

        chain_end = len(packed_ids)
        chain_bounds.append((chain_start, chain_end))
        chain_ends.append(chain_end - 1)
        raw_cursor = raw_end

    ids_arr = np.asarray(packed_ids, dtype=np.int64)
    pos_arr = np.asarray(packed_pos, dtype=np.int64)
    N = len(ids_arr)
    assert N <= 16384

    # Checkpoints K: final live tokens of tiles union final serialized tokens of chains
    tile_ends = set(range(31, N, 32))
    tile_ends.add(N - 1)
    K_idx = np.asarray(sorted(tile_ends.union(chain_ends)), dtype=np.int64)

    # Handoff weights h[t]
    h = np.zeros(N, dtype=np.float64)
    for cs, ce in chain_bounds:
        h[ce - 1] = 4.0
        for d in (2, 3, 4):
            if ce - d >= cs:
                h[ce - d] = 1.0

    meta = {
        "N": N,
        "raw_ids": raw_ids,
        "raw_tuples": raw_tuples,
        "expected_windows": expected_windows,
        "chain_bounds": chain_bounds,
        "K_idx": K_idx,
        "M_idx": np.asarray(moved_targets, dtype=np.int64),
        "h": h,
        "moved_res_count": moved_res_count,
        "moved_density": moved_res_count / float(N),
    }
    return ids_arr, pos_arr, meta


# ---------------------------------------------------------------------------
# Strict binary archive decoder & validator + float64 replay evaluator
# ---------------------------------------------------------------------------

def decode_and_validate_archive(blob, sig):
    if not isinstance(blob, bytes):
        return None, None, f"compress must return bytes, got {type(blob).__name__}"
    N = sig.shape[0]
    n_tiles = (N + 31) // 32
    expected_len = n_tiles * 12 * 19
    if len(blob) != expected_len:
        return None, None, f"archive length {len(blob)} != expected {expected_len} (N={N}, tiles={n_tiles})"

    P = np.empty((N, 12), dtype=np.float64)
    Q = np.empty((N, 12), dtype=np.float64)
    X = sig[:, :, 0]
    mv = memoryview(blob)

    for tile in range(n_tiles):
        t_base = tile * 32
        live_in_tile = min(32, N - t_base)
        for lane in range(12):
            off = (tile * 12 + lane) * 19
            rec = mv[off : off + 19]

            # Decode 24-bit little-endian refinement word
            word = rec[16] | (rec[17] << 8) | (rec[18] << 16)
            k = word & 0x7
            if k > 4:
                return None, None, f"tile={tile} lane={lane}: refinement count k={k} > 4"
            if (word >> (3 + 5 * k)) != 0:
                return None, None, f"tile={tile} lane={lane}: non-zero high bits above 3+5k (k={k}, word=0x{word:06x})"

            refined_set = set()
            prev_pos = -1
            for j in range(k):
                pos = (word >> (3 + 5 * j)) & 0x1F
                if pos <= prev_pos:
                    return None, None, f"tile={tile} lane={lane}: refinement offsets not strictly increasing ({prev_pos}, {pos})"
                if pos >= live_in_tile:
                    return None, None, f"tile={tile} lane={lane}: refinement on unused padding offset {pos} (live={live_in_tile})"
                prev_pos = pos
                refined_set.add(pos)

            # Decode 32 signed 4-bit nibbles
            for s in range(32):
                bval = rec[s >> 1]
                raw = (bval & 0x0F) if ((s & 1) == 0) else ((bval >> 4) & 0x0F)
                nib = raw - 16 if raw >= 8 else raw
                if s >= live_in_tile:
                    if nib != 0:
                        return None, None, f"tile={tile} lane={lane} offset={s}: unused padding nibble={nib} != 0"
                    continue
                t = t_base + s
                is_ref = s in refined_set
                p_val = float(nib)
                q_val = p_val + 0.5 if is_ref else p_val
                x_val = float(X[t, lane])
                fx = math.floor(x_val)
                cx = math.ceil(x_val)
                if x_val == fx:
                    if is_ref or q_val != x_val:
                        return None, None, (
                            f"tile={tile} lane={lane} t={t}: exact integer X={x_val} requires Q==X and unrefined, "
                            f"got P={p_val} Q={q_val} refined={is_ref}"
                        )
                else:
                    if not (fx <= q_val <= cx):
                        return None, None, (
                            f"tile={tile} lane={lane} t={t}: Q={q_val} outside [floor(X)={fx}, ceil(X)={cx}] (X={x_val})"
                        )
                P[t, lane] = p_val
                Q[t, lane] = q_val

    return P, Q, None


def replay_and_score(P, Q, sig, meta, compute_six=True):
    N = sig.shape[0]
    X = sig[:, :, 0]
    A = sig[:, :, 1:4]
    B = sig[:, :, 4:7]
    C = sig[:, :, 7:10]

    dP = (P - X)[:, :, None]
    dQ = (Q - X)[:, :, None]

    U = np.empty((N, 12, 3), dtype=np.float64)
    V = np.empty((N, 12, 3), dtype=np.float64)
    R = np.empty((N, 12), dtype=np.float64)
    Z = np.empty((N, 6), dtype=np.float64)

    u = np.zeros((12, 3), dtype=np.float64)
    v = np.zeros((12, 3), dtype=np.float64)
    z = np.zeros(6, dtype=np.float64)

    W = np.empty_like(U)
    live = np.zeros_like(v)
    # The next token after each distinct checkpoint changes link mode.
    full = np.searchsorted(meta["K_idx"], np.arange(N), side="left") % 2 == 1
    full[meta["M_idx"]] = True
    events = (Q != P).reshape(N, 6, 2).sum(axis=2)
    prefix = np.vstack([np.zeros(6), events.cumsum(axis=0)])
    burst = int((prefix[1:] - prefix[np.maximum(np.arange(N)-7,0)]).max())
    for t in range(N):
        At = A[t]
        Bt = B[t]
        u = At * u + Bt * dP[t]
        v = At * v + Bt * dQ[t]
        live = At * live + Bt * (dQ[t] if full[t] else dP[t])
        W[t] = live
        r = (C[t] * live).sum(axis=1)
        z = 0.985 * z + (r[0::2] + r[1::2]) * INV_SQRT2
        U[t] = u
        V[t] = v
        R[t] = r
        Z[t] = z

    all_finite = bool(np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(Z).all())
    max_u = float(np.max(np.abs(U))) if N > 0 else 0.0
    max_v = float(np.max(np.abs(V))) if N > 0 else 0.0
    max_z = float(np.max(np.abs(Z))) if N > 0 else 0.0
    max_w = float(np.max(np.abs(W)))
    all_finite = bool(all_finite and np.isfinite(W).all())
    max_exc = max(max_u, max_v, max_w, max_z)

    out = {
        "all_finite": all_finite,
        "max_abs_U": max_u,
        "max_abs_V": max_v,
        "max_abs_Z": max_z, "max_abs_W": max_w, "burst": burst,
        "max_excursion": max_exc,
    }
    if not compute_six or not all_finite:
        return out

    K_idx = meta["K_idx"]
    M_idx = meta["M_idx"]
    h = meta["h"]

    # 1. Switch
    switch_err = 0.5 * (np.mean((U[K_idx] - W[K_idx]) ** 2)
                        +np.mean((V[K_idx] - W[K_idx]) ** 2))

    def delayed(first, state):
        q = np.arange(first, N, 16)
        recent = W[q-16].copy()
        valid = q >= first + 32
        recent[valid] -= 0.4 * W[q[valid]-48]
        direct = np.sum(C[q] * state[q-16], axis=(1,2)) * INV_SQRT12
        drift = np.sum(B[q] * recent, axis=(1,2)) * INV_SQRT12
        return float(np.mean(direct**2 + drift**2) / 2)
    preview_err = delayed(27, U)
    full_err = delayed(35, V)

    # 4. Shared
    shared_err = float(np.mean(Z ** 2))

    # 5. Moved
    assert len(M_idx) > 0
    Y_M = R[M_idx] + 0.65 * np.repeat(Z[M_idx], 2, axis=1)
    moved_err = float(np.mean(Y_M ** 2))

    # 6. Handoff
    G = (np.sum(U ** 2, axis=(1, 2)) + np.sum(V ** 2, axis=(1, 2)) + np.sum(W ** 2, axis=(1, 2)) + np.sum(Z ** 2, axis=1)) / 114.0
    h = h.copy()
    h[K_idx] += 0.5
    handoff_err = float(np.sum(h * G) / np.sum(h))

    out["metrics"] = {
        "Switch": switch_err,
        "Preview": preview_err,
        "Full": full_err,
        "Shared": shared_err,
        "Moved": moved_err,
        "Handoff": handoff_err,
    }
    return out


# ---------------------------------------------------------------------------
# Independent deterministic hidden regime generators (4 groups x 3 = 12)
# ---------------------------------------------------------------------------

def _rand_seq(rng, length, alphabet=COMMON_AA, gap_prob=0.0, lower_prob=0.0):
    chars = list(rng.choice(list(alphabet), size=length))
    if lower_prob > 0.0:
        for i in range(length):
            if rng.random() < lower_prob:
                chars[i] = chars[i].lower()
    if gap_prob > 0.0:
        out = []
        for ch in chars:
            if rng.random() < gap_prob:
                out.append("-")
            out.append(ch)
        if rng.random() < gap_prob:
            out.append("-")
        return "".join(out)
    return "".join(chars)


def _sample_disjoint_spans(rng, L, count, min_len, max_len, touching=False, bias=None):
    if count <= 0 or L < min_len:
        return []
    count = min(count, 5)
    if touching:
        lens = [int(rng.integers(min_len, max_len + 1)) for _ in range(count)]
        total = sum(lens)
        if total > L:
            scale = L / float(total)
            lens = [max(1, int(x * scale)) for x in lens]
            while sum(lens) > L:
                idx = int(np.argmax(lens))
                if lens[idx] > 1:
                    lens[idx] -= 1
                else:
                    lens.pop()
            if not lens:
                return []
        total = sum(lens)
        start = int(rng.integers(0, L - total + 1)) if L > total else 0
        if bias == "tail":
            start = max(0, L - total)
        elif bias == "head":
            start = 0
        spans = []
        cur = start
        for ln in lens:
            spans.append((cur, cur + ln))
            cur += ln
        return spans

    # Non-touching or arbitrary disjoint sorted spans
    spans = []
    # Partition available budget
    for _attempt in range(30):
        lens = [int(rng.integers(min_len, min(max_len, L) + 1)) for _ in range(count)]
        total = sum(lens)
        if total <= L:
            slack = L - total
            # Distribute slack across count+1 gaps
            if bias == "tail":
                gaps = [slack] + [0] * count
                # Give slight spacing between spans if slack allows
                for j in range(1, count):
                    if gaps[0] > 2:
                        d = int(rng.integers(1, min(4, gaps[0])))
                        gaps[j] += d
                        gaps[0] -= d
            elif bias == "ends" and count >= 2:
                mid = slack
                gaps = [0] * (count + 1)
                gaps[count // 2] = mid
            else:
                cuts = sorted(int(x) for x in rng.integers(0, slack + 1, size=count))
                gaps = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, count)] + [slack - cuts[-1]]
            cur = gaps[0]
            out = []
            for i, ln in enumerate(lens):
                out.append((cur, cur + ln))
                cur += ln + gaps[i + 1]
            return out
    # Fallback single span
    ln = min(L, max(1, min_len))
    return [(0, ln)]


def build_12_hidden_regimes():
    # Reject only on the public input constraints, before calibration or encoding.
    for offset in range(1000):
        cases = draw(offset)
        sizes = [sum(len(row.replace("-", "")) + 1 + (1 + 2*len(sp) if sp else 0)
                     for row,sp in zip(rows,spans)) for _,_,rows,spans,_ in cases]
        density = [sum(b-a for row in case[3] for a,b in row)/n
                   for case,n in zip(cases,sizes)]
        if (min(sizes)>=7000 and max(sizes)<=16384 and min(density)>=.06
                and max(density)<=.15 and .1<=sum(density)/12<=.12):
            print("First legal draw", offset, file=sys.stderr)
            return cases
    raise RuntimeError("no legal input")

def draw(offset):
    """Return 12 independent hidden scored families in 4 groups of 3."""
    families = []

    # ---- Group 1: Short-to-Medium Homologs & High Handoff Density ----
    # 1.1: Many short homolog chains, frequent handoffs, gaps & lowercase
    rng = np.random.Generator(np.random.PCG64(3019559050187818379 + offset))
    rows, spans = [], []
    for _ in range(158):
        L = int(rng.integers(50, 82))
        rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.08, lower_prob=0.12))
        k = int(rng.choice([0, 1, 1, 2]))
        spans.append(_sample_disjoint_spans(rng, L, k, 4, 10))
    families.append(("regime_group1_short_handoff", "g1_short_homologs", rows, spans, 1374299782))

    # 1.2: Near-max 186 short motif chains
    rng = np.random.Generator(np.random.PCG64(8920512638589849563 + offset))
    rows, spans = [], []
    for _ in range(186):
        L = int(rng.integers(36, 60))
        rows.append(_rand_seq(rng, L, COMMON_AA, gap_prob=0.04, lower_prob=0.06))
        k = int(rng.choice([0, 1, 1, 2]))
        spans.append(_sample_disjoint_spans(rng, L, k, 3, 7, bias="tail" if rng.random() < 0.4 else None))
    families.append(("regime_group1_short_handoff", "g1_micro_motifs", rows, spans, 1601518024))

    # 1.3: Bimodal mix of tiny fragments + medium domains with tail-touching spans
    rng = np.random.Generator(np.random.PCG64(5575626453605276741 + offset))
    rows, spans = [], []
    for i in range(96):
        if i % 2 == 0:
            L = int(rng.integers(14, 34))
            rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.05, lower_prob=0.10))
            spans.append(_sample_disjoint_spans(rng, L, 1 if rng.random() < 0.55 else 0, 2, 6, bias="tail"))
        else:
            L = int(rng.integers(175, 255))
            rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.05, lower_prob=0.10))
            k = int(rng.choice([2, 3, 4]))
            spans.append(_sample_disjoint_spans(rng, L, k, 7, 14, touching=(rng.random() < 0.4), bias="tail"))
    families.append(("regime_group1_short_handoff", "g1_bimodal_fragments", rows, spans, 1537753904))

    # ---- Group 2: Long Domains & Tile-Phase Alignment Stress ----
    # 2.1: Few very long multi-span domains crossing multiple 32-token tiles
    rng = np.random.Generator(np.random.PCG64(3091914652430803020 + offset))
    rows, spans = [], []
    for _ in range(15):
        L = int(rng.integers(720, 980))
        rows.append(_rand_seq(rng, L, COMMON_AA, gap_prob=0.03, lower_prob=0.08))
        k = int(rng.choice([3, 4, 5]))
        spans.append(_sample_disjoint_spans(rng, L, k, 18, 38))
    families.append(("regime_group2_long_tile_align", "g2_long_domains", rows, spans, 1761104833))

    # 2.2: Near-max packed length (~16,000) & max row lengths up to 1024
    rng = np.random.Generator(np.random.PCG64(7741560152187618817 + offset))
    rows, spans = [], []
    for i in range(16):
        L = 1024 if i < 3 else int(rng.integers(850, 995))
        rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.02, lower_prob=0.05))
        k = int(rng.choice([4, 5]))
        sp = _sample_disjoint_spans(rng, L, k, 20, 32, bias="tail" if i % 3 == 0 else None)
        spans.append(sp)
    families.append(("regime_group2_long_tile_align", "g2_max_length_sweep", rows, spans, 1232191745))

    # 2.3: Tile- & 16-clock phase-locked chain lengths
    rng = np.random.Generator(np.random.PCG64(6127760708823354997 + offset))
    rows, spans = [], []
    for i in range(44):
        # Target serialized length == multiple of 32 (or 16):
        # With k spans, serialized len = L + 2 + 2*k (if k>0) else L + 1.
        target = int(rng.choice([192, 224, 256, 288]))
        k = int(rng.choice([0, 2, 3]))
        L = target - (2 + 2 * k if k > 0 else 1)
        rows.append(_rand_seq(rng, L, COMMON_AA, gap_prob=0.06, lower_prob=0.06))
        spans.append(_sample_disjoint_spans(rng, L, k, 9, 15))
    families.append(("regime_group2_long_tile_align", "g2_tile_phase_locked", rows, spans, 1988863580))

    # ---- Group 3: Homology Structure & Compositional Shifts ----
    # 3.1: Conserved ancestor homolog family with point mutations, insertions & gaps
    rng = np.random.Generator(np.random.PCG64(4827729136789017978 + offset))
    ancestor = list(rng.choice(list(COMMON_AA), size=138))
    rows, spans = [], []
    for _ in range(74):
        seq = []
        for ch in ancestor:
            r = rng.random()
            if r < 0.06:
                seq.append("-")  # deletion gap
            elif r < 0.22:
                seq.append(str(rng.choice(list(COMMON_AA))))  # substitution
            else:
                seq.append(ch)
            if rng.random() < 0.07:
                # lowercase insertion
                seq.append(str(rng.choice(list(COMMON_AA))).lower())
        s = "".join(seq)
        L = len(s.replace("-", ""))
        rows.append(s)
        k = int(rng.choice([1, 2, 2, 3]))
        spans.append(_sample_disjoint_spans(rng, L, k, 5, 11))
    families.append(("regime_group3_homology_composition", "g3_conserved_homologs", rows, spans, 1643502308))

    # 3.2: Low-complexity tandem repeats & homopolymer runs (correlated activations)
    rng = np.random.Generator(np.random.PCG64(2989163528042098818 + offset))
    motifs = ["GGS", "QQQ", "EKEK", "PPP", "AAA", "SRSR", "LAL", "DDD", "VGV"]
    rows, spans = [], []
    for _ in range(52):
        L = int(rng.integers(170, 240))
        chunks = []
        while sum(len(c) for c in chunks) < L:
            if rng.random() < 0.65:
                m = str(rng.choice(motifs))
                chunks.append(m * int(rng.integers(3, 9)))
            else:
                chunks.append(_rand_seq(rng, int(rng.integers(8, 22)), COMMON_AA))
        raw = "".join(chunks)[:L]
        # Sprinkle a few lowercase / gaps
        styled = "".join(
            ("-" if rng.random() < 0.03 else "") + (ch.lower() if rng.random() < 0.08 else ch)
            for ch in raw
        )
        rows.append(styled)
        k = int(rng.choice([2, 3, 4]))
        spans.append(_sample_disjoint_spans(rng, L, k, 6, 13))
    families.append(("regime_group3_homology_composition", "g3_low_complexity_repeats", rows, spans, 36016407))

    # 3.3: Rare/ambiguous IUPAC alphabet + abrupt mid-chain composition shift
    rng = np.random.Generator(np.random.PCG64(3452612369235734686 + offset))
    rows, spans = [], []
    for _ in range(38):
        L1 = int(rng.integers(110, 175))
        L2 = int(rng.integers(110, 175))
        L = L1 + L2
        part1 = _rand_seq(rng, L1, RARE_AA, gap_prob=0.04, lower_prob=0.10)
        part2 = _rand_seq(rng, L2, "LAGVSE", gap_prob=0.04, lower_prob=0.10)
        rows.append(part1 + part2)
        k = int(rng.choice([1, 2, 3]))
        spans.append(_sample_disjoint_spans(rng, L, k, 8, 16))
    families.append(("regime_group3_homology_composition", "g3_rare_alphabet_shift", rows, spans, 180448687))

    # ---- Group 4: Asymmetric Span Concentration & Boundary Stress ----
    # 4.1: 80% zero-span rows, 20% near-100% relocated rows (extreme per-row skew)
    rng = np.random.Generator(np.random.PCG64(336703698369376402 + offset))
    rows, spans = [], []
    for i in range(84):
        L = int(rng.integers(85, 135))
        rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.05, lower_prob=0.08))
        if i % 6 == 0:
            # Near-full relocation via 3-5 touching spans covering ~75-92% of row
            k = int(rng.choice([3, 4, 5]))
            target_cov = int(L * rng.uniform(0.75, 0.92))
            per = max(2, target_cov // k)
            spans.append(_sample_disjoint_spans(rng, L, k, max(2, per - 3), per + 3, touching=True))
        else:
            spans.append([])
    families.append(("regime_group4_asymmetric_boundary", "g4_clustered_full_reloc", rows, spans, 1834970687))

    # 4.2: Every masked row uses all 5 touching spans + partial final tile
    rng = np.random.Generator(np.random.PCG64(138633588595074001 + offset))
    rows, spans = [], []
    for i in range(34):
        L = int(rng.integers(280, 410))
        rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.03, lower_prob=0.07))
        if i % 4 == 3:
            spans.append([])
        else:
            spans.append(_sample_disjoint_spans(rng, L, 5, 7, 13, touching=True))
    families.append(("regime_group4_asymmetric_boundary", "g4_five_touching_spans", rows, spans, 1324495071))

    # 4.3: Compact lower-bound N (~7800) with end-anchored spans & partial tile
    rng = np.random.Generator(np.random.PCG64(5988380628616347343 + offset))
    rows, spans = [], []
    for _ in range(62):
        L = int(rng.integers(95, 145))
        rows.append(_rand_seq(rng, L, ALPHABET, gap_prob=0.07, lower_prob=0.09))
        k = int(rng.choice([2, 3]))
        spans.append(_sample_disjoint_spans(rng, L, k, 4, 8, bias="ends"))
    families.append(("regime_group4_asymmetric_boundary", "g4_minimum_scale_dense", rows, spans, 2020525129))

    return families


# ---------------------------------------------------------------------------
# Spy & Probe Harness for upstream integration checks
# ---------------------------------------------------------------------------

class HookTracker:
    def __init__(self):
        self.reset()
        self.apply_perturb = False
        self.split_perturb = False
        self.calibrate_transform = None

    def reset(self):
        self.tokenizer_rows = []
        self.tokenizer_calls = 0
        self.apply_calls = []
        self.split_calls = 0
        self.calibrate_calls = []
        self.posblock_forward_calls = 0
        self.last_perturbed_apply = None
        self.last_perturbed_split_val = None


def check_pack_output_type(ids, pos):
    if not (isinstance(ids, np.ndarray) and isinstance(pos, np.ndarray)):
        return f"expected numpy arrays, got {type(ids).__name__}, {type(pos).__name__}"
    if ids.ndim != 1 or pos.ndim != 1:
        return f"expected 1D arrays, got ndim {ids.ndim}, {pos.ndim}"
    if ids.shape != pos.shape:
        return f"shape mismatch {ids.shape} vs {pos.shape}"
    if not (ids.flags["C_CONTIGUOUS"] and pos.flags["C_CONTIGUOUS"]):
        return "arrays must be C-contiguous"
    if not (ids.dtype == np.int64 and ids.dtype.isnative and pos.dtype == np.int64 and pos.dtype.isnative):
        return f"expected native int64, got {ids.dtype}, {pos.dtype}"
    return None


def verify_pack_hooks(tracker, rows, meta):
    errs = []
    if tracker.tokenizer_calls < 1:
        errs.append("core.utils.tokenizer was not called")
    if tracker.tokenizer_rows != list(rows):
        errs.append(f"tokenizer rows mismatch (got {len(tracker.tokenizer_rows)} items, expected {len(rows)})")
    if len(tracker.apply_calls) != 1:
        errs.append(f"SegmentBatch.apply called {len(tracker.apply_calls)} times, expected 1")
    else:
        call = tracker.apply_calls[0]
        if not call["is_span_batch"]:
            errs.append("batch object is not a SpanBatch instance")
        if not call["add_position_ids"]:
            errs.append("batch.add_position_ids is not True")
        if call["seq_ndim_err"]:
            errs.append(call["seq_ndim_err"])
        elif call["raw_ids"] != meta["raw_ids"]:
            errs.append("flat raw IDs passed to SegmentBatch.apply do not match expected raw concatenated IDs")
        if call["tuples_err"]:
            errs.append(call["tuples_err"])
        elif call["tuples"] != meta["raw_tuples"]:
            errs.append("tuples passed to SegmentBatch.apply do not match expected raw row spans")
        if call["windows_err"]:
            errs.append(call["windows_err"])
        elif call["windows"] != meta["expected_windows"]:
            errs.append("batch.windows does not match expected absolute raw intervals")
    if tracker.split_calls != len(rows):
        errs.append(f"SpanBatch.split_sequences called {tracker.split_calls} times, expected {len(rows)}")
    return errs


# ---------------------------------------------------------------------------
# Main verification driver
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases = []

    def add_case(family, cid, passed, detail="", extra=None):
        entry = {"id": cid, "family": family, "passed": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {family}/{cid}: {detail}", file=sys.stderr, flush=True)

    def finalize_and_exit():
        fam_summary = {}
        for c in cases:
            f = c["family"]
            if f not in fam_summary:
                fam_summary[f] = {"total": 0, "pass": 0, "fail": 0}
            fam_summary[f]["total"] += 1
            if c["passed"]:
                fam_summary[f]["pass"] += 1
            else:
                fam_summary[f]["fail"] += 1
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": fam_summary,
            "cases": cases,
        }
        RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        REWARD_PATH.write_text(f"{reward}\n")
        print(f"FINAL: pass={passed}/{total} fail={failed} reward={reward}", file=sys.stderr, flush=True)
        sys.exit(0)

    # -----------------------------------------------------------------------
    # Family 1: Integrity & Contract checks
    # -----------------------------------------------------------------------
    # 1.1 Frozen source integrity
    try:
        init_bytes = (WORKSPACE / "core/__init__.py").read_bytes()
        utils_bytes = (WORKSPACE / "core/utils.py").read_bytes()
        fim_bytes = (WORKSPACE / "core/fim.py").read_bytes()
        mod_bytes = (WORKSPACE / "core/modules.py").read_bytes()

        int_errs = []
        if sha256_bytes(init_bytes) != FROZEN_INIT_SHA256:
            int_errs.append("core/__init__.py modified")
        if sha256_bytes(utils_bytes) != FROZEN_UTILS_SHA256:
            int_errs.append("core/utils.py modified")
        if len(fim_bytes) <= FROZEN_FIM_PREFIX_LEN or sha256_bytes(fim_bytes[:FROZEN_FIM_PREFIX_LEN]) != FROZEN_FIM_PREFIX_SHA256:
            int_errs.append("core/fim.py frozen header/definition modified")
        elif fim_bytes[FROZEN_FIM_PREFIX_LEN : FROZEN_FIM_PREFIX_LEN + 1] not in (b"\n", b"\r"):
            int_errs.append("core/fim.py def pack line altered")
        if len(mod_bytes) <= FROZEN_MOD_PREFIX_LEN or sha256_bytes(mod_bytes[:FROZEN_MOD_PREFIX_LEN]) != FROZEN_MOD_PREFIX_SHA256:
            int_errs.append("core/modules.py frozen header/definition modified")
        elif mod_bytes[FROZEN_MOD_PREFIX_LEN : FROZEN_MOD_PREFIX_LEN + 1] not in (b"\n", b"\r"):
            int_errs.append("core/modules.py def compress line altered")

        if int_errs:
            add_case("integrity_and_contract", "frozen_files_unchanged", False, "; ".join(int_errs))
        else:
            add_case("integrity_and_contract", "frozen_files_unchanged", True, "all frozen headers and modules intact")
    except Exception as exc:
        add_case("integrity_and_contract", "frozen_files_unchanged", False, f"exception: {exc}")
        finalize_and_exit()

    # 1.2 Clean import with hooks installed BEFORE importing candidate modules
    sys.path.insert(0, str(WORKSPACE))
    tracker = HookTracker()
    stdout_buf = io.StringIO()
    try:
        with redirect_stdout(stdout_buf):
            import core.utils as core_utils

            orig_tokenizer = core_utils.tokenizer

            def wrapped_tokenizer(sequence_list, concatenate=True):
                tracker.tokenizer_calls += 1
                tracker.tokenizer_rows.extend(list(sequence_list))
                return orig_tokenizer(sequence_list, concatenate=concatenate)

            core_utils.tokenizer = wrapped_tokenizer

            import core.fim as core_fim
            import core.modules as core_modules
    except Exception as exc:
        add_case("integrity_and_contract", "clean_import_and_no_stdout", False, f"import failed: {exc}\n{traceback.format_exc()}")
        finalize_and_exit()

    import_stdout = stdout_buf.getvalue()
    if import_stdout:
        add_case("integrity_and_contract", "clean_import_and_no_stdout", False, f"unexpected stdout during import: {import_stdout[:120]!r}")
    else:
        add_case("integrity_and_contract", "clean_import_and_no_stdout", True, "imported core.fim and core.modules cleanly with zero stdout")

    # Install method/function spies
    orig_apply = core_fim.SegmentBatch.apply
    orig_split = core_fim.SpanBatch.split_sequences
    orig_pos_forward = core_modules.PositionBlock.forward
    orig_calibrate = core_modules.calibrate

    # Patch any /workspace module that might have imported tokenizer/calibrate by value
    for mname, mod in list(sys.modules.items()):
        mfile = getattr(mod, "__file__", None)
        if not mfile or not str(mfile).startswith(str(WORKSPACE)):
            continue
        for attr, val in list(vars(mod).items()):
            if val is orig_tokenizer:
                setattr(mod, attr, core_utils.tokenizer)

    def wrapped_apply(self, sequences, tuples):
        info = {
            "is_span_batch": isinstance(self, core_fim.SpanBatch),
            "add_position_ids": bool(getattr(self, "add_position_ids", False)),
            "seq_ndim_err": None,
            "raw_ids": None,
            "tuples_err": None,
            "tuples": None,
            "windows_err": None,
            "windows": None,
        }
        # Inspect flat sequences
        if isinstance(sequences, torch.Tensor):
            if sequences.ndim != 1:
                info["seq_ndim_err"] = f"sequences tensor must be 1D, got shape {tuple(sequences.shape)}"
            else:
                info["raw_ids"] = [int(x) for x in sequences.tolist()]
        elif isinstance(sequences, np.ndarray):
            if sequences.ndim != 1:
                info["seq_ndim_err"] = f"sequences ndarray must be 1D, got shape {sequences.shape}"
            else:
                info["raw_ids"] = [int(x) for x in sequences.tolist()]
        elif isinstance(sequences, (list, tuple)):
            try:
                info["raw_ids"] = [int(x) for x in sequences]
            except Exception as e:
                info["seq_ndim_err"] = f"sequences not flat int sequence: {e}"
        else:
            info["seq_ndim_err"] = f"unsupported sequences type: {type(sequences).__name__}"

        # Inspect tuples
        try:
            tlist = []
            for pair in tuples:
                if len(pair) != 2:
                    raise ValueError(f"tuple length {len(pair)} != 2")
                a, b = pair
                if not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))):
                    raise ValueError(f"non-integer tuple elements: {type(a).__name__}, {type(b).__name__}")
                tlist.append((int(a), int(b)))
            info["tuples"] = tlist
        except Exception as e:
            info["tuples_err"] = f"invalid tuples argument: {e}"

        # Inspect batch.windows
        wins = getattr(self, "windows", None)
        if not isinstance(wins, dict):
            info["windows_err"] = f"batch.windows must be dict, got {type(wins).__name__}"
        else:
            parsed = {}
            try:
                for k, v in wins.items():
                    if not isinstance(k, (int, np.integer)):
                        raise ValueError(f"non-integer windows key {k!r}")
                    if not isinstance(v, list):
                        raise ValueError(f"windows[{k}] must be list, got {type(v).__name__}")
                    pairs = []
                    for item in v:
                        if len(item) != 2:
                            raise ValueError(f"windows[{k}] item length {len(item)} != 2")
                        x0, x1 = item
                        if not (isinstance(x0, (int, np.integer)) and isinstance(x1, (int, np.integer))):
                            raise ValueError(f"windows[{k}] non-integer pair")
                        pairs.append((int(x0), int(x1)))
                    parsed[int(k)] = pairs
                info["windows"] = parsed
            except Exception as e:
                info["windows_err"] = str(e)

        tracker.apply_calls.append(info)
        res_ids, res_pos = orig_apply(self, sequences, tuples)
        if tracker.apply_perturb and res_ids and res_pos and len(res_ids) > 2:
            res_ids = list(res_ids)
            res_pos = list(res_pos)
            res_ids[1] = 6 if int(res_ids[1]) == 5 else 5
            res_pos[1] = int(res_pos[1]) + 7
            tracker.last_perturbed_apply = (
                np.asarray(res_ids, dtype=np.int64),
                np.asarray(res_pos, dtype=np.int64),
            )
        return res_ids, res_pos

    def wrapped_split(self, sequences, t, masked_tuples):
        tracker.split_calls += 1
        u, v, a, b = orig_split(self, sequences, t, masked_tuples)
        if tracker.split_perturb and tracker.split_calls == 1 and len(u) > 1 and len(a) > 1:
            u = list(u)
            a = list(a)
            u[1] = 8 if int(u[1]) == 7 else 7
            a[1] = int(a[1]) + 11
            tracker.last_perturbed_split_val = (int(u[1]), int(a[1]))
        return u, v, a, b

    def wrapped_pos_forward(self, input_ids, position_ids):
        tracker.posblock_forward_calls += 1
        return orig_pos_forward(self, input_ids, position_ids)

    def wrapped_calibrate(ids, positions, key):
        tracker.calibrate_calls.append({
            "ids": np.array(ids, copy=True),
            "positions": np.array(positions, copy=True),
            "key": key,
        })
        sig = orig_calibrate(ids, positions, key)
        if tracker.calibrate_transform is not None:
            sig = tracker.calibrate_transform(sig.copy())
        return sig

    core_fim.SegmentBatch.apply = wrapped_apply
    core_fim.SpanBatch.split_sequences = wrapped_split
    core_modules.PositionBlock.forward = wrapped_pos_forward
    core_modules.calibrate = wrapped_calibrate
    for mname, mod in list(sys.modules.items()):
        mfile = getattr(mod, "__file__", None)
        if not mfile or not str(mfile).startswith(str(WORKSPACE)):
            continue
        for attr, val in list(vars(mod).items()):
            if val is orig_calibrate:
                setattr(mod, attr, wrapped_calibrate)

    def call_pack(rows, spans):
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = core_fim.pack(rows, spans)
        return res, buf.getvalue()

    def call_compress(ids, pos, key):
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = core_modules.compress(ids, pos, key)
        return res, buf.getvalue()

    # 1.3 Input non-mutation check
    try:
        p_rows = ["A-cDE-fG", "LMNOPQ"]
        p_spans = [[(1, 3), (4, 6)], [(0, 2)]]
        p_rows_orig = copy.deepcopy(p_rows)
        p_spans_orig = copy.deepcopy(p_spans)
        tracker.reset()
        (ids_m, pos_m), out_p = call_pack(p_rows, p_spans)
        err = check_pack_output_type(ids_m, pos_m)
        if err:
            raise AssertionError(err)
        if p_rows != p_rows_orig or p_spans != p_spans_orig:
            raise AssertionError("pack mutated caller rows or spans")
        if out_p:
            raise AssertionError(f"pack wrote to stdout: {out_p[:80]!r}")

        ids_orig = ids_m.copy()
        pos_orig = pos_m.copy()
        tracker.reset()
        blob_m, out_c = call_compress(ids_m, pos_m, 4242)
        if not np.array_equal(ids_m, ids_orig) or not np.array_equal(pos_m, pos_orig):
            raise AssertionError("compress mutated caller ids or positions")
        if out_c:
            raise AssertionError(f"compress wrote to stdout: {out_c[:80]!r}")
        add_case("integrity_and_contract", "no_input_mutation", True, "pack and compress preserve caller inputs with zero stdout")
    except Exception as exc:
        add_case("integrity_and_contract", "no_input_mutation", False, f"{exc}")

    # 1.4 Repeatability after intervening calls
    try:
        r_a = ["LAGVSE-rtIDPKQNFYMHWC", "XBUZ-oLAGVSE"]
        s_a = [[(2, 6), (10, 14)], [(1, 4)]]
        r_b = ["MHWCLAGVSERTIDPKQNFY", "PKQNFYMHWCLAGVSE"]
        s_b = [[(0, 5)], [(3, 9), (11, 15)]]

        (ids_a1, pos_a1), _ = call_pack(r_a, s_a)
        blob_a1, _ = call_compress(ids_a1, pos_a1, 77777)

        (ids_b, pos_b), _ = call_pack(r_b, s_b)
        _blob_b, _ = call_compress(ids_b, pos_b, 88888)

        (ids_a2, pos_a2), _ = call_pack(r_a, s_a)
        blob_a2, _ = call_compress(ids_a2, pos_a2, 77777)

        ok = (
            np.array_equal(ids_a1, ids_a2)
            and np.array_equal(pos_a1, pos_a2)
            and isinstance(blob_a1, bytes)
            and blob_a1 == blob_a2
        )
        add_case(
            "integrity_and_contract",
            "repeatability_after_intervening",
            ok,
            "byte-identical ids, positions and archive after intervening call" if ok else "non-deterministic output after intervening call",
        )
    except Exception as exc:
        add_case("integrity_and_contract", "repeatability_after_intervening", False, f"{exc}")

    # -----------------------------------------------------------------------
    # Family 2: Integration & Anti-Bypass Probes
    # -----------------------------------------------------------------------
    probe_rows = ["A-cDEF-gHIKLM", "NPQRSTVWY", "LAGV-sERTIDPKQ"]
    probe_spans = [[(1, 4), (6, 9)], [], [(0, 3), (3, 7), (10, 13)]]
    ref_ids_p, ref_pos_p, meta_p = ref_pack_and_meta(probe_rows, probe_spans)

    # 2.1 pack upstream hooks
    try:
        tracker.reset()
        (ids_p, pos_p), out_s = call_pack(probe_rows, probe_spans)
        type_err = check_pack_output_type(ids_p, pos_p)
        hook_errs = verify_pack_hooks(tracker, probe_rows, meta_p)
        if type_err:
            hook_errs.insert(0, type_err)
        if out_s:
            hook_errs.append("unexpected stdout")
        if not (np.array_equal(ids_p, ref_ids_p) and np.array_equal(pos_p, ref_pos_p)):
            hook_errs.append("packed ids/positions mismatch reference")
        add_case(
            "integration_anti_bypass",
            "pack_upstream_hooks",
            len(hook_errs) == 0,
            "tokenizer + SpanBatch.apply + split_sequences + windows verified" if not hook_errs else "; ".join(hook_errs),
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "pack_upstream_hooks", False, f"{exc}")

    # 2.2 pack direct passthrough from SegmentBatch.apply
    try:
        tracker.reset()
        tracker.apply_perturb = True
        try:
            (ids_pt, pos_pt), _ = call_pack(probe_rows, probe_spans)
        finally:
            tracker.apply_perturb = False
        if tracker.last_perturbed_apply is None:
            raise AssertionError("SegmentBatch.apply perturbation never triggered")
        exp_i, exp_p = tracker.last_perturbed_apply
        ok = np.array_equal(ids_pt, exp_i) and np.array_equal(pos_pt, exp_p)
        add_case(
            "integration_anti_bypass",
            "pack_direct_passthrough_apply",
            ok,
            "perturbed SegmentBatch.apply return passed through directly" if ok else "pack ignored/overwrote SegmentBatch.apply return",
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "pack_direct_passthrough_apply", False, f"{exc}")

    # 2.3 pack direct passthrough from SpanBatch.split_sequences
    try:
        tracker.reset()
        tracker.split_perturb = True
        try:
            (ids_sp, pos_sp), _ = call_pack(probe_rows, probe_spans)
        finally:
            tracker.split_perturb = False
        if tracker.last_perturbed_split_val is None:
            raise AssertionError("SpanBatch.split_sequences perturbation never triggered")
        exp_tok, exp_pos = tracker.last_perturbed_split_val
        ok = int(ids_sp[1]) == exp_tok and int(pos_sp[1]) == exp_pos
        add_case(
            "integration_anti_bypass",
            "pack_direct_passthrough_split",
            ok,
            "perturbed SpanBatch.split_sequences return passed through directly" if ok else "pack ignored/overwrote split_sequences return",
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "pack_direct_passthrough_split", False, f"{exc}")

    # Build a medium probe family (N ~ 160) for compress integration probes
    prng = np.random.Generator(np.random.PCG64(555001))
    c_rows = [_rand_seq(prng, 34, ALPHABET, gap_prob=0.05, lower_prob=0.1) for _ in range(4)]
    c_spans = [[(3, 9), (18, 24)], [(0, 6)], [], [(10, 18), (22, 29)]]
    c_ids, c_pos, c_meta = ref_pack_and_meta(c_rows, c_spans)

    # 2.4 compress upstream hooks (calibrate exact inputs + PositionBlock.forward)
    try:
        tracker.reset()
        blob_k1, out_s = call_compress(c_ids, c_pos, 1001)
        errs = []
        if out_s:
            errs.append("unexpected stdout")
        if len(tracker.calibrate_calls) < 1:
            errs.append("core.modules.calibrate was not called")
        else:
            cc = tracker.calibrate_calls[0]
            if not (np.array_equal(cc["ids"], c_ids) and np.array_equal(cc["positions"], c_pos) and int(cc["key"]) == 1001):
                errs.append("calibrate called with mismatched (ids, positions, key)")
        if tracker.posblock_forward_calls < 1:
            errs.append("PositionBlock.forward was not called")
        sig_k1 = orig_calibrate(c_ids, c_pos, 1001)
        P1, Q1, dec_err = decode_and_validate_archive(blob_k1, sig_k1)
        if dec_err:
            errs.append(dec_err)
        else:
            rep = replay_and_score(P1, Q1, sig_k1, c_meta, compute_six=False)
            if rep["burst"] > 2:
                errs.append(f"refinement burst {rep['burst']} > 2")
            if not rep["all_finite"] or rep["max_excursion"] > EXCURSION_LIMIT:
                errs.append(f"excursion violation: finite={rep['all_finite']} max={rep['max_excursion']:.4f}")
        add_case(
            "integration_anti_bypass",
            "compress_upstream_hooks",
            len(errs) == 0,
            "calibrate + PositionBlock.forward + archive + excursion verified" if not errs else "; ".join(errs),
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "compress_upstream_hooks", False, f"{exc}")

    # 2.5 Disjoint key sensitivity
    try:
        blob_k2, _ = call_compress(c_ids, c_pos, 99991)
        sig_k2 = orig_calibrate(c_ids, c_pos, 99991)
        P2, Q2, dec_err = decode_and_validate_archive(blob_k2, sig_k2)
        errs = []
        if dec_err:
            errs.append(dec_err)
        else:
            rep2 = replay_and_score(P2, Q2, sig_k2, c_meta, compute_six=False)
            if rep2["burst"] > 2:
                errs.append(f"refinement burst {rep2['burst']} > 2")
            if not rep2["all_finite"] or rep2["max_excursion"] > EXCURSION_LIMIT:
                errs.append(f"key2 excursion={rep2['max_excursion']:.4f}")
        if blob_k2 == blob_k1:
            errs.append("bytes did not change under disjoint calibration key")
        add_case(
            "integration_anti_bypass",
            "compress_disjoint_key_sensitivity",
            len(errs) == 0,
            "disjoint key produced distinct valid archive" if not errs else "; ".join(errs),
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "compress_disjoint_key_sensitivity", False, f"{exc}")

    # 2.6 Altered calibrate output: disjoint X shift within [-7, 7] + injected exact integers
    try:
        def x_shift_and_ints(sig):
            X = sig[:, :, 0]
            X_new = np.where(X <= 4.5, X + 2.0, X - 2.0)
            X_new = np.clip(X_new, -7.0, 7.0)
            # Inject exact integers including boundary values -7, 0, +7 across tiles and lanes
            int_vals = [-7.0, -4.0, -1.0, 0.0, 2.0, 5.0, 7.0]
            for idx, val in enumerate(int_vals):
                t = (idx * 19 + 3) % sig.shape[0]
                l = (idx * 5 + 1) % 12
                X_new[t, l] = val
                t2 = (idx * 23 + 11) % sig.shape[0]
                l2 = (idx * 7 + 4) % 12
                X_new[t2, l2] = -val
            sig[:, :, 0] = X_new
            return sig

        sig_xmod = x_shift_and_ints(orig_calibrate(c_ids, c_pos, 1001).copy())
        tracker.reset()
        tracker.calibrate_transform = x_shift_and_ints
        try:
            blob_xmod, _ = call_compress(c_ids, c_pos, 1001)
        finally:
            tracker.calibrate_transform = None
        errs = []
        if blob_xmod == blob_k1:
            errs.append("bytes unchanged despite disjoint X shift")
        Px, Qx, dec_err = decode_and_validate_archive(blob_xmod, sig_xmod)
        if dec_err:
            errs.append(dec_err)
        else:
            repx = replay_and_score(Px, Qx, sig_xmod, c_meta, compute_six=False)
            if repx["burst"] > 2:
                errs.append(f"refinement burst {repx['burst']} > 2")
            if not repx["all_finite"] or repx["max_excursion"] > EXCURSION_LIMIT:
                errs.append(f"excursion={repx['max_excursion']:.4f} > {EXCURSION_LIMIT}")
        add_case(
            "integration_anti_bypass",
            "compress_perturbed_X_and_exact_integers",
            len(errs) == 0,
            f"shifted X + exact integers valid (max_exc={repx['max_excursion']:.4f})" if not errs else "; ".join(errs),
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "compress_perturbed_X_and_exact_integers", False, f"{exc}")

    # 2.7 Altered calibrate output: permuted B and C components + modified A within (0, 1)
    try:
        def perm_bc_mod_a(sig):
            sig[:, :, 1:4] = np.clip(np.power(sig[:, :, 1:4], 1.12), 0.05, 0.995)
            sig[:, :, 4:7] = sig[:, :, [6, 4, 5]]
            sig[:, :, 7:10] = sig[:, :, [8, 9, 7]]
            return sig

        sig_pmod = perm_bc_mod_a(orig_calibrate(c_ids, c_pos, 1001).copy())
        tracker.reset()
        tracker.calibrate_transform = perm_bc_mod_a
        try:
            blob_pmod, _ = call_compress(c_ids, c_pos, 1001)
        finally:
            tracker.calibrate_transform = None
        errs = []
        Pp, Qp, dec_err = decode_and_validate_archive(blob_pmod, sig_pmod)
        if dec_err:
            errs.append(dec_err)
        else:
            repp = replay_and_score(Pp, Qp, sig_pmod, c_meta, compute_six=False)
            if repp["burst"] > 2:
                errs.append(f"refinement burst {repp['burst']} > 2")
            if not repp["all_finite"] or repp["max_excursion"] > EXCURSION_LIMIT:
                errs.append(f"excursion={repp['max_excursion']:.4f} > {EXCURSION_LIMIT}")
        add_case(
            "integration_anti_bypass",
            "compress_permuted_BC_and_modified_A",
            len(errs) == 0,
            f"permuted B/C + modified A valid (max_exc={repp['max_excursion']:.4f})" if not errs else "; ".join(errs),
        )
    except Exception as exc:
        add_case("integration_anti_bypass", "compress_permuted_BC_and_modified_A", False, f"{exc}")

    # -----------------------------------------------------------------------
    # Family 3: Boundary, Coordinate, Format & Excursion Domain Cases
    # -----------------------------------------------------------------------
    erng = np.random.Generator(np.random.PCG64(777001))
    edge_cases = [
        ("edge_minimal_n2", ["L"], [[]], 13),
        (
            "edge_full_alphabet_gaps_lower",
            ["-lA-gVsErTiDpKqNfYmHwCxBuZo-", "oZuBxCwHmYfNqKpDiTrEsVgAl"],
            [[(0, 5), (20, 25)], [(10, 15)]],
            29,
        ),
        (
            "edge_tile_boundary_n31",
            [_rand_seq(erng, 30, COMMON_AA)],
            [[]],
            31,
        ),
        (
            "edge_tile_boundary_n32",
            [_rand_seq(erng, 31, COMMON_AA)],
            [[]],
            32,
        ),
        (
            "edge_tile_boundary_n33",
            [_rand_seq(erng, 32, COMMON_AA)],
            [[]],
            33,
        ),
        (
            "edge_tile_boundary_n64",
            [_rand_seq(erng, 28, COMMON_AA), _rand_seq(erng, 28, COMMON_AA)],
            [[(4, 10)], [(0, 5)]],
            64,
        ),
        (
            "edge_complete_relocation_5touching",
            [_rand_seq(erng, 35, ALPHABET, gap_prob=0.1, lower_prob=0.2), _rand_seq(erng, 40, ALPHABET)],
            [[(0, 5), (5, 12), (12, 20), (20, 27), (27, 35)], [(0, 40)]],
            101,
        ),
        (
            "edge_zero_moved_residues",
            [_rand_seq(erng, 38, ALPHABET) for _ in range(3)],
            [[], [], []],
            202,
        ),
        (
            "edge_max_row_len_1024",
            [_rand_seq(erng, 1024, ALPHABET, gap_prob=0.02, lower_prob=0.05)],
            [[(0, 40), (500, 550), (980, 1024)]],
            0,
        ),
        (
            "edge_max_row_count_192",
            [_rand_seq(erng, int(erng.integers(4, 14)), ALPHABET) for _ in range(192)],
            [[(0, 2)] if (i % 4 == 0) else ([] if (i % 2 == 1) else [(1, 3), (3, 4)]) for i in range(192)],
            (1 << 31) - 1,
        ),
    ]

    for cid, rows, spans, key in edge_cases:
        try:
            ref_ids, ref_pos, meta = ref_pack_and_meta(rows, spans)
            tracker.reset()
            (ids, pos), out_p = call_pack(rows, spans)
            errs = []
            terr = check_pack_output_type(ids, pos)
            if terr:
                errs.append(terr)
            if out_p:
                errs.append("pack stdout")
            if not (np.array_equal(ids, ref_ids) and np.array_equal(pos, ref_pos)):
                errs.append("packed ids/positions mismatch")
            errs.extend(verify_pack_hooks(tracker, rows, meta))

            tracker.reset()
            blob, out_c = call_compress(ids, pos, key)
            if out_c:
                errs.append("compress stdout")
            if len(tracker.calibrate_calls) < 1 or tracker.posblock_forward_calls < 1:
                errs.append("missing calibrate/PositionBlock hook")

            sig = orig_calibrate(ref_ids, ref_pos, key)
            P, Q, dec_err = decode_and_validate_archive(blob, sig)
            max_exc = float("nan")
            if dec_err:
                errs.append(dec_err)
            else:
                rep = replay_and_score(P, Q, sig, meta, compute_six=False)
                max_exc = rep["max_excursion"]
                if rep["burst"] > 2:
                    errs.append(f"refinement burst {rep['burst']} > 2")
                if not rep["all_finite"] or max_exc > EXCURSION_LIMIT:
                    errs.append(f"excursion={max_exc:.4f} finite={rep['all_finite']}")
            add_case(
                "boundary_and_format_domain",
                cid,
                len(errs) == 0,
                f"N={meta['N']} key={key} max_exc={max_exc:.4f}" if not errs else "; ".join(errs),
                {"N": meta["N"], "max_excursion": max_exc if math.isfinite(max_exc) else None},
            )
        except Exception as exc:
            add_case("boundary_and_format_domain", cid, False, f"{exc}")

    # -----------------------------------------------------------------------
    # Families 4..7: 12 Independent Hidden Scored Regimes (4 Groups x 3)
    # -----------------------------------------------------------------------
    regimes = build_12_hidden_regimes()
    all_family_metrics = []
    densities = []

    # Sanity-check our own hidden suite satisfies CONTRACT.md bounds
    for group_name, fam_id, rows, spans, key in regimes:
        ref_ids, ref_pos, meta = ref_pack_and_meta(rows, spans)
        assert 7000 <= meta["N"] <= 16384, f"{fam_id}: N={meta['N']} out of [7000,16384]"
        assert 0.06 <= meta["moved_density"] <= 0.15, f"{fam_id}: density={meta['moved_density']:.4f} out of [0.06,0.15]"
        densities.append(meta["moved_density"])
    mean_density = sum(densities) / len(densities)
    assert 0.10 <= mean_density <= 0.12, f"suite mean density {mean_density:.4f} out of [0.10,0.12]"
    print(f"Suite stats: 12 regimes, mean moved density = {mean_density:.4f}", file=sys.stderr, flush=True)

    for group_name, fam_id, rows, spans, key in regimes:
        elapsed = time.perf_counter() - t_start
        if elapsed > SOFT_DEADLINE_SEC:
            add_case(group_name, fam_id, False, f"skipped due to soft timeout ({elapsed:.1f}s > {SOFT_DEADLINE_SEC}s)")
            all_family_metrics.append(None)
            continue

        try:
            t0 = time.perf_counter()
            ref_ids, ref_pos, meta = ref_pack_and_meta(rows, spans)

            tracker.reset()
            (ids, pos), out_p = call_pack(rows, spans)
            errs = []
            terr = check_pack_output_type(ids, pos)
            if terr:
                errs.append(terr)
            if out_p:
                errs.append("pack stdout")
            if not (np.array_equal(ids, ref_ids) and np.array_equal(pos, ref_pos)):
                errs.append("packed ids/positions mismatch")
            errs.extend(verify_pack_hooks(tracker, rows, meta))

            tracker.reset()
            blob, out_c = call_compress(ids, pos, key)
            dt = time.perf_counter() - t0
            if out_c:
                errs.append("compress stdout")
            if len(tracker.calibrate_calls) < 1 or tracker.posblock_forward_calls < 1:
                errs.append("missing calibrate/PositionBlock hook")

            sig = orig_calibrate(ref_ids, ref_pos, key)
            P, Q, dec_err = decode_and_validate_archive(blob, sig)
            if dec_err:
                errs.append(dec_err)
                all_family_metrics.append(None)
                add_case(group_name, fam_id, False, "; ".join(errs), {"N": meta["N"], "sec": round(dt, 3)})
                continue

            rep = replay_and_score(P, Q, sig, meta, compute_six=True)
            if rep["burst"] > 2:
                errs.append(f"refinement burst {rep['burst']} > 2")
            if not rep["all_finite"]:
                errs.append("non-finite state during replay")
            if rep["max_excursion"] > EXCURSION_LIMIT:
                errs.append(f"excursion {rep['max_excursion']:.6f} > {EXCURSION_LIMIT}")

            metrics = rep.get("metrics")
            if metrics is not None:
                all_family_metrics.append(metrics)
                for mname, ceil_val in FAMILY_CEILINGS.items():
                    if metrics[mname] > ceil_val:
                        errs.append(f"{mname}={metrics[mname]:.6g} > {ceil_val:.6g}")
            else:
                all_family_metrics.append(None)

            detail = (
                f"N={meta['N']} dens={meta['moved_density']:.3f} sec={dt:.2f} exc={rep['max_excursion']:.4f} "
                + (" ".join(f"{k}={metrics[k]:.4g}" for k in SUITE_CEILINGS) if metrics else "")
            )
            if errs:
                detail = "; ".join(errs) + " | " + detail
            add_case(
                group_name,
                fam_id,
                len(errs) == 0,
                detail,
                {
                    "N": meta["N"],
                    "moved_density": round(meta["moved_density"], 5),
                    "sec": round(dt, 3),
                    "max_excursion": rep["max_excursion"],
                    "metrics": metrics,
                    "burst": rep["burst"],
                    "archive_sha256": sha256_bytes(blob),
                },
            )
        except Exception as exc:
            all_family_metrics.append(None)
            add_case(group_name, fam_id, False, f"{exc}")

    # -----------------------------------------------------------------------
    # Family 8: Suite Means & Resource / Thread / Runtime Budgets
    # -----------------------------------------------------------------------
    valid_metrics = [m for m in all_family_metrics if m is not None]
    for mname, suite_ceil in SUITE_CEILINGS.items():
        if len(valid_metrics) != 12:
            add_case(
                "suite_aggregates_and_resources",
                f"suite_mean_{mname.lower()}",
                False,
                f"only {len(valid_metrics)}/12 scored families produced valid metrics",
            )
        else:
            mean_val = sum(m[mname] for m in valid_metrics) / 12.0
            max_val = max(m[mname] for m in valid_metrics)
            headroom_pct = (suite_ceil - mean_val) / suite_ceil * 100.0
            ok = mean_val <= suite_ceil
            add_case(
                "suite_aggregates_and_resources",
                f"suite_mean_{mname.lower()}",
                ok,
                f"mean={mean_val:.6g} <= {suite_ceil:.6g} (headroom={headroom_pct:.2f}%, max_fam={max_val:.6g})",
                {
                    "suite_mean": mean_val,
                    "suite_ceiling": suite_ceil,
                    "max_family": max_val,
                    "family_ceiling": FAMILY_CEILINGS[mname],
                    "headroom_pct": round(headroom_pct, 3),
                },
            )

    # Peak RSS check (larger of self and children)
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss = max(rss_self, rss_child)
    add_case(
        "suite_aggregates_and_resources",
        "resource_rss_budget",
        peak_rss <= RSS_LIMIT_KIB,
        f"peak_rss={peak_rss} KiB (self={rss_self}, child={rss_child}) <= {RSS_LIMIT_KIB} KiB",
        {"peak_rss_kib": peak_rss, "rss_self_kib": rss_self, "rss_child_kib": rss_child},
    )

    # Thread hygiene check
    t_threads = torch.get_num_threads()
    env_bad = []
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS"):
        val = os.environ.get(var)
        if val is not None:
            try:
                if int(val) > 2:
                    env_bad.append(f"{var}={val}")
            except ValueError:
                pass
    th_ok = (t_threads <= 2) and (len(env_bad) == 0)
    add_case(
        "suite_aggregates_and_resources",
        "cpu_thread_hygiene",
        th_ok,
        f"torch_threads={t_threads}, env_violations={env_bad}",
    )

    # Runtime check
    total_sec = time.perf_counter() - t_start
    add_case(
        "suite_aggregates_and_resources",
        "runtime_budget",
        total_sec <= RUNTIME_LIMIT_SEC,
        f"elapsed={total_sec:.2f}s <= {RUNTIME_LIMIT_SEC}s",
        {"elapsed_sec": round(total_sec, 3)},
    )

    finalize_and_exit()


if __name__ == "__main__":
    main()
