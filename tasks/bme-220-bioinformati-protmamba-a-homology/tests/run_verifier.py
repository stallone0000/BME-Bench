#!/usr/bin/env python3
"""Independent blind verifier for progressive protein context archive task."""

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
import tempfile
import time
import traceback
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen contract constants (derived strictly from public CONTRACT.md & env)
# ---------------------------------------------------------------------------
WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")
RESULTS_PATH = LOG_DIR / "results.json"
REWARD_PATH = LOG_DIR / "reward.txt"

FROZEN_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
FROZEN_UTILS_SHA256 = "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16"
FROZEN_FIM_PREFIX_LEN = 4239
FROZEN_FIM_PREFIX_SHA256 = "62cdcca62c2d354a76d8e7e4ecf9389979acf2eea41f510bb1d2653d79b25763"
FROZEN_MODULES_PREFIX_LEN = 1898
FROZEN_MODULES_PREFIX_SHA256 = "651915892913d361132a2e8df4ff18c3d699844a60331fa07bd1f7be71be1dd5"

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
AA_TO_ID_REF = {ch: 4 + i for i, ch in enumerate(ALPHABET)}
LANES = 12
PAIRS = 6
TILE_SIZE = 32
RECORD_BYTES = 19
EXCURSION_LIMIT = 1.56
RUNTIME_BUDGET_SEC = 580.0
RSS_LIMIT_KIB = 3145728  # 3 GiB

SUITE_CEILINGS = {
    "switch": 0.00216,
    "preview": 1.26e-7,
    "full": 1.26e-7,
    "shared": 0.0607,
    "moved": 0.0658,
    "handoff": 0.0460,
}

EACH_FAMILY_CEILINGS = {
    "switch": 0.00239,
    "preview": 1.29e-7,
    "full": 1.29e-7,
    "shared": 0.0686,
    "moved": 0.0722,
    "handoff": 0.0479,
}

METRIC_NAMES = ("switch", "preview", "full", "shared", "moved", "handoff")


# ---------------------------------------------------------------------------
# Stdout capture (captures both Python sys.stdout and OS fd 1)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def capture_all_stdout():
    sys.stdout.flush()
    saved_fd = os.dup(1)
    saved_py_stdout = sys.stdout
    buf = io.StringIO()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            sys.stdout = buf
            yield buf, tmp
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            sys.stdout = saved_py_stdout
            os.dup2(saved_fd, 1)
            os.close(saved_fd)


def run_no_stdout(fn, *args, **kwargs):
    """Run fn(*args, **kwargs) and return (result, stdout_bytes_len, stdout_sample)."""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    saved_py_stdout = sys.stdout
    py_buf = io.StringIO()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            sys.stdout = py_buf
            res = fn(*args, **kwargs)
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            sys.stdout = saved_py_stdout
            os.dup2(saved_fd, 1)
            os.close(saved_fd)
        tmp.seek(0)
        fd_bytes = tmp.read()
    py_bytes = py_buf.getvalue().encode("utf-8", errors="replace")
    total_bytes = fd_bytes + py_bytes
    sample = total_bytes[:200].decode("utf-8", errors="replace")
    return res, len(total_bytes), sample


# ---------------------------------------------------------------------------
# Independent Reference Implementations (strictly from CONTRACT.md)
# ---------------------------------------------------------------------------
def clean_row_ref(row: str) -> str:
    return row.replace("-", "").upper()


def ref_pack(rows: list[str], spans: list[list[tuple[int, int]]]):
    assert 1 <= len(rows) <= 192
    assert len(spans) == len(rows)
    out_ids: list[int] = []
    out_pos: list[int] = []
    for row, r_spans in zip(rows, spans):
        cleaned = clean_row_ref(row)
        L = len(cleaned)
        assert 1 <= L <= 1024
        assert 0 <= len(r_spans) <= 5
        toks = [AA_TO_ID_REF[ch] for ch in cleaned]
        # Verify span invariants
        prev_b = 0
        for a, b in r_spans:
            assert 0 <= a < b <= L
            assert a >= prev_b
            prev_b = b
        # Body: <cls> at pos 0, unmasked residues with markers 33..37
        out_ids.append(0)
        out_pos.append(0)
        cur = 0
        for idx, (a, b) in enumerate(r_spans):
            for r in range(cur, a):
                out_ids.append(toks[r])
                out_pos.append(r + 1)
            out_ids.append(33 + idx)
            out_pos.append(a + 1)
            cur = b
        for r in range(cur, L):
            out_ids.append(toks[r])
            out_pos.append(r + 1)
        if r_spans:
            out_ids.append(2)
            out_pos.append(0)
            for idx, (a, b) in enumerate(r_spans):
                out_ids.append(33 + idx)
                out_pos.append(a + 1)
                for r in range(a, b):
                    out_ids.append(toks[r])
                    out_pos.append(r + 1)
    ids = np.ascontiguousarray(out_ids, dtype=np.int64)
    pos = np.ascontiguousarray(out_pos, dtype=np.int64)
    assert len(ids) <= 16384
    return ids, pos


def extract_metadata_from_ids(ids: np.ndarray):
    """Derive chain_ranges, K, M, use_Q strictly from serialized ids per CONTRACT.md."""
    N = int(ids.shape[0])
    starts = np.flatnonzero(ids == 0)
    assert len(starts) >= 1 and starts[0] == 0, "Serialized ids must start with <cls> (0)"
    chain_ranges = []
    chain_ends = set()
    for idx in range(len(starts)):
        s = int(starts[idx])
        e = int(starts[idx + 1]) if idx + 1 < len(starts) else N
        chain_ranges.append((s, e))
        chain_ends.add(e - 1)

    num_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    tile_ends = {min(N, TILE_SIZE * (tile + 1)) - 1 for tile in range(num_tiles)}
    K = np.array(sorted(chain_ends | tile_ends), dtype=np.int64)

    M_list = []
    in_appended = False
    for t in range(N):
        tok = int(ids[t])
        if tok == 0:
            in_appended = False
        elif tok == 2:
            in_appended = True
        elif in_appended and 4 <= tok <= 28:
            M_list.append(t - 1)
    M = np.array(M_list, dtype=np.int64)

    is_K = np.zeros(N, dtype=bool)
    is_K[K] = True
    toggles_before = np.zeros(N, dtype=np.int64)
    if N > 1:
        toggles_before[1:] = np.cumsum(is_K[:-1])
    is_M = np.zeros(N, dtype=bool)
    if len(M) > 0:
        is_M[M] = True
    use_Q = is_M | ((toggles_before & 1) == 1)
    return chain_ranges, K, M, use_Q


def decode_and_validate_archive(blob: Any, N: int, X: np.ndarray):
    """Validate binary layout, nibbles, refinement words, Q bounds, and pair bandwidth."""
    if type(blob) is not bytes:
        raise ValueError(f"Expected exact Python bytes, got {type(blob).__name__}")
    num_tiles = (N + TILE_SIZE - 1) // TILE_SIZE
    expected_len = num_tiles * LANES * RECORD_BYTES
    if len(blob) != expected_len:
        raise ValueError(f"Archive length {len(blob)} != expected {expected_len} for N={N}")

    P = np.zeros((N, LANES), dtype=np.int64)
    ref = np.zeros((N, LANES), dtype=np.int64)

    mv = memoryview(blob)
    for tile in range(num_tiles):
        t_base = tile * TILE_SIZE
        for lane in range(LANES):
            off_byte = (tile * LANES + lane) * RECORD_BYTES
            rec = mv[off_byte : off_byte + RECORD_BYTES]
            # Decode 32 signed 4-bit two's complement nibbles
            for m in range(16):
                b = rec[m]
                lo = b & 0x0F
                hi = (b >> 4) & 0x0F
                v_even = lo - 16 if lo >= 8 else lo
                v_odd = hi - 16 if hi >= 8 else hi
                t_even = t_base + 2 * m
                t_odd = t_base + 2 * m + 1
                if t_even < N:
                    P[t_even, lane] = v_even
                elif v_even != 0:
                    raise ValueError(f"Non-zero unused nibble {v_even} at tile={tile} lane={lane} off={2*m}")
                if t_odd < N:
                    P[t_odd, lane] = v_odd
                elif v_odd != 0:
                    raise ValueError(f"Non-zero unused nibble {v_odd} at tile={tile} lane={lane} off={2*m+1}")

            # Decode 24-bit little-endian refinement word
            w = rec[16] | (rec[17] << 8) | (rec[18] << 16)
            k = w & 0x07
            if k > 4:
                raise ValueError(f"Refinement count k={k} > 4 at tile={tile} lane={lane}")
            if (w >> (3 + 5 * k)) != 0:
                raise ValueError(f"Non-zero padding bits in refinement word 0x{w:06x} (k={k}) at tile={tile} lane={lane}")
            prev_off = -1
            for j in range(k):
                pos_off = (w >> (3 + 5 * j)) & 0x1F
                if pos_off <= prev_off:
                    raise ValueError(f"Refinement offsets not strictly increasing at tile={tile} lane={lane}")
                prev_off = pos_off
                t_abs = t_base + pos_off
                if t_abs >= N:
                    raise ValueError(f"Refinement on unused offset {pos_off} (t={t_abs} >= N={N}) at tile={tile} lane={lane}")
                ref[t_abs, lane] = 1

    P_f = P.astype(np.float64)
    Q = P_f + 0.5 * ref.astype(np.float64)

    # Check floor(X) <= Q <= ceil(X) and exact integer non-refinement
    lo_x = np.floor(X)
    hi_x = np.ceil(X)
    if np.any(Q < lo_x) or np.any(Q > hi_x):
        bad = np.argwhere((Q < lo_x) | (Q > hi_x))[0]
        t, l = int(bad[0]), int(bad[1])
        raise ValueError(f"Q[{t},{l}]={Q[t,l]} outside [floor(X)={lo_x[t,l]}, ceil(X)={hi_x[t,l]}] for X={X[t,l]}")

    is_int = (X == lo_x)
    if np.any(is_int & ((Q != X) | (ref != 0))):
        bad = np.argwhere(is_int & ((Q != X) | (ref != 0)))[0]
        t, l = int(bad[0]), int(bad[1])
        raise ValueError(f"Exact integer X[{t},{l}]={X[t,l]} violated: Q={Q[t,l]}, ref={ref[t,l]}")

    # Check pair refinement bandwidth: rolling window [max(0, t-7), t] <= 2
    for p in range(PAIRS):
        pair_ref = ref[:, 2 * p] + ref[:, 2 * p + 1]
        cs = np.empty(N + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(pair_ref, out=cs[1:])
        idx = np.arange(N, dtype=np.int64)
        lo_idx = np.maximum(0, idx - 7)
        win_sum = cs[idx + 1] - cs[lo_idx]
        if np.any(win_sum > 2):
            t_bad = int(np.flatnonzero(win_sum > 2)[0])
            raise ValueError(
                f"Pair refinement bandwidth exceeded: pair={p}, t={t_bad}, window_sum={int(win_sum[t_bad])} > 2"
            )

    return P_f, Q, ref


def replay_and_score(ids: np.ndarray, cal: np.ndarray, P_f: np.ndarray, Q: np.ndarray, compute_metrics: bool = True):
    """Exact float64 causal replay of U, V, W, R, Z, Y and 6 metrics."""
    N = int(ids.shape[0])
    chain_ranges, K, M, use_Q = extract_metadata_from_ids(ids)

    X = cal[:, :, 0]
    A = cal[:, :, 1:4]
    B = cal[:, :, 4:7]
    C = cal[:, :, 7:10]

    L = np.where(use_Q[:, None], Q, P_f)

    dU = B * (P_f - X)[:, :, None]
    dV = B * (Q - X)[:, :, None]
    dW = B * (L - X)[:, :, None]

    U = np.empty((N, LANES, 3), dtype=np.float64)
    V = np.empty((N, LANES, 3), dtype=np.float64)
    W = np.empty((N, LANES, 3), dtype=np.float64)
    u = np.zeros((LANES, 3), dtype=np.float64)
    v = np.zeros((LANES, 3), dtype=np.float64)
    w = np.zeros((LANES, 3), dtype=np.float64)

    for t in range(N):
        At = A[t]
        u = At * u + dU[t]
        v = At * v + dV[t]
        w = At * w + dW[t]
        U[t] = u
        V[t] = v
        W[t] = w

    R = np.sum(C * W, axis=-1)  # (N, 12)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    pair_in = (R[:, 0::2] + R[:, 1::2]) * inv_sqrt2  # (N, 6)

    Z = np.empty((N, PAIRS), dtype=np.float64)
    z = np.zeros(PAIRS, dtype=np.float64)
    for t in range(N):
        z = 0.985 * z + pair_in[t]
        Z[t] = z

    Y = R + 0.65 * np.repeat(Z, 2, axis=-1)

    for name, arr in (("U", U), ("V", V), ("W", W), ("Z", Z), ("R", R), ("Y", Y)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in state {name}")

    max_u = float(np.max(np.abs(U)))
    max_v = float(np.max(np.abs(V)))
    max_w = float(np.max(np.abs(W)))
    max_z = float(np.max(np.abs(Z)))
    max_abs = max(max_u, max_v, max_w, max_z)
    if max_abs > EXCURSION_LIMIT:
        raise ValueError(
            f"Excursion limit violated: max_abs={max_abs:.6f} > {EXCURSION_LIMIT} "
            f"(|U|={max_u:.5f}, |V|={max_v:.5f}, |W|={max_w:.5f}, |Z|={max_z:.5f})"
        )

    out = {
        "max_abs": max_abs,
        "max_u": max_u,
        "max_v": max_v,
        "max_w": max_w,
        "max_z": max_z,
        "K_count": int(len(K)),
        "M_count": int(len(M)),
    }
    if not compute_metrics:
        return out

    # 1. Switch
    diff_uw = U[K] - W[K]
    diff_vw = V[K] - W[K]
    err_switch = float((np.sum(diff_uw * diff_uw) + np.sum(diff_vw * diff_vw)) / (72.0 * len(K)))

    # 2 & 3. Preview & Full delayed cache clocks
    inv_sqrt12 = 1.0 / math.sqrt(12.0)

    def eval_clock(first_idx: int, S_arr: np.ndarray) -> float:
        ts = np.arange(first_idx, N, 16, dtype=np.int64)
        assert len(ts) > 0, f"Empty clock for f={first_idx}, N={N}"
        errs = np.empty(len(ts), dtype=np.float64)
        for i, t in enumerate(ts):
            if i < 2:
                D = W[t - 16]
            else:
                D = W[t - 16] - 0.4 * W[t - 48]
            a_val = float(np.sum(C[t] * S_arr[t - 16])) * inv_sqrt12
            b_val = float(np.sum(B[t] * D)) * inv_sqrt12
            errs[i] = 0.5 * (a_val * a_val + b_val * b_val)
        return float(np.mean(errs))

    err_preview = eval_clock(27, U)
    err_full = eval_clock(35, V)

    # 4. Shared
    err_shared = float(np.mean(Z * Z))

    # 5. Moved
    assert len(M) > 0, "Scored family must have nonempty M"
    YM = Y[M]
    err_moved = float(np.mean(YM * YM))

    # 6. Handoff
    h = np.zeros(N, dtype=np.float64)
    for cs, ce in chain_ranges:
        h[ce - 1] += 4.0
        for s in range(max(cs, ce - 4), ce - 1):
            h[s] += 1.0
    h[K] += 0.5
    G = (
        np.sum(U * U, axis=(1, 2))
        + np.sum(V * V, axis=(1, 2))
        + np.sum(W * W, axis=(1, 2))
        + np.sum(Z * Z, axis=1)
    ) / 114.0
    err_handoff = float(np.sum(h * G) / np.sum(h))

    out["metrics"] = {
        "switch": err_switch,
        "preview": err_preview,
        "full": err_full,
        "shared": err_shared,
        "moved": err_moved,
        "handoff": err_handoff,
    }
    return out


# ---------------------------------------------------------------------------
# Independent Synthetic Protein Family Generators (12 Regimes in 4 Groups)
# ---------------------------------------------------------------------------
def _rand_seq(rng: np.random.Generator, cleaned_len: int, gap_prob: float = 0.12, lower_prob: float = 0.08, alphabet: str = ALPHABET) -> str:
    idx = rng.integers(0, len(alphabet), size=cleaned_len)
    chars = []
    for k in idx:
        if gap_prob > 0.0 and rng.random() < gap_prob:
            chars.append("-" * int(rng.integers(1, 4)))
        ch = alphabet[int(k)]
        if lower_prob > 0.0 and rng.random() < lower_prob:
            ch = ch.lower()
        chars.append(ch)
    if gap_prob > 0.0 and rng.random() < gap_prob:
        chars.append("-")
    return "".join(chars)


def _sample_disjoint_spans(rng: np.random.Generator, L: int, n_spans: int, target_total_len: int, allow_touching: bool = False):
    if n_spans <= 0 or target_total_len <= 0 or L <= 0:
        return []
    target_total_len = min(target_total_len, L)
    n_spans = min(n_spans, 5, target_total_len)
    # Partition target_total_len into n_spans positive lengths
    if n_spans == 1:
        lengths = [target_total_len]
    else:
        cuts = sorted(rng.choice(np.arange(1, target_total_len), size=n_spans - 1, replace=False).tolist())
        pts = [0] + cuts + [target_total_len]
        lengths = [pts[i + 1] - pts[i] for i in range(n_spans)]
    slack = L - target_total_len
    if allow_touching:
        # Distribute slack across n_spans + 1 gaps (some can be 0 -> touching!)
        gaps = rng.multinomial(slack, np.ones(n_spans + 1) / (n_spans + 1)).tolist()
    else:
        min_inner = max(0, n_spans - 1)
        if slack >= min_inner:
            extra = slack - min_inner
            gaps = rng.multinomial(extra, np.ones(n_spans + 1) / (n_spans + 1)).tolist()
            for i in range(1, n_spans):
                gaps[i] += 1
        else:
            gaps = rng.multinomial(slack, np.ones(n_spans + 1) / (n_spans + 1)).tolist()
    spans = []
    cur = gaps[0]
    for i in range(n_spans):
        a = cur
        b = a + lengths[i]
        spans.append((int(a), int(b)))
        cur = b + gaps[i + 1]
    return spans


def _serialized_len(cleaned_len: int, n_spans: int) -> int:
    # <cls> + cleaned_len + (1 for <eos> + 2*n_spans for both marker copies if n_spans > 0)
    return 1 + cleaned_len + (1 + 2 * n_spans if n_spans > 0 else 0)


def build_scored_suite():
    """Return 12 distinct scored families in 4 groups of 3, strictly within CONTRACT.md bounds."""
    suite = []

    # ---- Group 1: Chain Scale & Toggle Cadence ----
    # 1.1: Long chains, low toggle frequency, long tile-crossing spans
    rng = np.random.Generator(np.random.PCG64(2026123001))
    rows, spans = [], []
    for _ in range(15):
        L = int(rng.integers(720, 940))
        rows.append(_rand_seq(rng, L, gap_prob=0.10, lower_prob=0.06))
        ns = int(rng.integers(1, 4))
        tlen = int(round(L * rng.uniform(0.09, 0.13)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    suite.append(("scored_group_1_chain_scale", "r01_long_chains_low_toggles", rows, spans, 110471))

    # 1.2: Short chains, rapid chain-boundary K toggles & dense handoff weights
    rng = np.random.Generator(np.random.PCG64(2026123002))
    rows, spans = [], []
    for _ in range(180):
        L = int(rng.integers(45, 78))
        rows.append(_rand_seq(rng, L, gap_prob=0.08, lower_prob=0.05))
        if rng.random() < 0.72:
            ns = int(rng.integers(1, 3))
            tlen = int(max(2, round(L * rng.uniform(0.11, 0.18))))
            spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=True))
        else:
            spans.append([])
    suite.append(("scored_group_1_chain_scale", "r02_short_chains_rapid_toggles", rows, spans, 220893))

    # 1.3: Bimodal chain lengths (alternating giant 950-1024 and tiny 14-36 chains)
    rng = np.random.Generator(np.random.PCG64(2026123003))
    rows, spans = [], []
    for idx in range(92):
        if idx % 10 == 0:
            L = int(rng.integers(930, 1025))
            ns = int(rng.integers(2, 5))
            tlen = int(round(L * rng.uniform(0.11, 0.14)))
        else:
            L = int(rng.integers(14, 38))
            ns = 1 if rng.random() < 0.55 else 0
            tlen = int(max(2, round(L * rng.uniform(0.15, 0.25)))) if ns else 0
        rows.append(_rand_seq(rng, L, gap_prob=0.12, lower_prob=0.07))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=True))
    suite.append(("scored_group_1_chain_scale", "r03_bimodal_chains_mixed", rows, spans, 331217))

    # ---- Group 2: FIM Span Topology ----
    # 2.1: Dense micro-spans (4-5 spans per row, touching spans, marker-heavy)
    rng = np.random.Generator(np.random.PCG64(2026123004))
    rows, spans = [], []
    for _ in range(52):
        L = int(rng.integers(160, 225))
        rows.append(_rand_seq(rng, L, gap_prob=0.07, lower_prob=0.04))
        ns = int(rng.integers(4, 6))
        tlen = int(round(L * rng.uniform(0.068, 0.095)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=True))
    suite.append(("scored_group_2_span_topology", "r04_dense_micro_spans", rows, spans, 441659))

    # 2.2: Long contiguous relocated blocks (sustained M bursts across tiles)
    rng = np.random.Generator(np.random.PCG64(2026123005))
    rows, spans = [], []
    for _ in range(28):
        L = int(rng.integers(420, 560))
        rows.append(_rand_seq(rng, L, gap_prob=0.09, lower_prob=0.06))
        ns = 1 if rng.random() < 0.7 else 2
        tlen = int(round(L * rng.uniform(0.132, 0.155)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    suite.append(("scored_group_2_span_topology", "r05_long_contiguous_blocks", rows, spans, 552011))

    # 2.3: Skewed row coverage (most rows unmasked, selected rows 90-100% relocated)
    rng = np.random.Generator(np.random.PCG64(2026123006))
    rows, spans = [], []
    for idx in range(72):
        L = int(rng.integers(110, 160))
        rows.append(_rand_seq(rng, L, gap_prob=0.10, lower_prob=0.08))
        if idx % 9 == 0:
            # 100% relocated in 2-3 touching spans
            ns = int(rng.integers(2, 4))
            spans.append(_sample_disjoint_spans(rng, L, ns, L, allow_touching=True))
        else:
            spans.append([])
    suite.append(("scored_group_2_span_topology", "r06_skewed_row_coverage", rows, spans, 662483))

    # ---- Group 3: Boundary Alignment & MSA Noise ----
    # 3.1: Tile-coincident chains (serialized row lengths multiples of 32 -> frequent K coincidences, exact N=10240)
    rng = np.random.Generator(np.random.PCG64(2026123007))
    rows, spans = [], []
    # 80 chains of serialized length 128 -> exact N = 10240 (320 tiles)
    for idx in range(80):
        if idx % 4 == 0:
            ns = 0
            L = 127  # 1 + 127 = 128
            tlen = 0
        else:
            ns = int(rng.integers(1, 4))
            # 1 + L + 1 + 2*ns = 128 => L = 126 - 2*ns
            L = 126 - 2 * ns
            tlen = int(round(128 * rng.uniform(0.10, 0.14)))
        rows.append(_rand_seq(rng, L, gap_prob=0.11, lower_prob=0.05))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    suite.append(("scored_group_3_boundary_alignment", "r07_tile_coincident_chains", rows, spans, 772909))

    # 3.2: Clock-aligned appends & partial 1-token last tile (exact N = 15361 = 480*32 + 1)
    rng = np.random.Generator(np.random.PCG64(2026123008))
    rows, spans = [], []
    # 60 chains of serialized length 256 -> 15360, wait: adjust last chain to 257 -> N = 15361!
    for idx in range(60):
        target_ser = 257 if idx == 59 else 256
        ns = int(rng.integers(1, 3))
        L = target_ser - 2 - 2 * ns
        tlen = int(round(target_ser * rng.uniform(0.125, 0.148)))
        rows.append(_rand_seq(rng, L, gap_prob=0.08, lower_prob=0.06))
        # Place spans near the end of body so appended blocks overlap clock ticks
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    suite.append(("scored_group_3_boundary_alignment", "r08_clock_aligned_partial_tile", rows, spans, 883321))

    # 3.3: Heavy MSA gaps (45% gaps), heavy lowercase insertions (35%), rare residues XBUZO
    rng = np.random.Generator(np.random.PCG64(2026123009))
    rare_heavy_alphabet = ALPHABET + "XBUZOCW"
    rows, spans = [], []
    for _ in range(44):
        L = int(rng.integers(155, 220))
        rows.append(_rand_seq(rng, L, gap_prob=0.45, lower_prob=0.35, alphabet=rare_heavy_alphabet))
        ns = int(rng.integers(1, 4))
        tlen = int(round(L * rng.uniform(0.075, 0.105)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=True))
    suite.append(("scored_group_3_boundary_alignment", "r09_heavy_msa_gaps_rare_aa", rows, spans, 993743))

    # ---- Group 4: Sequence Composition, Min-N & Max-N ----
    # 4.1: Low-complexity tandem repeats & homopolymer runs (correlated activations)
    rng = np.random.Generator(np.random.PCG64(2026123010))
    motifs = ["QQQQQ", "GGSGG", "AAAAV", "EEEEED", "LKLKLK", "PPPPTS", "SSSSN", "RRRRK"]
    rows, spans = [], []
    for _ in range(38):
        L = int(rng.integers(250, 330))
        buf = []
        while sum(len(s) for s in buf) < L:
            m = motifs[int(rng.integers(0, len(motifs)))]
            rep = int(rng.integers(2, 6))
            buf.append(m * rep)
            if rng.random() < 0.35:
                buf.append(_rand_seq(rng, int(rng.integers(3, 10)), gap_prob=0.0, lower_prob=0.0))
        raw = "".join(buf)[:L]
        # Inject occasional gaps/lowercase
        seq = "".join(
            ("-" if rng.random() < 0.08 else "") + (c.lower() if rng.random() < 0.06 else c)
            for c in raw
        )
        rows.append(seq)
        ns = int(rng.integers(1, 4))
        tlen = int(round(L * rng.uniform(0.11, 0.145)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    suite.append(("scored_group_4_scale_and_composition", "r10_low_complexity_repeats", rows, spans, 1104197))

    # 4.2: Near-minimum scored N (~7300), compact low-density (6.8%)
    rng = np.random.Generator(np.random.PCG64(2026123011))
    rows, spans = [], []
    for _ in range(52):
        L = int(rng.integers(125, 152))
        rows.append(_rand_seq(rng, L, gap_prob=0.12, lower_prob=0.05))
        ns = int(rng.integers(1, 3))
        tlen = int(round(L * rng.uniform(0.062, 0.082)))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=True))
    suite.append(("scored_group_4_scale_and_composition", "r11_near_min_n_compact", rows, spans, 1214623))

    # 4.3: Exact maximum N = 16384 capacity stress
    rng = np.random.Generator(np.random.PCG64(2026123012))
    rows, spans = [], []
    remaining = 16384
    for idx in range(42):
        left_chains = 42 - idx
        if left_chains == 1:
            ns = 2
            L = remaining - 2 - 2 * ns
        else:
            avg = remaining // left_chains
            target_ser = int(rng.integers(max(220, avg - 80), min(520, avg + 80)))
            ns = int(rng.integers(1, 4))
            L = target_ser - 2 - 2 * ns
        L = max(10, min(1024, L))
        ser = _serialized_len(L, ns)
        remaining -= ser
        tlen = int(round(ser * rng.uniform(0.125, 0.148)))
        rows.append(_rand_seq(rng, L, gap_prob=0.10, lower_prob=0.08))
        spans.append(_sample_disjoint_spans(rng, L, ns, tlen, allow_touching=False))
    assert remaining == 0, f"Max-N family remaining={remaining}"
    suite.append(("scored_group_4_scale_and_composition", "r12_max_n_16384_capacity", rows, spans, 1325089))

    # Self-verify suite-level contract invariants before running candidate
    densities = []
    for grp, name, r_list, s_list, key in suite:
        ids, _ = ref_pack(r_list, s_list)
        N = len(ids)
        moved = sum(b - a for rs in s_list for a, b in rs)
        dens = moved / N
        assert 7000 <= N <= 16384, f"{name}: N={N} out of [7000, 16384]"
        assert 0.06 <= dens <= 0.15, f"{name}: density={dens:.4f} out of [0.06, 0.15]"
        assert 0 <= key < (1 << 31)
        densities.append(dens)
    mean_dens = float(np.mean(densities))
    assert 0.10 <= mean_dens <= 0.12, f"Suite mean density={mean_dens:.4f} out of [0.10, 0.12]"
    return suite


# ---------------------------------------------------------------------------
# Verifier Harness State
# ---------------------------------------------------------------------------
class VerifierRecorder:
    def __init__(self):
        self.cases = []

    def record(self, case_id: str, family: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)

    def build_report(self, summary: dict) -> dict:
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        failed = total - passed
        families: dict[str, dict] = {}
        for c in self.cases:
            f = c["family"]
            if f not in families:
                families[f] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
            families[f]["total"] += 1
            if c["passed"]:
                families[f]["pass"] += 1
            else:
                families[f]["fail"] += 1
                families[f]["passed"] = False
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": families,
            "cases": self.cases,
            "summary": summary,
        }


def check_thread_limits() -> tuple[bool, str]:
    import torch

    issues = []
    t_threads = torch.get_num_threads()
    if t_threads > 2:
        issues.append(f"torch.get_num_threads()={t_threads} > 2")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        val = os.environ.get(var)
        if val is not None and val != "":
            try:
                ival = int(val)
                if ival > 2:
                    issues.append(f"{var}={val} > 2")
            except ValueError:
                issues.append(f"{var}={val!r} non-integer")
    return (len(issues) == 0), ("; ".join(issues) if issues else f"ok (torch={t_threads})")


def check_array_contract(arr: Any, name: str):
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} is not np.ndarray (got {type(arr).__name__})")
    if arr.ndim != 1:
        raise ValueError(f"{name} ndim={arr.ndim} != 1")
    if arr.dtype != np.dtype(np.int64) or not arr.dtype.isnative:
        raise ValueError(f"{name} dtype={arr.dtype} is not native int64")
    if not arr.flags["C_CONTIGUOUS"]:
        raise ValueError(f"{name} is not C-contiguous")


def patch_workspace_refs(orig_fn, wrapper_fn):
    """Replace any module-level references to orig_fn inside /workspace modules."""
    patched = []
    ws_str = str(WORKSPACE.resolve())
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            resolved = str(pathlib.Path(mod_file).resolve())
        except Exception:
            continue
        if not resolved.startswith(ws_str):
            continue
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for attr, val in list(d.items()):
            if val is orig_fn:
                setattr(mod, attr, wrapper_fn)
                patched.append((mod, attr))
    return patched


def restore_workspace_refs(patched, orig_fn):
    for mod, attr in patched:
        setattr(mod, attr, orig_fn)


def main():
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = VerifierRecorder()
    summary: dict[str, Any] = {}

    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))

    # =========================================================================
    # Family 1: Integrity, Frozen Source, Clean Import, Thread Limits
    # =========================================================================
    fam1 = "integrity_and_env"
    core_dir = WORKSPACE / "core"

    for fname, expected_sha in (("__init__.py", FROZEN_INIT_SHA256), ("utils.py", FROZEN_UTILS_SHA256)):
        p = core_dir / fname
        try:
            raw = p.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            ok = actual == expected_sha
            rec.record(f"frozen_{fname}", fam1, ok, "ok" if ok else f"sha256 mismatch: {actual}")
        except Exception as e:
            rec.record(f"frozen_{fname}", fam1, False, f"read error: {e}")

    for fname, plen, psha in (
        ("fim.py", FROZEN_FIM_PREFIX_LEN, FROZEN_FIM_PREFIX_SHA256),
        ("modules.py", FROZEN_MODULES_PREFIX_LEN, FROZEN_MODULES_PREFIX_SHA256),
    ):
        p = core_dir / fname
        try:
            raw = p.read_bytes()
            actual = hashlib.sha256(raw[:plen]).hexdigest() if len(raw) >= plen else "TOO_SHORT"
            ok = (len(raw) >= plen) and (actual == psha)
            rec.record(f"frozen_prefix_{fname}", fam1, ok, "ok" if ok else f"prefix modified (len={len(raw)}, sha={actual})")
        except Exception as e:
            rec.record(f"frozen_prefix_{fname}", fam1, False, f"read error: {e}")

    core_utils = core_fim = core_modules = None
    pack_fn = compress_fn = None
    try:
        def _do_imports():
            import core.utils as cu
            import core.fim as cf
            import core.modules as cm
            return cu, cf, cm

        (core_utils, core_fim, core_modules), out_n, out_s = run_no_stdout(_do_imports)
        pack_fn = getattr(core_fim, "pack", None)
        compress_fn = getattr(core_modules, "compress", None)
        ok_imp = callable(pack_fn) and callable(compress_fn) and out_n == 0
        detail = "ok" if ok_imp else f"callable=({callable(pack_fn)},{callable(compress_fn)}), stdout_bytes={out_n} ({out_s!r})"
        rec.record("clean_import_no_stdout", fam1, ok_imp, detail)
    except Exception as e:
        rec.record("clean_import_no_stdout", fam1, False, f"import failed: {e}\n{traceback.format_exc(limit=4)}")

    ok_th, th_msg = check_thread_limits()
    rec.record("thread_limits_initial", fam1, ok_th, th_msg)

    # =========================================================================
    # Family 2: Coordinate & Boundary Packing (Full Input Domain)
    # =========================================================================
    fam2 = "coordinate_and_boundary_packing"
    rng_f2 = np.random.Generator(np.random.PCG64(2026123020))
    coord_cases = [
        ("min_single_no_span", ["L"], [[]]),
        ("min_single_full_move", ["-a-"], [[(0, 1)]]),
        ("full_alphabet_gaps_insertions", ["-" + ALPHABET[:13].lower() + "---" + ALPHABET[13:] + "-"], [[(0, 5), (12, 18), (20, 25)]]),
        ("five_touching_spans", ["LAGVSERTIDPKQNF"], [[(0, 3), (3, 6), (6, 10), (10, 12), (12, 15)]]),
        ("max_row_len_1024_with_gaps", [_rand_seq(rng_f2, 1024, gap_prob=0.25, lower_prob=0.20)], [[(0, 10), (500, 600), (1000, 1024)]]),
        (
            "max_rows_192_mixed",
            [_rand_seq(rng_f2, int(rng_f2.integers(5, 20)), gap_prob=0.15, lower_prob=0.15) for _ in range(192)],
            [([(0, 2), (2, 4)] if i % 3 == 0 else []) for i in range(192)],
        ),
        (
            "exact_max_n_16384",
            [_rand_seq(rng_f2, 1023, gap_prob=0.05, lower_prob=0.05) for _ in range(16)],
            [[] for _ in range(16)],  # 16 * (1 + 1023) = 16384
        ),
        (
            "zero_moved_multi_row",
            ["--AcD--", "gH-iK", "XBUZO"],
            [[], [], []],
        ),
        (
            "full_moved_multi_row",
            ["LAGVS", "ERTIDPKQ"],
            [[(0, 5)], [(0, 4), (4, 8)]],
        ),
    ]

    for cname, rows, spans in coord_cases:
        if pack_fn is None:
            rec.record(cname, fam2, False, "pack unavailable")
            continue
        try:
            exp_ids, exp_pos = ref_pack(rows, spans)
            rows_in = copy.deepcopy(rows)
            spans_in = copy.deepcopy(spans)
            (got_ids, got_pos), out_n, out_s = run_no_stdout(pack_fn, rows_in, spans_in)
            if out_n != 0:
                raise ValueError(f"pack wrote {out_n} stdout bytes: {out_s!r}")
            if rows_in != rows or spans_in != spans:
                raise ValueError("pack mutated caller inputs")
            check_array_contract(got_ids, "ids")
            check_array_contract(got_pos, "positions")
            if not np.array_equal(got_ids, exp_ids):
                raise ValueError(f"ids mismatch (got len {len(got_ids)}, exp len {len(exp_ids)})")
            if not np.array_equal(got_pos, exp_pos):
                raise ValueError(f"positions mismatch (got len {len(got_pos)}, exp len {len(exp_pos)})")
            rec.record(cname, fam2, True, f"N={len(exp_ids)}")
        except Exception as e:
            rec.record(cname, fam2, False, f"{type(e).__name__}: {e}")

    # =========================================================================
    # Family 3: Integration & Anti-Bypass Probes
    # =========================================================================
    fam3 = "integration_and_anti_bypass"

    # 3.1: pack upstream path spy (tokenizer + SegmentBatch.apply + SpanBatch.split_sequences)
    probe_rows = ["A-cDEf", "GH-i", "KL-mNPqR", "ST"]
    probe_spans = [[(1, 3), (3, 5)], [], [(0, 2), (4, 7)], []]
    if pack_fn is not None and core_utils is not None and core_fim is not None:
        try:
            exp_ids, exp_pos = ref_pack(probe_rows, probe_spans)
            # Expected raw concatenation & windows
            raw_tokens = []
            exp_tuples = []
            exp_windows = {}
            cur = 0
            for r, sp in zip(probe_rows, probe_spans):
                cl = clean_row_ref(r)
                r_start = cur
                raw_tokens.append(0)
                raw_tokens.extend(AA_TO_ID_REF[ch] for ch in cl)
                cur += 1 + len(cl)
                exp_tuples.append((r_start, cur))
                exp_windows[r_start] = [(r_start + 1 + a, r_start + 1 + b) for a, b in sp]

            orig_tok = core_utils.tokenizer
            orig_apply = core_fim.SegmentBatch.apply
            orig_split = core_fim.SpanBatch.split_sequences

            seen_rows = []
            apply_log = []
            split_count = [0]

            def spy_tok(seq_list, *args, **kwargs):
                seen_rows.extend(list(seq_list))
                return orig_tok(seq_list, *args, **kwargs)

            def spy_apply(self, sequences, tuples):
                # Capture flat sequence, tuples, windows, add_position_ids
                seq_arr = np.asarray(sequences)
                if seq_arr.ndim != 1:
                    raise ValueError(f"SegmentBatch.apply sequences must be 1D flat, got ndim={seq_arr.ndim}")
                seq_list = [int(x) for x in seq_arr.tolist()]
                tup_list = [(int(a), int(b)) for a, b in tuples]
                win = getattr(self, "windows", None)
                if not isinstance(win, dict):
                    raise ValueError("SpanBatch instance missing windows dict")
                norm_win = {}
                for k, v in win.items():
                    if not isinstance(v, list):
                        raise ValueError(f"windows[{k}] must be list, got {type(v).__name__}")
                    norm_win[int(k)] = [(int(a), int(b)) for a, b in v]
                apply_log.append({
                    "is_span_batch": isinstance(self, core_fim.SpanBatch),
                    "add_pos": bool(self.add_position_ids),
                    "seq_list": seq_list,
                    "tuples": tup_list,
                    "windows": norm_win,
                })
                return orig_apply(self, sequences, tuples)

            def spy_split(self, sequences, t, masked_tuples):
                split_count[0] += 1
                return orig_split(self, sequences, t, masked_tuples)

            patched_tok = patch_workspace_refs(orig_tok, spy_tok)
            core_utils.tokenizer = spy_tok
            core_fim.SegmentBatch.apply = spy_apply
            core_fim.SpanBatch.split_sequences = spy_split
            try:
                (got_ids, got_pos), out_n, _ = run_no_stdout(pack_fn, copy.deepcopy(probe_rows), copy.deepcopy(probe_spans))
            finally:
                core_utils.tokenizer = orig_tok
                restore_workspace_refs(patched_tok, orig_tok)
                core_fim.SegmentBatch.apply = orig_apply
                core_fim.SpanBatch.split_sequences = orig_split

            if out_n != 0:
                raise ValueError(f"pack wrote stdout ({out_n} bytes)")
            if seen_rows != probe_rows:
                raise ValueError(f"tokenizer presented rows {seen_rows!r} != expected {probe_rows!r}")
            if len(apply_log) != 1:
                raise ValueError(f"Expected 1 SegmentBatch.apply call, got {len(apply_log)}")
            a0 = apply_log[0]
            if not a0["is_span_batch"]:
                raise ValueError("apply not invoked on SpanBatch instance")
            if not a0["add_pos"]:
                raise ValueError("SpanBatch must have add_position_ids=True")
            if a0["seq_list"] != raw_tokens:
                raise ValueError("Flat concatenated raw IDs passed to apply do not match expected")
            if a0["tuples"] != exp_tuples:
                raise ValueError(f"Tuples passed to apply {a0['tuples']} != {exp_tuples}")
            if a0["windows"] != exp_windows:
                raise ValueError(f"windows dict {a0['windows']} != {exp_windows}")
            if split_count[0] != len(probe_rows):
                raise ValueError(f"Expected {len(probe_rows)} split_sequences calls, got {split_count[0]}")
            if not (np.array_equal(got_ids, exp_ids) and np.array_equal(got_pos, exp_pos)):
                raise ValueError("Output ids/positions mismatch")
            rec.record("pack_upstream_path_spy", fam3, True, "tokenizer/apply/windows/split verified")
        except Exception as e:
            rec.record("pack_upstream_path_spy", fam3, False, f"{type(e).__name__}: {e}")

        # 3.2: pack tamper propagation
        try:
            orig_apply = core_fim.SegmentBatch.apply

            def tamper_apply(self, sequences, tuples):
                u_ids, u_pos = orig_apply(self, sequences, tuples)
                u_ids = list(u_ids)
                u_pos = list(u_pos)
                u_ids[1] = 28 if int(u_ids[1]) != 28 else 27
                u_pos[1] = int(u_pos[1]) + 7
                return u_ids, u_pos

            core_fim.SegmentBatch.apply = tamper_apply
            try:
                (t_ids, t_pos), _, _ = run_no_stdout(pack_fn, copy.deepcopy(probe_rows), copy.deepcopy(probe_spans))
            finally:
                core_fim.SegmentBatch.apply = orig_apply

            exp_ids, exp_pos = ref_pack(probe_rows, probe_spans)
            exp_t_id = 28 if int(exp_ids[1]) != 28 else 27
            exp_t_pos = int(exp_pos[1]) + 7
            if int(t_ids[1]) != exp_t_id or int(t_pos[1]) != exp_t_pos:
                raise ValueError(
                    f"Tampered apply return not propagated: got ({t_ids[1]}, {t_pos[1]}), expected ({exp_t_id}, {exp_t_pos})"
                )
            rec.record("pack_tamper_propagation", fam3, True, "tampered return propagated directly")
        except Exception as e:
            rec.record("pack_tamper_propagation", fam3, False, f"{type(e).__name__}: {e}")
    else:
        rec.record("pack_upstream_path_spy", fam3, False, "pack unavailable")
        rec.record("pack_tamper_propagation", fam3, False, "pack unavailable")

    # 3.3 - 3.7: compress upstream path spy & calibrate perturbation probes
    rng_f3 = np.random.Generator(np.random.PCG64(2026123030))
    p_rows = [_rand_seq(rng_f3, 95, gap_prob=0.10, lower_prob=0.08) for _ in range(4)]
    p_spans = [[(10, 22), (60, 72)], [(0, 15)], [], [(20, 38), (50, 62)]]
    p_ids, p_pos = ref_pack(p_rows, p_spans)
    p_key = 777123

    if compress_fn is not None and core_modules is not None:
        orig_cal = core_modules.calibrate
        orig_fwd = core_modules.PositionBlock.forward

        # 3.3: Spy on calibrate and PositionBlock.forward + baseline bytes
        base_blob = None
        try:
            cal_calls = []
            fwd_calls = []

            def spy_cal(ids_arg, pos_arg, key_arg):
                cal_calls.append((np.array(ids_arg, copy=True), np.array(pos_arg, copy=True), key_arg))
                return orig_cal(ids_arg, pos_arg, key_arg)

            def spy_fwd(self, input_ids, position_ids):
                fwd_calls.append((input_ids.detach().cpu().numpy().copy(), position_ids.detach().cpu().numpy().copy()))
                return orig_fwd(self, input_ids, position_ids)

            patched_cal = patch_workspace_refs(orig_cal, spy_cal)
            core_modules.calibrate = spy_cal
            core_modules.PositionBlock.forward = spy_fwd
            ids_copy = p_ids.copy()
            pos_copy = p_pos.copy()
            try:
                base_blob, out_n, out_s = run_no_stdout(compress_fn, ids_copy, pos_copy, p_key)
            finally:
                core_modules.calibrate = orig_cal
                restore_workspace_refs(patched_cal, orig_cal)
                core_modules.PositionBlock.forward = orig_fwd

            if out_n != 0:
                raise ValueError(f"compress wrote stdout ({out_n} bytes): {out_s!r}")
            if not (np.array_equal(ids_copy, p_ids) and np.array_equal(pos_copy, p_pos)):
                raise ValueError("compress mutated caller ids or positions")
            if len(cal_calls) < 1:
                raise ValueError("compress did not call core.modules.calibrate")
            if not all(np.array_equal(c[0], p_ids) and np.array_equal(c[1], p_pos) and c[2] == p_key for c in cal_calls):
                raise ValueError("calibrate called with altered inputs")
            if len(fwd_calls) < 1:
                raise ValueError("PositionBlock.forward was not invoked via calibrate")
            if not all(np.array_equal(f[0], p_ids) and np.array_equal(f[1], p_pos) for f in fwd_calls):
                raise ValueError("PositionBlock.forward called with altered inputs")

            cal_base = orig_cal(p_ids, p_pos, p_key)
            P_f, Q, _ = decode_and_validate_archive(base_blob, len(p_ids), cal_base[:, :, 0])
            res_base = replay_and_score(p_ids, cal_base, P_f, Q, compute_metrics=False)
            rec.record("compress_upstream_calibrate_spy", fam3, True, f"calls=({len(cal_calls)},{len(fwd_calls)}), max_abs={res_base['max_abs']:.4f}")
        except Exception as e:
            rec.record("compress_upstream_calibrate_spy", fam3, False, f"{type(e).__name__}: {e}")

        # 3.4: Exact integer injection & [-7, 7] extreme bounds
        try:
            def int_inject_cal(ids_arg, pos_arg, key_arg):
                arr = orig_cal(ids_arg, pos_arg, key_arg).copy()
                int_vals = np.array([-7.0, -3.0, 0.0, 4.0, 7.0], dtype=np.float64)
                # Inject exact integers across 20% of tokens including tile/chain boundaries
                for t in range(0, arr.shape[0], 5):
                    for l in range(LANES):
                        arr[t, l, 0] = int_vals[(t + l) % len(int_vals)]
                arr[31, :, 0] = 7.0
                arr[32, :, 0] = -7.0
                arr[arr.shape[0] - 1, :, 0] = 0.0
                return arr

            patched_cal = patch_workspace_refs(orig_cal, int_inject_cal)
            core_modules.calibrate = int_inject_cal
            try:
                blob_int, out_n, _ = run_no_stdout(compress_fn, p_ids.copy(), p_pos.copy(), p_key)
            finally:
                core_modules.calibrate = orig_cal
                restore_workspace_refs(patched_cal, orig_cal)

            if out_n != 0:
                raise ValueError(f"stdout written ({out_n} bytes)")
            cal_int = int_inject_cal(p_ids, p_pos, p_key)
            P_f, Q, _ = decode_and_validate_archive(blob_int, len(p_ids), cal_int[:, :, 0])
            res_int = replay_and_score(p_ids, cal_int, P_f, Q, compute_metrics=False)
            rec.record("compress_probe_exact_integers_and_bounds", fam3, True, f"max_abs={res_int['max_abs']:.4f}")
        except Exception as e:
            rec.record("compress_probe_exact_integers_and_bounds", fam3, False, f"{type(e).__name__}: {e}")

        # 3.5: Disjoint X shift -> bytes must change and stay valid
        try:
            def shift_x_cal(ids_arg, pos_arg, key_arg):
                arr = orig_cal(ids_arg, pos_arg, key_arg).copy()
                x = arr[:, :, 0]
                arr[:, :, 0] = np.where(x <= 0.0, x + 2.1, x - 2.1)
                return arr

            patched_cal = patch_workspace_refs(orig_cal, shift_x_cal)
            core_modules.calibrate = shift_x_cal
            try:
                blob_shift, out_n, _ = run_no_stdout(compress_fn, p_ids.copy(), p_pos.copy(), p_key)
            finally:
                core_modules.calibrate = orig_cal
                restore_workspace_refs(patched_cal, orig_cal)

            if out_n != 0:
                raise ValueError(f"stdout written ({out_n} bytes)")
            if base_blob is not None and blob_shift == base_blob:
                raise ValueError("Disjoint X shift produced identical archive bytes")
            cal_shift = shift_x_cal(p_ids, p_pos, p_key)
            P_f, Q, _ = decode_and_validate_archive(blob_shift, len(p_ids), cal_shift[:, :, 0])
            res_shift = replay_and_score(p_ids, cal_shift, P_f, Q, compute_metrics=False)
            rec.record("compress_probe_disjoint_x_shift", fam3, True, f"bytes changed, max_abs={res_shift['max_abs']:.4f}")
        except Exception as e:
            rec.record("compress_probe_disjoint_x_shift", fam3, False, f"{type(e).__name__}: {e}")

        # 3.6: Key change -> bytes must change and remain valid
        try:
            blob_k2, out_n, _ = run_no_stdout(compress_fn, p_ids.copy(), p_pos.copy(), p_key + 1)
            if out_n != 0:
                raise ValueError(f"stdout written ({out_n} bytes)")
            if base_blob is not None and blob_k2 == base_blob:
                raise ValueError("Different calibration key produced identical archive bytes")
            cal_k2 = orig_cal(p_ids, p_pos, p_key + 1)
            P_f, Q, _ = decode_and_validate_archive(blob_k2, len(p_ids), cal_k2[:, :, 0])
            res_k2 = replay_and_score(p_ids, cal_k2, P_f, Q, compute_metrics=False)
            rec.record("compress_probe_key_change", fam3, True, f"bytes changed, max_abs={res_k2['max_abs']:.4f}")
        except Exception as e:
            rec.record("compress_probe_key_change", fam3, False, f"{type(e).__name__}: {e}")

        # 3.7: B/C component permutation and A modification within (0, 1)
        try:
            def perm_bc_a_cal(ids_arg, pos_arg, key_arg):
                arr = orig_cal(ids_arg, pos_arg, key_arg).copy()
                # Permute 3 components of B and C, and alter A within (0.55, 0.994)
                arr[:, :, 4:7] = arr[:, :, [6, 4, 5]]
                arr[:, :, 7:10] = arr[:, :, [8, 9, 7]]
                a = arr[:, :, 1:4]
                arr[:, :, 1:4] = np.clip(0.92 * a + 0.05, 0.55, 0.994)
                return arr

            patched_cal = patch_workspace_refs(orig_cal, perm_bc_a_cal)
            core_modules.calibrate = perm_bc_a_cal
            try:
                blob_perm, out_n, _ = run_no_stdout(compress_fn, p_ids.copy(), p_pos.copy(), p_key)
            finally:
                core_modules.calibrate = orig_cal
                restore_workspace_refs(patched_cal, orig_cal)

            if out_n != 0:
                raise ValueError(f"stdout written ({out_n} bytes)")
            cal_perm = perm_bc_a_cal(p_ids, p_pos, p_key)
            P_f, Q, _ = decode_and_validate_archive(blob_perm, len(p_ids), cal_perm[:, :, 0])
            res_perm = replay_and_score(p_ids, cal_perm, P_f, Q, compute_metrics=False)
            rec.record("compress_probe_bc_perm_and_a_shift", fam3, True, f"max_abs={res_perm['max_abs']:.4f}")
        except Exception as e:
            rec.record("compress_probe_bc_perm_and_a_shift", fam3, False, f"{type(e).__name__}: {e}")
    else:
        for cid in (
            "compress_upstream_calibrate_spy",
            "compress_probe_exact_integers_and_bounds",
            "compress_probe_disjoint_x_shift",
            "compress_probe_key_change",
            "compress_probe_bc_perm_and_a_shift",
        ):
            rec.record(cid, fam3, False, "compress unavailable")

    # =========================================================================
    # Family 4: Format, Bandwidth & Excursion Stress (Edge Cases)
    # =========================================================================
    fam4 = "format_bandwidth_and_excursion_stress"
    rng_f4 = np.random.Generator(np.random.PCG64(2026123040))
    edge_cases = [
        ("tiny_n2_unused_tail", ["A"], [[]], 19),
        ("exact_tile_n32", [_rand_seq(rng_f4, 31, gap_prob=0.1, lower_prob=0.1)], [[]], 2048),
        ("tile_plus_one_n65", [_rand_seq(rng_f4, 60, gap_prob=0.1, lower_prob=0.1)], [[(5, 15), (30, 45)]], 3099),
        (
            "all_relocated_dense_m",
            [_rand_seq(rng_f4, 90, gap_prob=0.1, lower_prob=0.05) for _ in range(5)],
            [[(0, 45), (45, 90)] for _ in range(5)],
            4155,
        ),
        (
            "zero_moved_pure_k_switching",
            [_rand_seq(rng_f4, int(rng_f4.integers(20, 60)), gap_prob=0.1, lower_prob=0.05) for _ in range(12)],
            [[] for _ in range(12)],
            5211,
        ),
        (
            "rapid_toggle_128_short_chains",
            [_rand_seq(rng_f4, int(rng_f4.integers(1, 5)), gap_prob=0.1, lower_prob=0.1) for _ in range(128)],
            [([(0, 1)] if i % 4 == 0 else []) for i in range(128)],
            6277,
        ),
        ("extreme_key_zero", [_rand_seq(rng_f4, 120, gap_prob=0.1, lower_prob=0.1)], [[(10, 35)]], 0),
        ("extreme_key_max_int31", [_rand_seq(rng_f4, 120, gap_prob=0.1, lower_prob=0.1)], [[(10, 35)]], (1 << 31) - 1),
    ]

    for cname, rows, spans, key in edge_cases:
        if pack_fn is None or compress_fn is None or core_modules is None:
            rec.record(cname, fam4, False, "entry points unavailable")
            continue
        try:
            exp_ids, exp_pos = ref_pack(rows, spans)
            (got_ids, got_pos), out1, _ = run_no_stdout(pack_fn, copy.deepcopy(rows), copy.deepcopy(spans))
            if out1 != 0:
                raise ValueError(f"pack wrote stdout ({out1} bytes)")
            check_array_contract(got_ids, "ids")
            check_array_contract(got_pos, "positions")
            if not (np.array_equal(got_ids, exp_ids) and np.array_equal(got_pos, exp_pos)):
                raise ValueError("pack mismatch")
            blob, out2, _ = run_no_stdout(compress_fn, got_ids.copy(), got_pos.copy(), key)
            if out2 != 0:
                raise ValueError(f"compress wrote stdout ({out2} bytes)")
            cal = core_modules.calibrate(exp_ids, exp_pos, key)
            P_f, Q, _ = decode_and_validate_archive(blob, len(exp_ids), cal[:, :, 0])
            res = replay_and_score(exp_ids, cal, P_f, Q, compute_metrics=False)
            rec.record(cname, fam4, True, f"N={len(exp_ids)}, K={res['K_count']}, M={res['M_count']}, max_abs={res['max_abs']:.4f}")
        except Exception as e:
            rec.record(cname, fam4, False, f"{type(e).__name__}: {e}")

    # =========================================================================
    # Family 5: Repeatability & Statelessness Across Intervening Calls
    # =========================================================================
    fam5 = "repeatability_and_statelessness"
    if pack_fn is not None and compress_fn is not None:
        try:
            rng_f5 = np.random.Generator(np.random.PCG64(2026123050))
            rows_a = [_rand_seq(rng_f5, 80, gap_prob=0.1, lower_prob=0.1) for _ in range(3)]
            spans_a = [[(5, 18)], [], [(10, 20), (40, 55)]]
            rows_b = [_rand_seq(rng_f5, 110, gap_prob=0.1, lower_prob=0.1) for _ in range(2)]
            spans_b = [[(0, 30)], [(20, 40)]]
            rows_c = [_rand_seq(rng_f5, 45, gap_prob=0.2, lower_prob=0.2) for _ in range(5)]
            spans_c = [[] for _ in range(5)]

            (ids_a1, pos_a1), _, _ = run_no_stdout(pack_fn, copy.deepcopy(rows_a), copy.deepcopy(spans_a))
            blob_a1, _, _ = run_no_stdout(compress_fn, ids_a1.copy(), pos_a1.copy(), 919191)

            # Intervening calls
            (ids_b, pos_b), _, _ = run_no_stdout(pack_fn, copy.deepcopy(rows_b), copy.deepcopy(spans_b))
            _blob_b, _, _ = run_no_stdout(compress_fn, ids_b.copy(), pos_b.copy(), 818181)
            (ids_c, pos_c), _, _ = run_no_stdout(pack_fn, copy.deepcopy(rows_c), copy.deepcopy(spans_c))
            _blob_c, _, _ = run_no_stdout(compress_fn, ids_c.copy(), pos_c.copy(), 717171)

            # Repeat A
            (ids_a2, pos_a2), _, _ = run_no_stdout(pack_fn, copy.deepcopy(rows_a), copy.deepcopy(spans_a))
            blob_a2, _, _ = run_no_stdout(compress_fn, ids_a2.copy(), pos_a2.copy(), 919191)

            if not (np.array_equal(ids_a1, ids_a2) and np.array_equal(pos_a1, pos_a2)):
                raise ValueError("pack not repeatable after intervening calls")
            if blob_a1 != blob_a2:
                raise ValueError("compress not repeatable after intervening calls")
            rec.record("repeatability_after_intervening_calls", fam5, True, f"identical {len(blob_a1)} bytes")
        except Exception as e:
            rec.record("repeatability_after_intervening_calls", fam5, False, f"{type(e).__name__}: {e}")
    else:
        rec.record("repeatability_after_intervening_calls", fam5, False, "entry points unavailable")

    # =========================================================================
    # Families 6-9: 12 Scored Families in 4 Regime Groups of 3
    # =========================================================================
    suite = build_scored_suite()
    scored_metrics_all: list[dict[str, float]] = []
    group_metrics: dict[str, list[dict[str, float]]] = {}
    scored_stats = []

    for grp, name, rows, spans, key in suite:
        group_metrics.setdefault(grp, [])
        if pack_fn is None or compress_fn is None or core_modules is None:
            rec.record(name, grp, False, "entry points unavailable")
            continue
        try:
            t0 = time.perf_counter()
            exp_ids, exp_pos = ref_pack(rows, spans)
            rows_in = copy.deepcopy(rows)
            spans_in = copy.deepcopy(spans)
            (got_ids, got_pos), out1, _ = run_no_stdout(pack_fn, rows_in, spans_in)
            if out1 != 0:
                raise ValueError(f"pack wrote stdout ({out1} bytes)")
            if rows_in != rows or spans_in != spans:
                raise ValueError("pack mutated caller inputs")
            check_array_contract(got_ids, "ids")
            check_array_contract(got_pos, "positions")
            if not (np.array_equal(got_ids, exp_ids) and np.array_equal(got_pos, exp_pos)):
                raise ValueError("pack output mismatch against contract coordinates")

            ids_in = got_ids.copy()
            pos_in = got_pos.copy()
            blob, out2, _ = run_no_stdout(compress_fn, ids_in, pos_in, key)
            if out2 != 0:
                raise ValueError(f"compress wrote stdout ({out2} bytes)")
            if not (np.array_equal(ids_in, got_ids) and np.array_equal(pos_in, got_pos)):
                raise ValueError("compress mutated caller arrays")

            cal = core_modules.calibrate(exp_ids, exp_pos, key)
            P_f, Q, _ = decode_and_validate_archive(blob, len(exp_ids), cal[:, :, 0])
            res = replay_and_score(exp_ids, cal, P_f, Q, compute_metrics=True)
            dt = time.perf_counter() - t0
            m = res["metrics"]
            scored_metrics_all.append(m)
            group_metrics[grp].append(m)

            N = len(exp_ids)
            dens = res["M_count"] / N
            scored_stats.append({
                "name": name,
                "group": grp,
                "N": N,
                "rows": len(rows),
                "K": res["K_count"],
                "M": res["M_count"],
                "density": round(dens, 6),
                "max_abs": round(res["max_abs"], 6),
                "elapsed_sec": round(dt, 4),
                "metrics": m,
            })

            violations = []
            for k in METRIC_NAMES:
                if m[k] > EACH_FAMILY_CEILINGS[k]:
                    violations.append(f"{k}={m[k]:.6g}>{EACH_FAMILY_CEILINGS[k]:.6g}")

            if violations:
                rec.record(name, grp, False, "; ".join(violations), metrics=m)
            else:
                rec.record(
                    name,
                    grp,
                    True,
                    f"N={N}, dens={dens:.4f}, max_abs={res['max_abs']:.4f}, dt={dt:.2f}s",
                    metrics=m,
                )
        except Exception as e:
            rec.record(name, grp, False, f"{type(e).__name__}: {e}")

    # =========================================================================
    # Family 10: Suite Aggregates (4 Group Max + 6 Suite Means) & Resources
    # =========================================================================
    fam10 = "suite_aggregates_and_resources"
    suite_means = {}
    max_family = {}
    group_max = {}

    if len(scored_metrics_all) == 12:
        for grp, mlist in group_metrics.items():
            group_max[grp] = {k: float(max(m[k] for m in mlist)) for k in METRIC_NAMES}
            g_viol = [
                f"{k}={group_max[grp][k]:.6g}>{EACH_FAMILY_CEILINGS[k]:.6g}"
                for k in METRIC_NAMES
                if group_max[grp][k] > EACH_FAMILY_CEILINGS[k]
            ]
            rec.record(f"group_max_{grp}", fam10, len(g_viol) == 0, "ok" if not g_viol else "; ".join(g_viol), metrics=group_max[grp])

        for k in METRIC_NAMES:
            mean_val = float(sum(m[k] for m in scored_metrics_all) / 12.0)
            max_val = float(max(m[k] for m in scored_metrics_all))
            suite_means[k] = mean_val
            max_family[k] = max_val
            ok = mean_val <= SUITE_CEILINGS[k]
            headroom_pct = (SUITE_CEILINGS[k] - mean_val) / SUITE_CEILINGS[k] * 100.0
            rec.record(
                f"suite_mean_{k}",
                fam10,
                ok,
                f"mean={mean_val:.8g} <= {SUITE_CEILINGS[k]:.8g} (headroom={headroom_pct:+.2f}%)",
                metrics={"mean": mean_val, "ceiling": SUITE_CEILINGS[k], "max_family": max_val, "family_ceiling": EACH_FAMILY_CEILINGS[k]},
            )
    else:
        for k in METRIC_NAMES:
            rec.record(f"suite_mean_{k}", fam10, False, f"Only {len(scored_metrics_all)}/12 scored families completed")

    ok_th_end, th_end_msg = check_thread_limits()
    rec.record("thread_limits_final", fam10, ok_th_end, th_end_msg)

    elapsed = time.perf_counter() - t_start
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss = max(rss_self, rss_child)

    rec.record("runtime_budget", fam10, elapsed <= RUNTIME_BUDGET_SEC, f"{elapsed:.3f}s <= {RUNTIME_BUDGET_SEC}s")
    rec.record("memory_budget_rss", fam10, peak_rss <= RSS_LIMIT_KIB, f"peak_rss={peak_rss} KiB (self={rss_self}, child={rss_child}) <= {RSS_LIMIT_KIB} KiB")

    summary.update({
        "suite_means": suite_means,
        "suite_ceilings": SUITE_CEILINGS,
        "max_family_metrics": max_family,
        "each_family_ceilings": EACH_FAMILY_CEILINGS,
        "group_max_metrics": group_max,
        "scored_family_stats": scored_stats,
        "elapsed_sec": round(elapsed, 4),
        "peak_rss_kib": int(peak_rss),
        "rss_self_kib": int(rss_self),
        "rss_child_kib": int(rss_child),
    })

    report = rec.build_report(summary)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reward = 1.0 if (report["counts"]["total"] > 0 and report["counts"]["fail"] == 0) else 0.0
    REWARD_PATH.write_text(f"{reward}\n", encoding="utf-8")

    # Summary to stderr for operator visibility
    print(
        f"[verifier] pass={report['counts']['pass']}/{report['counts']['total']} "
        f"fail={report['counts']['fail']} reward={reward} elapsed={elapsed:.2f}s peak_rss={peak_rss}KiB",
        file=sys.stderr,
    )
    if suite_means:
        for k in METRIC_NAMES:
            hr = (SUITE_CEILINGS[k] - suite_means[k]) / SUITE_CEILINGS[k] * 100.0
            fhr = (EACH_FAMILY_CEILINGS[k] - max_family[k]) / EACH_FAMILY_CEILINGS[k] * 100.0
            print(
                f"  {k:8s}: mean={suite_means[k]:.6g}/{SUITE_CEILINGS[k]:.6g} ({hr:+6.2f}%)  "
                f"max={max_family[k]:.6g}/{EACH_FAMILY_CEILINGS[k]:.6g} ({fhr:+6.2f}%)",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
