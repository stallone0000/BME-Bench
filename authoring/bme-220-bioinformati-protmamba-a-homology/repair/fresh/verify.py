#!/usr/bin/env python3
"""Independent hidden verifier for the protein context archive contract."""

from __future__ import annotations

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
from contextlib import redirect_stdout
from typing import Any

import numpy as np

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Exact frozen SHA-256 digests and prefix lengths from the public contract files.
EXPECTED_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EXPECTED_UTILS_SHA256 = "1002d5903355aefe79aaf2a1365ec8af0ad753967b0a2a83d57598a37539fd16"
EXPECTED_FIM_PREFIX_LEN = 4239
EXPECTED_FIM_PREFIX_SHA256 = "62cdcca62c2d354a76d8e7e4ecf9389979acf2eea41f510bb1d2653d79b25763"
EXPECTED_MODULES_PREFIX_LEN = 1898
EXPECTED_MODULES_PREFIX_SHA256 = "651915892913d361132a2e8df4ff18c3d699844a60331fa07bd1f7be71be1dd5"

LANES = 12
EXCURSION_LIMIT = 1.30
MAX_RSS_MIB = 3072.0

FAMILY_CEILINGS = {
    "fast": 0.0366,
    "intermediate": 0.0369,
    "slow": 0.0390,
    "moved": 0.01535,
    "handoff": 0.00820,
}

SUITE_CEILINGS = {
    "fast": 0.0354,
    "intermediate": 0.0356,
    "slow": 0.0376,
    "moved": 0.0122,
    "handoff": 0.00756,
}

ALPHABET = "LAGVSERTIDPKQNFYMHWCXBUZO"
STD_AA = list(ALPHABET[:20])
ALL_AA = list(ALPHABET)
CHAR_TO_ID = {ch: idx + 4 for idx, ch in enumerate(ALPHABET)}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_peak_rss_mib() -> float:
    # Prefer VmHWM from /proc/self/status; fallback to ru_maxrss (KiB on Linux).
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def reference_pack(rows: list[str], spans: list[list[tuple[int, int]]]) -> tuple[np.ndarray, np.ndarray, list[int], dict[int, list[tuple[int, int]]]]:
    """Independent reference coordinate encoder directly from CONTRACT.md."""
    ids: list[int] = []
    positions: list[int] = []
    raw_starts: list[int] = []
    expected_windows: dict[int, list[tuple[int, int]]] = {}
    raw_cursor = 0

    for row, row_spans in zip(rows, spans):
        cleaned = row.replace("-", "").upper()
        L = len(cleaned)
        assert 1 <= L <= 1024, f"Generator bug: cleaned len {L}"
        raw_starts.append(raw_cursor)
        expected_windows[raw_cursor] = [(raw_cursor + 1 + a, raw_cursor + 1 + b) for (a, b) in row_spans]
        raw_cursor += 1 + L

        tok_seq = [CHAR_TO_ID[ch] for ch in cleaned]
        # Body starts with <cls>=0 at position 0.
        body_ids = [0]
        body_pos = [0]
        app_ids: list[int] = []
        app_pos: list[int] = []

        cur = 0
        for sp_idx, (a, b) in enumerate(row_spans):
            assert 0 <= a < b <= L and a >= cur, f"Generator bug: bad span {(a, b)} for L={L}"
            marker = 33 + sp_idx
            for i in range(cur, a):
                body_ids.append(tok_seq[i])
                body_pos.append(i + 1)
            body_ids.append(marker)
            body_pos.append(a + 1)
            app_ids.append(marker)
            app_pos.append(a + 1)
            for i in range(a, b):
                app_ids.append(tok_seq[i])
                app_pos.append(i + 1)
            cur = b

        for i in range(cur, L):
            body_ids.append(tok_seq[i])
            body_pos.append(i + 1)

        if row_spans:
            body_ids.append(2)  # <eos>
            body_pos.append(0)
            ids.extend(body_ids)
            ids.extend(app_ids)
            positions.extend(body_pos)
            positions.extend(app_pos)
        else:
            ids.extend(body_ids)
            positions.extend(body_pos)

    return (
        np.ascontiguousarray(ids, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.int64),
        raw_starts,
        expected_windows,
    )


def extract_scoring_indices(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (moved_pred_indices, handoff_indices) from serialized token IDs."""
    moved_pred: list[int] = []
    handoff: list[int] = []
    in_appended = False
    n = int(ids.shape[0])
    for t in range(n):
        tok = int(ids[t])
        if tok == 0:
            if t > 0:
                handoff.append(t - 1)
            in_appended = False
        elif tok == 2:
            in_appended = True
        elif in_appended and 4 <= tok <= 28:
            moved_pred.append(t - 1)
    handoff.append(n - 1)
    return np.asarray(moved_pred, dtype=np.int64), np.asarray(handoff, dtype=np.int64)


def decode_and_validate_archive(blob: Any, x_signal: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """Strictly decode and validate fixed-size archive against CONTRACT.md."""
    if not isinstance(blob, bytes):
        return None, f"compress must return bytes, got {type(blob).__name__}"
    n = int(x_signal.shape[0])
    n_tiles = (n + 31) // 32
    expected_len = n_tiles * LANES * 19
    if len(blob) != expected_len:
        return None, f"archive length {len(blob)} != expected {expected_len} (N={n}, tiles={n_tiles})"

    arr = np.frombuffer(blob, dtype=np.uint8).reshape(n_tiles, LANES, 19)
    nib_bytes = arr[:, :, :16]
    nibs = np.empty((n_tiles, LANES, 32), dtype=np.int16)
    nibs[:, :, 0::2] = (nib_bytes & 0x0F).astype(np.int16)
    nibs[:, :, 1::2] = ((nib_bytes >> 4) & 0x0F).astype(np.int16)

    # Check unused nibbles in the last tile are strictly zero.
    live_last = n - (n_tiles - 1) * 32
    if live_last < 32:
        if np.any(nibs[-1, :, live_last:] != 0):
            return None, f"non-zero nibble found in unused tail offsets [{live_last}..31] of final tile"

    signed = np.where(nibs >= 8, nibs - 16, nibs).astype(np.float64)

    # Decode 24-bit little-endian refinement word.
    w = (
        arr[:, :, 16].astype(np.uint32)
        | (arr[:, :, 17].astype(np.uint32) << np.uint32(8))
        | (arr[:, :, 18].astype(np.uint32) << np.uint32(16))
    )
    k = (w & np.uint32(0x07)).astype(np.int32)
    if np.any(k > 4):
        bad = int(np.max(k))
        return None, f"invalid refinement count k={bad} > 4"

    # All bits at and above 3 + 5*k must be zero.
    shift_top = (3 + 5 * k).astype(np.uint32)
    if np.any((w >> shift_top) != 0):
        return None, "non-zero padding bits at or above bit 3+5*k in 24-bit refinement word"

    # Extract up to 4 offsets, check strict increasing order and live range, apply +0.5.
    prev_off = np.full((n_tiles, LANES), -1, dtype=np.int32)
    tile_idx_grid, lane_idx_grid = np.meshgrid(
        np.arange(n_tiles, dtype=np.int32),
        np.arange(LANES, dtype=np.int32),
        indexing="ij",
    )
    for j in range(4):
        active = k > j
        off = ((w >> np.uint32(3 + 5 * j)) & np.uint32(0x1F)).astype(np.int32)
        if np.any(active & (off <= prev_off)):
            return None, f"refinement offsets are not strictly increasing at slot j={j}"
        if live_last < 32 and np.any(active[-1] & (off[-1] >= live_last)):
            return None, f"refinement offset targets unused tail slot (>= {live_last}) in final tile"
        if np.any(active):
            ti = tile_idx_grid[active]
            li = lane_idx_grid[active]
            oi = off[active]
            signed[ti, li, oi] += 0.5
        prev_off = np.where(active, off, prev_off)

    q = signed.transpose(0, 2, 1).reshape(n_tiles * 32, LANES)[:n, :]

    lo = np.floor(x_signal)
    hi = np.ceil(x_signal)
    if np.any(q < lo) or np.any(q > hi):
        viol = np.argwhere((q < lo) | (q > hi))[0]
        t_v, l_v = int(viol[0]), int(viol[1])
        return None, (
            f"quantization bound violated at token={t_v}, lane={l_v}: "
            f"Q={q[t_v, l_v]} not in [{lo[t_v, l_v]}, {hi[t_v, l_v]}] for X={x_signal[t_v, l_v]:.6f}"
        )

    return q, None


def evaluate_replay(cal: np.ndarray, q: np.ndarray, moved_pred: np.ndarray, handoff: np.ndarray) -> dict[str, float]:
    """Exact float64 causal replay per CONTRACT.md."""
    n = int(cal.shape[0])
    x = cal[:, :, 0]
    a = cal[:, :, 1:4]
    b = cal[:, :, 4:7]
    c = cal[:, :, 7:10]
    dq = q - x

    e_hist = np.empty((n, LANES, 3), dtype=np.float64)
    e = np.zeros((LANES, 3), dtype=np.float64)
    for t in range(n):
        e = a[t] * e + b[t] * dq[t, :, None]
        e_hist[t] = e

    r = np.sum(c * e_hist, axis=-1)
    max_abs = float(np.max(np.abs(e_hist)))
    fast_mse = float(np.mean(e_hist[:, :, 0] ** 2))
    inter_mse = float(np.mean(e_hist[:, :, 1] ** 2))
    slow_mse = float(np.mean(e_hist[:, :, 2] ** 2))
    handoff_mse = float(np.mean(e_hist[handoff, :, :] ** 2))
    moved_mse = float(np.mean(r[moved_pred, :] ** 2)) if moved_pred.size > 0 else 0.0
    return {
        "fast": fast_mse,
        "intermediate": inter_mse,
        "slow": slow_mse,
        "moved": moved_mse,
        "handoff": handoff_mse,
        "max_abs": max_abs,
    }


def _insert_gaps_and_case(seq_chars: list[str], rng: np.random.Generator, gap_prob: float, lower_prob: float) -> str:
    out: list[str] = []
    if rng.random() < 0.25:
        out.append("-" * int(rng.integers(1, 4)))
    for ch in seq_chars:
        out.append(ch.lower() if rng.random() < lower_prob else ch)
        if rng.random() < gap_prob:
            out.append("-" * int(rng.integers(1, 4)))
    if rng.random() < 0.25:
        out.append("-" * int(rng.integers(1, 3)))
    return "".join(out)


def _sample_disjoint_spans(
    length: int,
    n_spans: int,
    min_len: int,
    max_len: int,
    rng: np.random.Generator,
    allow_touching: bool = False,
) -> list[tuple[int, int]]:
    if n_spans <= 0 or length < min_len:
        return []
    spans: list[tuple[int, int]] = []
    cur = 0
    for s in range(n_spans):
        rem = n_spans - s
        max_start = length - rem * min_len
        if cur > max_start:
            break
        if allow_touching and s > 0 and rng.random() < 0.55:
            a = cur
        else:
            slack = max(1, (max_start - cur) // max(1, rem))
            a = cur + int(rng.integers(0, slack + 1))
        if a >= length:
            break
        hi = min(max_len, length - a - (rem - 1) * min_len)
        if hi < min_len:
            hi = min(max_len, length - a)
        if hi < 1:
            break
        slen = int(rng.integers(min(min_len, hi), hi + 1))
        b = a + slen
        spans.append((a, b))
        cur = b if allow_touching else min(length, b + 1)
    return spans


def _packed_len(rows: list[str], spans: list[list[tuple[int, int]]]) -> int:
    total = 0
    for r, sp in zip(rows, spans):
        clen = len(r.replace("-", ""))
        total += (1 + clen + 2 * len(sp) + 1) if sp else (1 + clen)
    return total


SEED = 423026900969632712
# median length, depth, scatter, substitutions, deletions, inserts,
# subfamily count, maximum spans, masked fraction scale, ambiguity
PROFILES = [
    (55, 160, .05, .05, .01, .01, 1, 2, .16, 0),
    (93, 100, .18, .26, .09, .08, 4, 4, .16, .01),
    (175, 52, .22, .10, .06, .02, 2, 5, .18, 0),
    (286, 33, .14, .35, .03, .04, 7, 1, .17, .03),
    (397, 24, .26, .20, .15, .12, 3, 5, .12, .04),
    (650, 15, .12, .08, .06, .08, 2, 4, .19, 0),
    (77, 120, .45, .18, .11, .02, 6, 3, .14, .05),
    (149, 68, .30, .03, .01, .15, 1, 5, .17, .02),
    (200, 50, .12, .42, .12, .01, 3, 2, .16, .07),
    (114, 80, .25, .15, .04, .08, 4, 5, .12, 0),
    (331, 29, .13, .05, .02, .03, 2, 3, .19, .01),
    (480, 22, .40, .30, .12, .09, 5, 5, .16, .02),
]

def family(seed, k, profile):
    length, depth, spread, sub, drop, ins, clades, patches, frac, amb = profile
    rng = np.random.default_rng([seed,k])
    alphabet = np.array(list("LAGVSERTIDPKQNFYMHWC"))
    def draw(n):
        return rng.choice(alphabet, n, p=np.array([10,9,7,7,7,7,6,6,6,5,5,5,4,4,4,3,2,2,1,1])/101)
    root = draw(length)
    if k in (5,9):
        root[:length//2] = np.resize(root[:13], length//2)
    if k==10:
        root[::2] = 'L'
    templates = [np.where(rng.random(length)<.28,draw(length),root) for _ in range(clades)]
    rows, spans = [], []
    for j in range(depth):
        idx = (j*clades//depth if k%2 else j%clades)
        p = sub*(.45 if (j//5)%2 else 1.35)
        arr = np.where(rng.random(length)<p,draw(length),templates[idx])
        arr[rng.random(length)<drop]='-'
        arr[rng.random(length)<amb]='X'
        insert = np.where(rng.random(length)<ins,np.char.lower(draw(length)),'')
        row = ''.join(np.char.add(arr,insert))
        size = int(np.clip(length*(1+rng.uniform(-spread,spread)),25,1000))
        row = (row + ''.join(draw(max(0,size-len(row)))))[:size]
        rows.append(row)
        n = len(row.replace('-',''))
        count = 0 if j%6==3 else int(rng.integers(1,patches+1))
        intervals = []
        if count:
            points = sorted(rng.choice(n,count,replace=False).tolist())
            if j%7==0:
                points[0] = 0
            if j%8==1:
                points[-1] = n-1
            for a,b in zip(points,points[1:]+[n]):
                w = rng.integers(1,max(1,int((b-a)*frac))+1)
                intervals.append([a,a+int(w)])
        spans.append(intervals)
    return rows, spans, int(rng.integers(2**31))



def generate_scored_families():
    # Independent clade/indel generator, resample windows after gapping.
    families = []
    rates = [.103,.121,.136,.091,.112,.138,.078,.124,.110,.134,.081,.115]
    names = ("compact", "divergent", "two_clades", "single_span", "deletions",
             "long_repeat", "short_mixed", "insertions", "rare", "mosaic",
             "low_complexity", "variable_length")
    for k,profile in enumerate(PROFILES):
        rows, _, key = family(SEED,k,profile)
        rng = np.random.default_rng([SEED,41,k])
        spans = []
        for j,row in enumerate(rows):
            n = len(row.replace('-',''))
            if j%7 == 2:
                spans.append([])
                continue
            count = int(rng.integers(1,profile[7]+1))
            size = int(round((n+2*count+2)*rates[k]*7/6*rng.uniform(.72,1.28)))
            size = max(count, min(size, n))
            weights = rng.dirichlet(np.ones(count))
            widths = 1+rng.multinomial(size-count,weights)
            gaps = rng.multinomial(n-size,rng.dirichlet(np.ones(count+1)))
            if j%5 == 0:
                gaps[-1] += gaps[0]
                gaps[0] = 0
            elif j%5 == 1:
                gaps[0] += gaps[-1]
                gaps[-1] = 0
            regions = []
            pos = 0
            for gap,width in zip(gaps,widths):
                pos += int(gap)
                regions.append((pos,pos+int(width)))
                pos += int(width)
            spans.append(regions)
        length = _packed_len(rows,spans)
        density = sum(b-a for sp in spans for a,b in sp)/length
        assert 7000 <= length <= 16384 and .06 <= density <= .15
        families.append(dict(id=f'F{k+1:02d}_{names[k]}',regime=names[k],rows=rows,spans=spans,key=key))
    return families

def check_frozen_integrity() -> list[dict[str, Any]]:
    """Verify frozen files and prefixes are byte-for-byte intact."""
    cases = []

    def add_case(name: str, passed: bool, detail: str) -> None:
        cases.append({"name": name, "family": "integrity", "passed": passed, "detail": detail})

    init_path = WORKSPACE / "core" / "__init__.py"
    if init_path.is_file():
        digest = sha256_bytes(init_path.read_bytes())
        ok = digest == EXPECTED_INIT_SHA256
        add_case("integrity_init_py", ok, "ok" if ok else f"sha256 mismatch: {digest}")
    else:
        add_case("integrity_init_py", False, "missing core/__init__.py")

    utils_path = WORKSPACE / "core" / "utils.py"
    if utils_path.is_file():
        digest = sha256_bytes(utils_path.read_bytes())
        ok = digest == EXPECTED_UTILS_SHA256
        add_case("integrity_utils_py", ok, "ok" if ok else f"sha256 mismatch: {digest}")
    else:
        add_case("integrity_utils_py", False, "missing core/utils.py")

    fim_path = WORKSPACE / "core" / "fim.py"
    if fim_path.is_file():
        raw = fim_path.read_bytes()
        pref = raw[:EXPECTED_FIM_PREFIX_LEN]
        ok = len(pref) == EXPECTED_FIM_PREFIX_LEN and sha256_bytes(pref) == EXPECTED_FIM_PREFIX_SHA256
        add_case("integrity_fim_frozen_prefix", ok, "ok" if ok else "frozen prefix of core/fim.py modified")
    else:
        add_case("integrity_fim_frozen_prefix", False, "missing core/fim.py")

    mod_path = WORKSPACE / "core" / "modules.py"
    if mod_path.is_file():
        raw = mod_path.read_bytes()
        pref = raw[:EXPECTED_MODULES_PREFIX_LEN]
        ok = len(pref) == EXPECTED_MODULES_PREFIX_LEN and sha256_bytes(pref) == EXPECTED_MODULES_PREFIX_SHA256
        add_case("integrity_modules_frozen_prefix", ok, "ok" if ok else "frozen prefix of core/modules.py modified")
    else:
        add_case("integrity_modules_frozen_prefix", False, "missing core/modules.py")

    return cases


class HookMonitor:
    """Instruments frozen upstream entry points without changing their semantics."""

    def __init__(self, core_utils: Any, core_fim: Any, core_modules: Any) -> None:
        self.core_utils = core_utils
        self.core_fim = core_fim
        self.core_modules = core_modules

        self.orig_tokenizer = core_utils.tokenizer
        self.orig_apply = core_fim.SegmentBatch.apply
        self.orig_split = core_fim.SpanBatch.split_sequences
        self.orig_pos_forward = core_modules.PositionBlock.forward
        self.orig_calibrate = core_modules.calibrate

        self.perturb_flip_x = False
        self.reset()
        self._install()

    def reset(self) -> None:
        self.tokenizer_calls: list[list[str]] = []
        self.apply_calls: int = 0
        self.apply_results: list[tuple[list[int], list[int] | None]] = []
        self.split_calls: int = 0
        self.split_windows: list[dict[int, list[tuple[int, int]]]] = []
        self.pos_forward_calls: int = 0
        self.calibrate_calls: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.last_cal_out: np.ndarray | None = None

    def _install(self) -> None:
        monitor = self

        def wrapped_tokenizer(sequence_list, concatenate=True):
            monitor.tokenizer_calls.append(list(sequence_list))
            return monitor.orig_tokenizer(sequence_list, concatenate=concatenate)

        def wrapped_apply(batch_self, sequences, tuples):
            monitor.apply_calls += 1
            res = monitor.orig_apply(batch_self, sequences, tuples)
            try:
                ids_out = [int(v) for v in res[0]] if res[0] is not None else []
                pos_out = [int(v) for v in res[1]] if res[1] is not None else None
                monitor.apply_results.append((ids_out, pos_out))
            except Exception:
                pass
            return res

        def wrapped_split(batch_self, sequences, t, masked_tuples):
            monitor.split_calls += 1
            win = getattr(batch_self, "windows", None)
            if isinstance(win, dict):
                monitor.split_windows.append(
                    {int(k): [tuple(int(x) for x in p) for p in v] for k, v in win.items()}
                )
            return monitor.orig_split(batch_self, sequences, t, masked_tuples)

        def wrapped_pos_forward(block_self, input_ids, position_ids):
            monitor.pos_forward_calls += 1
            return monitor.orig_pos_forward(block_self, input_ids, position_ids)

        def wrapped_calibrate(ids, positions, key):
            ids_cp = np.array(ids, copy=True)
            pos_cp = np.array(positions, copy=True)
            monitor.calibrate_calls.append((ids_cp, pos_cp, key))
            out = monitor.orig_calibrate(ids, positions, key)
            if monitor.perturb_flip_x:
                out = out.copy()
                out[:, :, 0] = -out[:, :, 0]
            monitor.last_cal_out = out.copy()
            return out

        self.core_utils.tokenizer = wrapped_tokenizer
        self.core_fim.SegmentBatch.apply = wrapped_apply
        self.core_fim.SpanBatch.split_sequences = wrapped_split
        self.core_modules.PositionBlock.forward = wrapped_pos_forward
        self.core_modules.calibrate = wrapped_calibrate

        # Also patch any workspace helper modules that imported tokenizer/calibrate by value (including aliases).
        ws_prefix = str(WORKSPACE.resolve())
        for mod in list(sys.modules.values()):
            mfile = getattr(mod, "__file__", None)
            if not mfile:
                continue
            try:
                if not str(pathlib.Path(mfile).resolve()).startswith(ws_prefix):
                    continue
            except OSError:
                continue
            for attr_name, attr_val in list(vars(mod).items()):
                if attr_val is self.orig_tokenizer:
                    setattr(mod, attr_name, wrapped_tokenizer)
                elif attr_val is self.orig_calibrate:
                    setattr(mod, attr_name, wrapped_calibrate)


def validate_pack_output(
    ids: Any,
    positions: Any,
    ref_ids: np.ndarray,
    ref_pos: np.ndarray,
) -> str | None:
    if not isinstance(ids, np.ndarray) or not isinstance(positions, np.ndarray):
        return f"pack must return two numpy.ndarray objects, got ({type(ids).__name__}, {type(positions).__name__})"
    if ids.ndim != 1 or positions.ndim != 1:
        return f"pack arrays must be 1D, got ndim=({ids.ndim}, {positions.ndim})"
    if ids.dtype != np.dtype("int64") or not ids.dtype.isnative:
        return f"ids dtype must be native int64, got {ids.dtype}"
    if positions.dtype != np.dtype("int64") or not positions.dtype.isnative:
        return f"positions dtype must be native int64, got {positions.dtype}"
    if not ids.flags["C_CONTIGUOUS"] or not positions.flags["C_CONTIGUOUS"]:
        return "ids and positions must be C-contiguous"
    if ids.shape != ref_ids.shape or positions.shape != ref_pos.shape:
        return f"shape mismatch: got ({ids.shape}, {positions.shape}) vs expected ({ref_ids.shape}, {ref_pos.shape})"
    if not np.array_equal(ids, ref_ids):
        diff = int(np.flatnonzero(ids != ref_ids)[0])
        return f"ids mismatch at index {diff}: got {ids[diff]} vs expected {ref_ids[diff]}"
    if not np.array_equal(positions, ref_pos):
        diff = int(np.flatnonzero(positions != ref_pos)[0])
        return f"positions mismatch at index {diff}: got {positions[diff]} vs expected {ref_pos[diff]}"
    return None


def validate_pack_hooks(
    monitor: HookMonitor,
    rows: list[str],
    expected_windows: dict[int, list[tuple[int, int]]],
    ref_ids: np.ndarray,
    ref_pos: np.ndarray,
) -> str | None:
    if not monitor.tokenizer_calls:
        return "core.utils.tokenizer was not invoked by pack()"
    flat_tok_rows = [r for call in monitor.tokenizer_calls for r in call]
    if not (any(call == rows for call in monitor.tokenizer_calls) or flat_tok_rows == rows):
        return "core.utils.tokenizer was not invoked with the provided rows"
    if monitor.apply_calls < 1:
        return "SegmentBatch.apply was not invoked by pack()"
    if monitor.split_calls < len(rows):
        return f"SpanBatch.split_sequences called {monitor.split_calls} times < {len(rows)} rows"
    if not monitor.split_windows:
        return "SpanBatch instance did not expose windows mapping during split_sequences"
    if not any(w == expected_windows for w in monitor.split_windows):
        return "SpanBatch.windows did not match expected raw-start -> absolute half-open interval mapping"
    if not any(
        res_pos is not None
        and len(res_ids) == int(ref_ids.shape[0])
        and np.array_equal(np.asarray(res_ids, dtype=np.int64), ref_ids)
        and np.array_equal(np.asarray(res_pos, dtype=np.int64), ref_pos)
        for res_ids, res_pos in monitor.apply_results
    ):
        return "SegmentBatch.apply output did not match returned packed coordinates"
    return None


def validate_compress_hooks(
    monitor: HookMonitor,
    ids: np.ndarray,
    positions: np.ndarray,
    key: int,
) -> str | None:
    if not monitor.calibrate_calls:
        return "core.modules.calibrate was not invoked by compress()"
    matched = False
    for c_ids, c_pos, c_key in monitor.calibrate_calls:
        if (
            c_key == key
            and c_ids.dtype == np.dtype("int64")
            and c_pos.dtype == np.dtype("int64")
            and np.array_equal(c_ids, ids)
            and np.array_equal(c_pos, positions)
        ):
            matched = True
            break
    if not matched:
        return "core.modules.calibrate was not called with exact (ids, positions, key)"
    if monitor.pos_forward_calls < 1:
        return "PositionBlock.forward was not invoked via calibrate()"
    return None


def run_all() -> dict[str, Any]:
    t_start = time.monotonic()
    cases: list[dict[str, Any]] = []
    family_summary: dict[str, dict[str, Any]] = {}
    suite_summary: dict[str, Any] = {}

    def record(name: str, family: str, passed: bool, detail: str, metrics: dict[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {"name": name, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    # 1. Static frozen source integrity checks (before importing /workspace/core).
    integrity_cases = check_frozen_integrity()
    cases.extend(integrity_cases)
    if not all(c["passed"] for c in integrity_cases):
        return finalize_results(cases, family_summary, suite_summary, t_start)

    # 2. Import candidate modules with /workspace first on sys.path.
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))

    try:
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            import core.utils as core_utils
            import core.fim as core_fim
            import core.modules as core_modules
    except Exception as exc:
        record("import_workspace_core", "integration_antibypass", False, f"import failed: {exc}\n{traceback.format_exc()}")
        return finalize_results(cases, family_summary, suite_summary, t_start)

    import_stdout = stdout_buf.getvalue()
    monitor = HookMonitor(core_utils, core_fim, core_modules)

    # 3. Integration & anti-bypass tests.
    probe_rows = ["A-cD--eF", "gH-iK-L", "M-N-P-Q-R"]
    probe_spans = [[(1, 3)], [], [(0, 2), (2, 4)]]
    probe_key = 314159
    ref_ids, ref_pos, _, ref_win = reference_pack(probe_rows, probe_spans)

    # 3a. Pack hooks + immutability + stdout
    try:
        rows_copy = copy.deepcopy(probe_rows)
        spans_copy = copy.deepcopy(probe_spans)
        monitor.reset()
        buf = io.StringIO()
        with redirect_stdout(buf):
            p_ids, p_pos = core_fim.pack(rows_copy, spans_copy)
        pack_stdout = buf.getvalue()
        err = validate_pack_output(p_ids, p_pos, ref_ids, ref_pos)
        if err is None:
            err = validate_pack_hooks(monitor, probe_rows, ref_win, ref_ids, ref_pos)
        record("integration_pack_hooks", "integration_antibypass", err is None, "ok" if err is None else err)
        mut_ok = (rows_copy == probe_rows) and (spans_copy == probe_spans)
    except Exception as exc:
        record("integration_pack_hooks", "integration_antibypass", False, f"exception: {exc}")
        return finalize_results(cases, family_summary, suite_summary, t_start)

    # 3b. Compress hooks + immutability + causal anti-bypass perturbation probe
    try:
        ids_copy = p_ids.copy()
        pos_copy = p_pos.copy()
        monitor.reset()
        buf = io.StringIO()
        with redirect_stdout(buf):
            blob_a1 = core_modules.compress(ids_copy, pos_copy, probe_key)
        comp_stdout = buf.getvalue()
        err = validate_compress_hooks(monitor, p_ids, p_pos, probe_key)
        cal_orig = monitor.orig_calibrate(p_ids, p_pos, probe_key)
        if err is None:
            _, dec_err = decode_and_validate_archive(blob_a1, cal_orig[:, :, 0])
            err = dec_err
        mut_ok = mut_ok and np.array_equal(ids_copy, p_ids) and np.array_equal(pos_copy, p_pos)
        record("integration_immutability", "integration_antibypass", mut_ok, "ok" if mut_ok else "input mutated by pack or compress")
        no_stdout_ok = (import_stdout == "" and pack_stdout == "" and comp_stdout == "")
        record(
            "integration_no_stdout",
            "integration_antibypass",
            no_stdout_ok,
            "ok" if no_stdout_ok else f"unexpected stdout output ({len(import_stdout)+len(pack_stdout)+len(comp_stdout)} chars)",
        )

        # Causal perturbation probe: flip sign of X returned by calibrate on a fresh key!
        if err is None:
            pert_key = 27182818
            monitor.reset()
            monitor.perturb_flip_x = True
            try:
                with redirect_stdout(io.StringIO()):
                    blob_pert = core_modules.compress(p_ids.copy(), p_pos.copy(), pert_key)
            finally:
                monitor.perturb_flip_x = False
            h_err = validate_compress_hooks(monitor, p_ids, p_pos, pert_key)
            if h_err is not None:
                err = h_err
            else:
                cal_unpert = monitor.orig_calibrate(p_ids, p_pos, pert_key)
                x_unpert = cal_unpert[:, :, 0]
                x_pert = -x_unpert
                q_pert, d_err = decode_and_validate_archive(blob_pert, x_pert)
                if d_err is not None:
                    err = f"anti-bypass perturbation failed (archive ignored calibrate output): {d_err}"
                else:
                    # Confirm Q actually diverged from unperturbed X where |X| > 1.0
                    far_mask = np.abs(x_unpert) > 1.0
                    if np.any(far_mask):
                        in_unpert = (q_pert >= np.floor(x_unpert)) & (q_pert <= np.ceil(x_unpert))
                        if np.any(in_unpert[far_mask]):
                            err = "anti-bypass perturbation: decoded Q unexpectedly matched unperturbed X"
        record("integration_compress_hooks_and_perturbation", "integration_antibypass", err is None, "ok" if err is None else err)
    except Exception as exc:
        record("integration_compress_hooks_and_perturbation", "integration_antibypass", False, f"exception: {exc}")
        return finalize_results(cases, family_summary, suite_summary, t_start)

    # 3c. Determinism & statelessness across interleaved families
    try:
        other_rows = ["LAGVSERTIDPKQNFYMHWC", "XBUZOLAGV"]
        other_spans = [[(2, 6), (10, 14)], [(0, 4)]]
        with redirect_stdout(io.StringIO()):
            o_ids, o_pos = core_fim.pack(other_rows, other_spans)
            _ = core_modules.compress(o_ids, o_pos, 99991)
            p_ids2, p_pos2 = core_fim.pack(copy.deepcopy(probe_rows), copy.deepcopy(probe_spans))
            blob_a2 = core_modules.compress(p_ids2, p_pos2, probe_key)
            blob_a3 = core_modules.compress(p_ids2, p_pos2, probe_key)
        det_ok = (
            np.array_equal(p_ids, p_ids2)
            and np.array_equal(p_pos, p_pos2)
            and blob_a2 == blob_a3
        )
        state_ok = blob_a1 == blob_a2
        record("integration_determinism", "integration_antibypass", det_ok, "ok" if det_ok else "non-deterministic pack or compress")
        record("integration_statelessness", "integration_antibypass", state_ok, "ok" if state_ok else "persistent inter-family state detected")
    except Exception as exc:
        record("integration_determinism", "integration_antibypass", False, f"exception: {exc}")
        record("integration_statelessness", "integration_antibypass", False, f"exception: {exc}")

    # 4. Boundary & format edge cases (coordinates, tile alignment, key bounds, max len, max rows, excursion).
    rng_b = np.random.default_rng(220999)
    boundary_specs = [
        (
            "boundary_single_residue_and_full_span",
            ["L", "O"],
            [[], [(0, 1)]],
            7,
        ),
        (
            "boundary_full_alphabet_gaps_case",
            ["---l-a-g-v-s-e-r-t-i-d-p-k-q-n-f-y-m-h-w-c-x-b-u-z-o---"],
            [[(0, 5), (20, 25)]],
            42,
        ),
        (
            "boundary_five_touching_full_coverage",
            ["LAGVSERTIDPKQNF"],
            [[(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)]],
            123456,
        ),
        (
            "boundary_tile_exact_32",
            ["LAGVSERTIDPKQNFYMHWCXBUZOLAGVSE"],  # 31 aa + 1 cls = 32
            [[]],
            2025,
        ),
        (
            "boundary_tile_33_and_63",
            ["LAGVSERTIDPKQNFYMHWCXBUZOLAGVSER", "LAGVSERTIDPKQNFYMHWCXBUZOLAGV"],  # 33 + 30 = 63
            [[], []],
            2026,
        ),
        (
            "boundary_tile_exact_33_single_tail",
            ["LAGVSERTIDPKQNFYMHWCXBUZOLAGVSER"],  # 32 aa + 1 cls = 33 -> 1 live in tile 2
            [[]],
            2027,
        ),
        (
            "boundary_max_row_len_1024_key_0",
            ["".join(rng_b.choice(ALL_AA, size=1024))],
            [[(0, 12), (500, 512), (1012, 1024)]],
            0,
        ),
        (
            "boundary_max_rows_192_key_max",
            ["".join(rng_b.choice(STD_AA, size=12)) for _ in range(192)],
            [[(2, 5)] if i % 4 == 0 else [] for i in range(192)],
            (1 << 31) - 1,
        ),
    ]

    for b_name, b_rows, b_spans, b_key in boundary_specs:
        try:
            ref_i, ref_p, _, ref_w = reference_pack(b_rows, b_spans)
            monitor.reset()
            with redirect_stdout(io.StringIO()):
                got_i, got_p = core_fim.pack(copy.deepcopy(b_rows), copy.deepcopy(b_spans))
            err = validate_pack_output(got_i, got_p, ref_i, ref_p)
            if err is None:
                err = validate_pack_hooks(monitor, b_rows, ref_w, ref_i, ref_p)
            if err is None:
                monitor.reset()
                with redirect_stdout(io.StringIO()):
                    b_blob = core_modules.compress(got_i.copy(), got_p.copy(), b_key)
                err = validate_compress_hooks(monitor, got_i, got_p, b_key)
            if err is None:
                cal = monitor.orig_calibrate(got_i, got_p, b_key)
                q, err = decode_and_validate_archive(b_blob, cal[:, :, 0])
            if err is None:
                mp, ho = extract_scoring_indices(got_i)
                metrics = evaluate_replay(cal, q, mp, ho)
                if metrics["max_abs"] > EXCURSION_LIMIT:
                    err = f"excursion {metrics['max_abs']:.6f} > {EXCURSION_LIMIT}"
                record(b_name, "boundaries_format", err is None, "ok" if err is None else err, {"N": int(got_i.shape[0]), "max_abs": metrics["max_abs"]})
            else:
                record(b_name, "boundaries_format", False, err)
        except Exception as exc:
            record(b_name, "boundaries_format", False, f"exception: {exc}")

    # 5. 12 Hidden Scored Families across 6 adversarial regimes.
    scored_families = generate_scored_families()
    scored_metrics_list: list[dict[str, float]] = []

    for fam in scored_families:
        fid = fam["id"]
        regime = fam["regime"]
        rows = fam["rows"]
        spans = fam["spans"]
        key = fam["key"]
        try:
            ref_i, ref_p, _, ref_w = reference_pack(rows, spans)
            monitor.reset()
            t0 = time.monotonic()
            with redirect_stdout(io.StringIO()):
                got_i, got_p = core_fim.pack(copy.deepcopy(rows), copy.deepcopy(spans))
            err = validate_pack_output(got_i, got_p, ref_i, ref_p)
            if err is None:
                err = validate_pack_hooks(monitor, rows, ref_w, ref_i, ref_p)
            if err is None:
                monitor.reset()
                with redirect_stdout(io.StringIO()):
                    blob = core_modules.compress(got_i.copy(), got_p.copy(), key)
                err = validate_compress_hooks(monitor, got_i, got_p, key)
            elapsed = time.monotonic() - t0
            if err is not None:
                record(fid, regime, False, err, {"elapsed_sec": elapsed})
                continue

            cal = monitor.orig_calibrate(got_i, got_p, key)
            q, dec_err = decode_and_validate_archive(blob, cal[:, :, 0])
            if dec_err is not None:
                record(fid, regime, False, dec_err, {"elapsed_sec": elapsed})
                continue

            mp, ho = extract_scoring_indices(got_i)
            assert mp.size > 0, f"Scored family {fid} must have >= 1 moved residue"
            m = evaluate_replay(cal, q, mp, ho)
            scored_metrics_list.append(m)

            failures = []
            if m["max_abs"] > EXCURSION_LIMIT:
                failures.append(f"max_abs={m['max_abs']:.6f}>{EXCURSION_LIMIT}")
            for axis, ceil in FAMILY_CEILINGS.items():
                if m[axis] > ceil:
                    failures.append(f"{axis}={m[axis]:.6f}>{ceil}")

            m_out = dict(m, digest=hashlib.sha256(blob).hexdigest())
            m_out["N"] = int(got_i.shape[0])
            m_out["rows"] = len(rows)
            m_out["moved_count"] = int(mp.size)
            m_out["elapsed_sec"] = round(elapsed, 4)
            record(fid, regime, len(failures) == 0, "ok" if not failures else "; ".join(failures), m_out)
        except Exception as exc:
            record(fid, regime, False, f"exception: {exc}")

    # 6. Suite-level SLA checks (equal-weight arithmetic mean of the 12 families).
    if len(scored_metrics_list) == 12:
        for axis, ceil in SUITE_CEILINGS.items():
            mean_val = float(np.mean([m[axis] for m in scored_metrics_list]))
            headroom_pct = 100.0 * (1.0 - mean_val / ceil)
            ok = mean_val <= ceil
            suite_summary[axis] = {
                "mean": mean_val,
                "ceiling": ceil,
                "headroom_pct": round(headroom_pct, 2),
                "passed": ok,
            }
            record(
                f"suite_{axis}_mse",
                "suite_sla",
                ok,
                f"{mean_val:.6f} <= {ceil} (headroom {headroom_pct:+.2f}%)" if ok else f"{mean_val:.6f} > {ceil}",
                suite_summary[axis],
            )
    else:
        for axis in SUITE_CEILINGS:
            record(
                f"suite_{axis}_mse",
                "suite_sla",
                False,
                f"only {len(scored_metrics_list)}/12 scored families completed validly",
            )

    # 7. Resource memory check.
    peak_rss = get_peak_rss_mib()
    mem_ok = peak_rss <= MAX_RSS_MIB
    record(
        "resource_memory_budget",
        "resources",
        mem_ok,
        f"peak_rss={peak_rss:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB" if mem_ok else f"peak_rss={peak_rss:.1f} MiB > {MAX_RSS_MIB:.0f} MiB",
        {"peak_rss_mib": round(peak_rss, 2), "limit_mib": MAX_RSS_MIB},
    )

    return finalize_results(cases, family_summary, suite_summary, t_start)


def finalize_results(
    cases: list[dict[str, Any]],
    family_summary: dict[str, dict[str, Any]],
    suite_summary: dict[str, Any],
    t_start: float,
) -> dict[str, Any]:
    for c in cases:
        fam = c["family"]
        if fam not in family_summary:
            family_summary[fam] = {"total": 0, "pass": 0, "fail": 0}
        family_summary[fam]["total"] += 1
        if c["passed"]:
            family_summary[fam]["pass"] += 1
        else:
            family_summary[fam]["fail"] += 1

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(time.monotonic() - t_start, 3),
        "peak_rss_mib": round(get_peak_rss_mib(), 2),
        "families": family_summary,
        "suite": suite_summary,
        "cases": cases,
    }


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        res = run_all()
    except Exception as exc:
        res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "elapsed_sec": 0.0,
            "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}},
            "suite": {},
            "cases": [{"name": "verifier_runtime", "family": "grader_internal", "passed": False, "detail": f"{exc}\n{traceback.format_exc()}"}],
        }

    all_passed = res["counts"]["total"] > 0 and res["counts"]["fail"] == 0
    reward = "1.0" if all_passed else "0.0"

    (LOG_DIR / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(reward + "\n", encoding="utf-8")

    print(
        f"[verifier] reward={reward} pass={res['counts']['pass']}/{res['counts']['total']} "
        f"elapsed={res.get('elapsed_sec', 0)}s peak_rss={res.get('peak_rss_mib', 0)}MiB",
        file=sys.stderr,
    )
    if not all_passed:
        for c in res["cases"]:
            if not c["passed"]:
                print(f"[verifier] FAIL {c['family']}/{c['name']}: {c['detail']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
