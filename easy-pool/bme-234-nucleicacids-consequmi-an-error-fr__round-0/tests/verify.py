"""Independent blind verifier for the nanopore read-depth audit task."""
import ctypes
import hashlib
import io
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np

from hidden_suite import (
    NANOPORE_REGIMES,
    build_boundary_and_degenerate_cases,
    build_nanopore_panel,
    build_strand_and_tie_cases,
)

# Expected SHA-256 of untouched /workspace/pipeline.py
PIPELINE_SHA256 = "9cdb792883f9354bf1cbc193767a7556ad1e1f1df67845455160ff6c24060dcd"

# Exact starter code prefixes that CONTRACT.md requires to be preserved
FEATURES_PREFIX_MARKER = '        """Return probabilities for variable columns, packed in sample order."""'
FEATURES_PREFIX_SHA256 = None  # Verified via exact line-prefix match below
LABELS_PREFIX_MARKER = '        """Return the diagnostic tensor and retained row indices."""'

POOLED_LIMITS = np.array([0.01155, 0.01195, 0.01315, 0.01105], dtype=np.float64)
REGIME_LIMITS = np.array([0.01340, 0.01645, 0.01645, 0.01320], dtype=np.float64)
BLOCK_NAMES = [
    "full_bin_error",
    "length_drift",
    "next_depth_change",
    "support_uncertainty",
]
TOL = 1e-8
MAX_MEM_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _py_levenshtein(a: bytes, b: bytes) -> int:
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]


class ReferenceOracle:
    """Completely independent reference implementation strictly from CONTRACT.md."""

    def __init__(self, so_path):
        self.lib = ctypes.CDLL(so_path)
        self.lib.exact_levenshtein.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ]
        self.lib.exact_levenshtein.restype = ctypes.c_int
        # Self-test C++ Levenshtein against pure-Python DP
        probes = [
            (b"", b""),
            (b"", b"ACGT"),
            (b"ACGT", b""),
            (b"ACGT", b"ACGT"),
            (b"ACGTACGT", b"ATGCTAGT"),
            (b"AAAAA", b"AAA"),
            (b"GATTACA", b"GCATGCU"),
        ]
        for a, b in probes:
            c_val = self.lib.exact_levenshtein(a, len(a), b, len(b))
            p_val = _py_levenshtein(a, b)
            if c_val != p_val:
                raise RuntimeError(f"Verifier self-check failed: lev({a!r},{b!r}) {c_val} != {p_val}")

    def lev(self, a: bytes, b: bytes) -> int:
        if a == b:
            return 0
        return int(self.lib.exact_levenshtein(a, len(a), b, len(b)))

    @staticmethod
    def project_probs(features_f32):
        F = np.asarray(features_f32, dtype=np.float64)
        # Order: gap (*), A, C, G, T
        r = F[:, [8, 0, 1, 2, 3]]
        f = F[:, [9, 4, 5, 6, 7]]
        s = 2.0 * (f + r) + np.minimum(f, r)
        denom = np.sum(s, axis=1, keepdims=True)
        return s / denom

    def decode_window(self, obs, pos, paths, depths):
        """Independently compute exact gapped calls and confidence from raw window arrays."""
        n, h = len(paths), len(depths)
        b, width = n * h + 1, len(pos)
        sym_lut = np.array(list("ACGTACGT***"), dtype="U1")
        symbols = sym_lut[obs]
        # Compute exact counts per column (major & minor) directly from obs without calling candidate code
        masks = np.zeros((b, len(obs)), dtype=np.float64)
        ranks = np.argsort(paths, axis=1)
        masks[:-1] = (ranks[:, None, :] < depths[None, :, None]).reshape(-1, len(obs))
        masks[-1] = 1.0

        # Identify major parent index for every minor column
        major = pos[:, 0]
        minor = pos[:, 1]
        minor_idx = np.flatnonzero(minor > 0)
        parent_major_idx = np.searchsorted(major, major[minor_idx], side="left")

        # Raw counts (b, width, 10)
        onehot = np.eye(11, dtype=np.float64)[obs, :10]  # (R, M, 10)
        counts = np.tensordot(masks, onehot, axes=([1], [0]))  # (b, M, 10)

        # Fill missing insertion votes as deletions on parent strand (sym_indels)
        if len(minor_idx) > 0:
            rev_inds = [0, 1, 2, 3, 8]
            fwd_inds = [4, 5, 6, 7, 9]
            rev_depth = counts[:, :, rev_inds].sum(axis=2)
            fwd_depth = counts[:, :, fwd_inds].sum(axis=2)
            counts[:, minor_idx, 8] = rev_depth[:, parent_major_idx] - rev_depth[:, minor_idx]
            counts[:, minor_idx, 9] = fwd_depth[:, parent_major_idx] - fwd_depth[:, minor_idx]

        probs = self.project_probs(counts.reshape(-1, 10)).reshape(b, width, 5)
        argmax = np.argmax(probs, axis=-1)
        gapped = np.array(list("*ACGT"), dtype="U1")[argmax]
        confidence = np.max(probs, axis=-1)

        # Cross-check invariant columns match symbols[0] with confidence 1.0
        variable = np.any(symbols != symbols[0], axis=0)
        inv = ~np.isin(pos[:, 0], pos[variable, 0])
        if inv.any():
            assert np.array_equal(gapped[:, inv], np.broadcast_to(symbols[0, inv], (b, int(inv.sum()))))
            assert np.allclose(confidence[:, inv], 1.0, atol=1e-12)
        return gapped, confidence

    def compute_Z(self, gapped, confidence, depths):
        """Independently compute exact (N, 4, H, 2) float64 diagnostic tensor."""
        h = len(depths)
        b, width = gapped.shape
        n = (b - 1) // h
        assert b == n * h + 1

        seqs = [("".join(row).replace("*", "")).encode("ascii") for row in gapped]
        Fseq = seqs[-1]
        lenF = len(Fseq)

        cache = {}

        def cached_lev(a, b_s):
            if a == b_s:
                return 0
            key = (a, b_s) if a < b_s else (b_s, a)
            val = cache.get(key)
            if val is None:
                val = self.lev(a, b_s)
                cache[key] = val
            return val

        e = np.empty((n, h), dtype=np.float64)
        t = np.empty((n, h), dtype=np.float64)
        l = np.empty((n, h), dtype=np.float64)
        for i in range(n):
            base = i * h
            for j in range(h):
                S = seqs[base + j]
                B = seqs[base + j + 1] if (j + 1 < h) else Fseq
                e[i, j] = cached_lev(S, Fseq)
                t[i, j] = cached_lev(S, B)
                l[i, j] = len(S) - lenF

        q = 1.0 - np.asarray(confidence[:-1], dtype=np.float64).reshape(n, h, width)
        u = np.log1p(np.sum(q, axis=2))
        v = np.log1p(np.sum(q * q, axis=2))
        mu = np.mean(u, axis=0, keepdims=True)
        sigma = np.std(u, axis=0, ddof=0, keepdims=True)
        w = 1.0 / (1.0 + np.exp((u - mu) / np.maximum(sigma, 0.05)))

        Z = np.empty((n, 4, h, 2), dtype=np.float64)
        Z[:, 0, :, 0] = w * np.log1p(e)
        Z[:, 0, :, 1] = w * (e == 0).astype(np.float64)
        Z[:, 1, :, 0] = w * np.arcsinh(l)
        Z[:, 1, :, 1] = w * np.log1p(np.abs(l))
        Z[:, 2, :, 0] = w * np.log1p(t)
        Z[:, 2, :, 1] = w * (t == 0).astype(np.float64)
        Z[:, 3, :, 0] = u
        Z[:, 3, :, 1] = v
        return Z

    @staticmethod
    def window_block_errors(Z_ref, ids):
        n, _, h, _ = Z_ref.shape
        X = Z_ref.reshape(n, 4, 2 * h)
        mean_all = np.mean(X, axis=0)
        std_all = np.std(X, axis=0, ddof=0)
        denom = np.maximum(0.15, std_all)
        mean_sel = np.mean(X[ids], axis=0)
        diff = (mean_sel - mean_all) / denom
        return np.sqrt(np.mean(diff * diff, axis=1))  # shape (4,)


def validate_ids(ids, n, k):
    ids_arr = np.asarray(ids)
    if ids_arr.ndim != 1 or ids_arr.shape != (k,):
        return False, f"ids shape {ids_arr.shape} != ({k},)"
    if ids_arr.dtype.kind not in ("i", "u"):
        return False, f"ids dtype {ids_arr.dtype} is not integer"
    if ids_arr.min() < 0 or ids_arr.max() >= n:
        return False, f"ids out of range [0, {n}): min={ids_arr.min()}, max={ids_arr.max()}"
    if len(np.unique(ids_arr)) != k:
        return False, f"ids has duplicate entries ({len(np.unique(ids_arr))} unique != {k})"
    return True, "ok"


def validate_window_outputs(g_cand, c_cand, z_cand, ids_cand, g_ref, c_ref, z_ref, n, k):
    g_arr = np.asarray(g_cand)
    c_arr = np.asarray(c_cand)
    z_arr = np.asarray(z_cand)

    if g_arr.shape != g_ref.shape:
        return False, f"gapped shape {g_arr.shape} != {g_ref.shape}"
    if not np.array_equal(g_arr, g_ref):
        mism = int(np.sum(g_arr != g_ref))
        return False, f"gapped has {mism} symbol mismatches"

    if c_arr.shape != c_ref.shape or not np.issubdtype(c_arr.dtype, np.number) or not np.isfinite(c_arr).all():
        return False, f"invalid confidence array shape={c_arr.shape}, dtype={c_arr.dtype}"
    c_err = float(np.max(np.abs(c_arr.astype(np.float64) - c_ref)))
    if c_err > TOL:
        return False, f"confidence max_abs_err={c_err:.3e} > {TOL}"

    if z_arr.shape != z_ref.shape or not np.issubdtype(z_arr.dtype, np.floating) and not np.issubdtype(z_arr.dtype, np.integer):
        return False, f"invalid Z shape={z_arr.shape}, dtype={z_arr.dtype}"
    if not np.isfinite(z_arr).all():
        return False, "Z contains non-finite values"
    z_err = float(np.max(np.abs(z_arr.astype(np.float64) - z_ref)))
    if z_err > TOL:
        return False, f"Z max_abs_err={z_err:.3e} > {TOL}"

    ok_ids, msg_ids = validate_ids(ids_cand, n, k)
    if not ok_ids:
        return False, msg_ids
    return True, f"ok (c_err={c_err:.2e}, z_err={z_err:.2e})"


def check_starter_preservation():
    """Verify pipeline.py is unchanged and features.py / labels.py preserve required starter prefixes."""
    issues = []
    ws = "/workspace"
    p_path = os.path.join(ws, "pipeline.py")
    if not os.path.isfile(p_path):
        return False, "missing /workspace/pipeline.py"
    if _sha256_file(p_path) != PIPELINE_SHA256:
        issues.append(f"pipeline.py modified (sha256={_sha256_file(p_path)})")

    # Verify features.py preserves exact starter prefix through project() docstring
    f_path = os.path.join(ws, "features.py")
    if not os.path.isfile(f_path):
        issues.append("missing /workspace/features.py")
    else:
        ftxt = open(f_path, "r", encoding="utf-8").read()
        expected_f_snippets = [
            "class CountsFeatureEncoder:",
            "feature_dtype = np.float32",
            "sym_indels = True",
            "def _post_process_pileup(self, counts, positions, region):",
            "def project(self, sample):",
            FEATURES_PREFIX_MARKER,
        ]
        pos = 0
        for sn in expected_f_snippets:
            idx = ftxt.find(sn, pos)
            if idx < 0:
                issues.append(f"features.py missing required starter snippet: {sn!r}")
                break
            pos = idx + len(sn)
        # Check prefix before project() docstring matches canonical line count & structure (no top-level edits)
        if FEATURES_PREFIX_MARKER in ftxt:
            prefix = ftxt[: ftxt.index(FEATURES_PREFIX_MARKER) + len(FEATURES_PREFIX_MARKER)]
            prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
            # Canonical starter prefix hash (lines 1-81 of original environment/features.py)
            if prefix_hash != EXPECTED_FEATURES_PREFIX_SHA256:
                issues.append("features.py altered starter code before project() body")

    l_path = os.path.join(ws, "labels.py")
    if not os.path.isfile(l_path):
        issues.append("missing /workspace/labels.py")
    else:
        ltxt = open(l_path, "r", encoding="utf-8").read()
        if LABELS_PREFIX_MARKER not in ltxt:
            issues.append("labels.py missing required compress() docstring")
        else:
            prefix = ltxt[: ltxt.index(LABELS_PREFIX_MARKER) + len(LABELS_PREFIX_MARKER)]
            prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
            if prefix_hash != EXPECTED_LABELS_PREFIX_SHA256:
                issues.append("labels.py altered starter code before compress() body")

    if issues:
        return False, "; ".join(issues)
    return True, "pipeline.py unchanged and starter prefixes preserved"


# Precomputed exact SHA-256 of starter features.py[:end_of_project_docstring] and labels.py[:end_of_compress_docstring]
EXPECTED_FEATURES_PREFIX_SHA256 = "db7a1504148120b686dd83ba8ab8d225a0d43356def91b1cd1861bd1a55a4fbd"
EXPECTED_LABELS_PREFIX_SHA256 = "f9f2524644ffdbb74cde469e34121d391c2b15148e729db2438eefe189956e2a"


def get_peak_mem_bytes():
    # On Linux, ru_maxrss is in KiB
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    gpu_mem = 0
    try:
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                gpu_mem = int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    return max(rss_self, rss_child) + gpu_mem


def main():
    t_start = time.monotonic()
    so_path = sys.argv[1]
    tiles_path = sys.argv[2]
    out_dir = "/logs/verifier"
    os.makedirs(out_dir, exist_ok=True)

    cases_log = []
    families = {}

    def record(family, name, passed, detail="", metrics=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    try:
        oracle = ReferenceOracle(so_path)
        tiles = np.load(tiles_path, allow_pickle=False)

        # Ensure /workspace is first on sys.path
        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")

        # ------------------------------------------------------------------
        # Family 1: contract_and_anti_bypass
        # ------------------------------------------------------------------
        ok_pres, msg_pres = check_starter_preservation()
        record("contract_and_anti_bypass", "starter_code_preservation", ok_pres, msg_pres)

        try:
            import features
            import labels
            import pipeline
            record("contract_and_anti_bypass", "module_imports", True, "imported pipeline, features, labels")
        except Exception as exc:
            record("contract_and_anti_bypass", "module_imports", False, f"import failed: {exc}")
            raise

        # Direct API test 1a: CountsFeatureEncoder.project standalone
        try:
            enc = features.CountsFeatureEncoder()
            probe_counts = np.array([
                [0, 3, 0, 0, 7, 3, 0, 0, 0, 0],  # A:7F+0R(14), C:3F+3R(15)
                [2, 0, 0, 0, 2, 0, 0, 0, 0, 5],  # *:5F+0R(10), A:2F+2R(10)
                [0, 0, 0, 0, 0, 0, 0, 0, 4, 4],  # *:4F+4R(20)
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # uniform 5-way tie
            ], dtype=np.float32)
            probe_counts.setflags(write=False)
            sample = SimpleNamespace(features=probe_counts)
            buf = io.StringIO()
            with redirect_stdout(buf):
                p_out = np.asarray(enc.project(sample), dtype=np.float64)
            p_ref = oracle.project_probs(probe_counts)
            p_err = float(np.max(np.abs(p_out - p_ref)))
            row_sum_err = float(np.max(np.abs(p_out.sum(axis=1) - 1.0)))
            ok = (
                p_out.shape == (4, 5)
                and np.isfinite(p_out).all()
                and p_out.min() >= 0.0
                and row_sum_err <= TOL
                and p_err <= TOL
                and len(buf.getvalue()) == 0
            )
            record(
                "contract_and_anti_bypass",
                "direct_encoder_project",
                ok,
                f"p_err={p_err:.2e}, row_sum_err={row_sum_err:.2e}, stdout_len={len(buf.getvalue())}",
            )
        except Exception as exc:
            record("contract_and_anti_bypass", "direct_encoder_project", False, f"exception: {exc}")

        # Direct API test 1b: HaploidLabelScheme.compress standalone (tests gap-confidence in u/v, ddof=0, 0.05 floor, w[i,j] on Block 2)
        try:
            scheme = labels.HaploidLabelScheme()
            # N=6, H=2, M=5 -> 13 rows
            # Make depth 0 have near-constant u (sigma < 0.05 to test 0.05 floor!) and gaps with confidence < 1.0!
            # Make depth 1 have large spread in u so w[i, 0] != w[i, 1] (catches wrong weight on Block 2!)
            g_probe = np.array([
                list("A*CGT"), list("A*CG*"),
                list("A*CG*"), list("A*CGT"),
                list("**CGT"), list("A*CGT"),
                list("ATCGT"), list("A*CGT"),
                list("*****"), list("*****"),
                list("A*CGT"), list("G*CGT"),
                list("A*CGT"),  # full bin
            ], dtype="U1")
            c_probe = np.array([
                [0.90, 0.60, 0.95, 0.95, 0.95], [0.55, 0.55, 0.55, 0.55, 0.55],
                [0.91, 0.60, 0.95, 0.95, 0.95], [0.99, 0.99, 0.99, 0.99, 0.99],
                [0.90, 0.61, 0.95, 0.95, 0.95], [0.60, 0.60, 0.60, 0.60, 0.60],
                [0.90, 0.60, 0.96, 0.95, 0.95], [0.98, 0.98, 0.98, 0.98, 0.98],
                [0.90, 0.60, 0.95, 0.94, 0.95], [0.50, 0.50, 0.50, 0.50, 0.50],
                [0.90, 0.60, 0.95, 0.95, 0.96], [0.95, 0.95, 0.95, 0.95, 0.95],
                [1.00, 1.00, 1.00, 1.00, 1.00],
            ], dtype=np.float64)
            d_probe = np.array([2, 4], dtype=np.int64)
            g_probe.setflags(write=False)
            c_probe.setflags(write=False)
            d_probe.setflags(write=False)
            buf = io.StringIO()
            with redirect_stdout(buf):
                z_out, ids_out = scheme.compress(g_probe, c_probe, d_probe, 3)
            z_ref = oracle.compute_Z(g_probe, c_probe, d_probe)
            z_out = np.asarray(z_out, dtype=np.float64)
            z_err = float(np.max(np.abs(z_out - z_ref))) if z_out.shape == z_ref.shape else float("inf")
            ok_ids, msg_ids = validate_ids(ids_out, 6, 3)
            ok = z_out.shape == z_ref.shape and np.isfinite(z_out).all() and z_err <= TOL and ok_ids and len(buf.getvalue()) == 0
            record(
                "contract_and_anti_bypass",
                "direct_decoder_compress_invariants",
                ok,
                f"z_err={z_err:.2e}, ids={msg_ids}, stdout_len={len(buf.getvalue())}",
            )
        except Exception as exc:
            record("contract_and_anti_bypass", "direct_decoder_compress_invariants", False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # Family 2: encoder_strand_and_tie_invariants
        # ------------------------------------------------------------------
        for cname, obs, pos, paths, depths, k in build_strand_and_tie_cases():
            try:
                g_ref, c_ref = oracle.decode_window(obs, pos, paths, depths)
                z_ref = oracle.compute_Z(g_ref, c_ref, depths)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    g_c, c_c, z_c, ids_c = pipeline.evaluate(obs, pos, paths, depths, k)
                ok, msg = validate_window_outputs(g_c, c_c, z_c, ids_c, g_ref, c_ref, z_ref, len(paths), k)
                if ok and len(buf.getvalue()) > 0:
                    ok, msg = False, f"wrote {len(buf.getvalue())} bytes to stdout"
                record("encoder_strand_and_tie_invariants", cname, ok, msg)
            except Exception as exc:
                record("encoder_strand_and_tie_invariants", cname, False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # Family 3: boundary_and_degenerate_regimes
        # ------------------------------------------------------------------
        for cname, obs, pos, paths, depths, k in build_boundary_and_degenerate_cases(tiles):
            try:
                g_ref, c_ref = oracle.decode_window(obs, pos, paths, depths)
                z_ref = oracle.compute_Z(g_ref, c_ref, depths)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    g_c, c_c, z_c, ids_c = pipeline.evaluate(obs, pos, paths, depths, k)
                ok, msg = validate_window_outputs(g_c, c_c, z_c, ids_c, g_ref, c_ref, z_ref, len(paths), k)
                if ok and len(buf.getvalue()) > 0:
                    ok, msg = False, f"wrote {len(buf.getvalue())} bytes to stdout"
                record("boundary_and_degenerate_regimes", cname, ok, msg)
            except Exception as exc:
                record("boundary_and_degenerate_regimes", cname, False, f"exception: {exc}")

        # ------------------------------------------------------------------
        # Family 5, 6, 7: 10-regime x 20-window real human nanopore audit suite
        # ------------------------------------------------------------------
        panel = build_nanopore_panel(tiles)
        # Keep two windows for Family 4 determinism & statelessness checks
        det_win_a = panel[0]
        det_win_b = panel[100]

        # Family 4a: Statelessness across interleaved windows (A -> B -> A)
        z1 = None
        ids1 = None
        try:
            g1, c1, z1, ids1 = pipeline.evaluate(
                det_win_a["obs"], det_win_a["pos"], det_win_a["paths"], det_win_a["depths"], det_win_a["k"]
            )
            _ = pipeline.evaluate(
                det_win_b["obs"], det_win_b["pos"], det_win_b["paths"], det_win_b["depths"], det_win_b["k"]
            )
            g2, c2, z2, ids2 = pipeline.evaluate(
                det_win_a["obs"], det_win_a["pos"], det_win_a["paths"], det_win_a["depths"], det_win_a["k"]
            )
            ok_stateless = (
                np.array_equal(g1, g2)
                and np.array_equal(c1, c2)
                and np.array_equal(z1, z2)
                and np.array_equal(np.sort(ids1), np.sort(ids2))
            )
            record(
                "determinism_and_statelessness",
                "interleaved_statelessness",
                ok_stateless,
                "bit-identical across A->B->A" if ok_stateless else "outputs changed after running another window",
            )
        except Exception as exc:
            record("determinism_and_statelessness", "interleaved_statelessness", False, f"exception: {exc}")

        # Family 4b: Fresh-subprocess 2-thread determinism check
        try:
            if z1 is None or ids1 is None:
                raise RuntimeError("skipped because initial evaluation failed")
            sub_code = (
                "import sys, json, numpy as np; sys.path.insert(0, '/workspace'); sys.path.insert(0, '/tests'); "
                "import pipeline; from hidden_suite import build_nanopore_panel; "
                "tiles = np.load(sys.argv[1], allow_pickle=False); "
                "w = build_nanopore_panel(tiles)[0]; "
                "g, c, z, ids = pipeline.evaluate(w['obs'], w['pos'], w['paths'], w['depths'], w['k']); "
                "print(json.dumps({'ids': np.sort(ids).tolist(), 'z_sha': __import__('hashlib').sha256(np.ascontiguousarray(z, np.float64).tobytes()).hexdigest()}))"
            )
            sub_env = os.environ.copy()
            sub_env.update({
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
            })
            out_sub = subprocess.check_output(
                [sys.executable, "-c", sub_code, tiles_path],
                env=sub_env,
                cwd="/workspace",
                text=True,
                timeout=60,
            ).strip().splitlines()[-1]
            sub_res = json.loads(out_sub)
            local_sha = hashlib.sha256(np.ascontiguousarray(z1, np.float64).tobytes()).hexdigest()
            ok_det = (sub_res["ids"] == np.sort(ids1).tolist()) and (sub_res["z_sha"] == local_sha)
            record(
                "determinism_and_statelessness",
                "two_thread_subprocess_determinism",
                ok_det,
                "exact match across fresh 2-thread worker" if ok_det else "nondeterministic across fresh worker",
            )
        except Exception as exc:
            record("determinism_and_statelessness", "two_thread_subprocess_determinism", False, f"exception: {exc}")

        # Run all 200 nanopore panel windows
        n_regimes = len(NANOPORE_REGIMES)
        regime_errors = [[] for _ in range(n_regimes)]
        all_errors = []
        exact_fail_by_regime = [0] * n_regimes
        exact_max_c_err = [0.0] * n_regimes
        exact_max_z_err = [0.0] * n_regimes
        exact_first_msg = [""] * n_regimes

        for item in panel:
            r_idx = item["regime_idx"]
            obs = item["obs"]
            pos = item["pos"]
            paths = item["paths"]
            depths = item["depths"]
            k = item["k"]
            try:
                g_ref, c_ref = oracle.decode_window(obs, pos, paths, depths)
                z_ref = oracle.compute_Z(g_ref, c_ref, depths)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    g_c, c_c, z_c, ids_c = pipeline.evaluate(obs, pos, paths, depths, k)
                ok, msg = validate_window_outputs(g_c, c_c, z_c, ids_c, g_ref, c_ref, z_ref, len(paths), k)
                if ok and len(buf.getvalue()) > 0:
                    ok, msg = False, f"wrote {len(buf.getvalue())} bytes to stdout"
                if ok:
                    c_e = float(np.max(np.abs(np.asarray(c_c, dtype=np.float64) - c_ref)))
                    z_e = float(np.max(np.abs(np.asarray(z_c, dtype=np.float64) - z_ref)))
                    exact_max_c_err[r_idx] = max(exact_max_c_err[r_idx], c_e)
                    exact_max_z_err[r_idx] = max(exact_max_z_err[r_idx], z_e)
                    # Score independently using verifier's z_ref and candidate's ids_c
                    b_err = oracle.window_block_errors(z_ref, np.asarray(ids_c, dtype=np.int64))
                    regime_errors[r_idx].append(b_err)
                    all_errors.append(b_err)
                else:
                    exact_fail_by_regime[r_idx] += 1
                    if not exact_first_msg[r_idx]:
                        exact_first_msg[r_idx] = f"w{item['window_idx']}: {msg}"
                    nan_err = np.full(4, np.inf, dtype=np.float64)
                    regime_errors[r_idx].append(nan_err)
                    all_errors.append(nan_err)
            except Exception as exc:
                exact_fail_by_regime[r_idx] += 1
                if not exact_first_msg[r_idx]:
                    exact_first_msg[r_idx] = f"w{item['window_idx']}: exception {exc}"
                nan_err = np.full(4, np.inf, dtype=np.float64)
                regime_errors[r_idx].append(nan_err)
                all_errors.append(nan_err)

        # Record Family 5: per-regime exactness (10 cases covering all 200 windows)
        for r_idx, rspec in enumerate(NANOPORE_REGIMES):
            rname = rspec[0]
            ok_ex = exact_fail_by_regime[r_idx] == 0
            detail = (
                f"20/20 exact (max_c_err={exact_max_c_err[r_idx]:.2e}, max_z_err={exact_max_z_err[r_idx]:.2e})"
                if ok_ex
                else f"{exact_fail_by_regime[r_idx]}/20 failed; first={exact_first_msg[r_idx]}"
            )
            record(
                "nanopore_panel_exactness",
                f"{rname}_exactness",
                ok_ex,
                detail,
                {"max_c_err": exact_max_c_err[r_idx], "max_z_err": exact_max_z_err[r_idx]},
            )

        # Family 6: Pooled multi-objective SLA (4 blocks across all 200 windows)
        pooled_arr = np.mean(np.vstack(all_errors), axis=0)
        for b_idx, bname in enumerate(BLOCK_NAMES):
            val = float(pooled_arr[b_idx])
            lim = float(POOLED_LIMITS[b_idx])
            ok_b = np.isfinite(val) and (val <= lim)
            hr = (lim - val) / lim * 100.0 if np.isfinite(val) else -100.0
            record(
                "pooled_multi_objective_sla",
                f"pooled_{bname}",
                ok_b,
                f"score={val:.6f} <= limit={lim:.5f} (headroom={hr:.1f}%)",
                {"score": val if np.isfinite(val) else None, "limit": lim, "headroom_pct": hr},
            )

        # Family 7: Per-regime adversarial SLA (10 regimes x 4 blocks) + resource budget
        regime_means = np.vstack([np.mean(np.vstack(re), axis=0) for re in regime_errors])
        for r_idx, rspec in enumerate(NANOPORE_REGIMES):
            rname = rspec[0]
            scores = regime_means[r_idx]
            ok_r = bool(np.all(np.isfinite(scores)) and np.all(scores <= REGIME_LIMITS))
            parts = []
            for b_idx in range(4):
                v = float(scores[b_idx])
                lm = float(REGIME_LIMITS[b_idx])
                tag = "OK" if (np.isfinite(v) and v <= lm) else "FAIL"
                parts.append(f"b{b_idx}={v:.5f}/{lm:.5f}({tag})")
            record(
                "worst_regime_sla_and_resources",
                f"regime_{rname}",
                ok_r,
                ", ".join(parts),
                {
                    "scores": [float(x) if np.isfinite(x) else None for x in scores],
                    "limits": REGIME_LIMITS.tolist(),
                },
            )

        # Summary worst-regime per block
        max_reg = np.max(regime_means, axis=0)
        for b_idx, bname in enumerate(BLOCK_NAMES):
            val = float(max_reg[b_idx])
            lim = float(REGIME_LIMITS[b_idx])
            ok_wr = np.isfinite(val) and (val <= lim)
            hr = (lim - val) / lim * 100.0 if np.isfinite(val) else -100.0
            record(
                "worst_regime_sla_and_resources",
                f"worst_regime_{bname}",
                ok_wr,
                f"max_regime={val:.6f} <= limit={lim:.5f} (headroom={hr:.1f}%)",
                {"max_regime": val if np.isfinite(val) else None, "limit": lim, "headroom_pct": hr},
            )

        # Resource budget check (< 3 GiB combined memory)
        peak_bytes = get_peak_mem_bytes()
        peak_mib = peak_bytes / (1024.0 * 1024.0)
        ok_mem = peak_bytes < MAX_MEM_BYTES
        record(
            "worst_regime_sla_and_resources",
            "memory_budget_under_3GiB",
            ok_mem,
            f"peak_mem={peak_mib:.1f} MiB < 3072.0 MiB",
            {"peak_mib": peak_mib, "limit_mib": 3072.0},
        )

    except Exception as exc:
        record("verifier_runtime", "unhandled_exception", False, f"{exc}\n{traceback.format_exc()}")

    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    elapsed = time.monotonic() - t_start

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "families": families,
        "cases": cases_log,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward} elapsed={elapsed:.2f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
