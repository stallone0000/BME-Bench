#!/usr/bin/env python3
"""Blind independent verifier for the nanopore depth audit task."""
import argparse
import contextlib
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
from types import SimpleNamespace

import numpy as np

from workloads import (
    REGIME_NAMES,
    generate_boundary_and_structural_cases,
    generate_direct_decoder_probes,
    generate_direct_encoder_probes,
    generate_quality_suite,
    load_tile_catalog,
)


# Exact SHA-256 of starter pipeline.py and starter code prefixes through docstring
PIPELINE_SHA256 = "d17912f4ea433f2facc9236a944f19a23374b55aa06e69a01da565da631dff90"
FEATURES_DOCSTRING = '"""Return probabilities for variable columns, packed in sample order."""'
FEATURES_PREFIX_SHA256 = None  # Verified via exact structural + hash check below
LABELS_DOCSTRING = '"""Return the diagnostic tensor and retained row indices."""'

# Exact CONTRACT.md ceilings (inclusive, zero extra tolerance)
POOLED_CEILINGS = np.array([0.03590, 0.03110, 0.04500, 0.02970], dtype=np.float64)
REGIME_CEILINGS = np.array([0.03710, 0.03235, 0.04650, 0.03080], dtype=np.float64)
BLOCK_NAMES = ("full_bin_error", "length_drift", "next_depth_change", "support_uncertainty")
MEM_LIMIT_BYTES = 3 * (1024 ** 3)  # Strictly below 3 GiB


class RefLevenshtein:
    def __init__(self, so_path):
        self._lib = ctypes.CDLL(so_path)
        self._lib.lev_u8.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        self._lib.lev_u8.restype = ctypes.c_int32
        self._lib.batch_seq_metrics.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.batch_seq_metrics.restype = None

    def distance(self, a_bytes, b_bytes):
        if a_bytes == b_bytes:
            return 0
        return int(self._lib.lev_u8(a_bytes, len(a_bytes), b_bytes, len(b_bytes)))

    def batch_metrics(self, gapped, n_paths, n_depths):
        s1 = np.ascontiguousarray(gapped, dtype="S1")
        n_rows, width = s1.shape
        out_e = np.empty((n_paths, n_depths), dtype=np.int32)
        out_t = np.empty((n_paths, n_depths), dtype=np.int32)
        out_l = np.empty((n_paths, n_depths), dtype=np.int32)
        out_stop = np.empty(n_paths, dtype=np.int32)
        self._lib.batch_seq_metrics(
            s1.ctypes.data,
            n_rows,
            width,
            n_paths,
            n_depths,
            out_e.ctypes.data,
            out_t.ctypes.data,
            out_l.ctypes.data,
            out_stop.ctypes.data,
        )
        return out_e, out_t, out_l, out_stop


def ref_project(features):
    """Reference strand-aware encoder strictly from CONTRACT.md."""
    f = np.asarray(features, dtype=np.float64)
    # gap: (8, 9), A: (0, 4), C: (1, 5), G: (2, 6), T: (3, 7)
    r_cnt = f[:, [8, 0, 1, 2, 3]]
    f_cnt = f[:, [9, 4, 5, 6, 7]]
    support = 2.0 * (f_cnt + r_cnt) + np.minimum(f_cnt, r_cnt)
    totals = support.sum(axis=1, keepdims=True)
    return support / totals


def ref_decode_pipeline(obs, pos, paths, depths):
    """Independent reference implementation of pileup packing + strand-aware decoding."""
    n, h = len(paths), len(depths)
    b, width = n * h + 1, len(pos)
    symbols = np.array(list("ACGTACGT***"))[obs]
    variable = np.any(symbols != symbols[0], axis=0)
    active = np.isin(pos[:, 0], pos[variable, 0])
    gapped = np.broadcast_to(symbols[0], (b, width)).copy()
    confidence = np.ones((b, width), dtype=np.float64)
    if active.any():
        coords = pos[active]
        major = coords[:, 0]
        minor = coords[:, 1]
        minor_mask = minor > 0
        parent_idx = np.searchsorted(major, major[minor_mask], side="left")

        masks = np.zeros((b, len(obs)), dtype=np.float32)
        ranks = np.argsort(paths, axis=1)
        masks[:-1] = (ranks[:, None, :] < depths[None, :, None]).reshape(-1, len(obs))
        masks[-1] = 1.0
        observations = np.eye(11, dtype=np.float32)[obs[:, active], :10]
        raw = (masks @ observations.reshape(len(obs), -1)).reshape(b, len(major), 10)

        # Symmetric indels per block (identical to CountsFeatureEncoder._post_process_pileup)
        if minor_mask.any():
            rev_inds = [0, 1, 2, 3, 8]
            fwd_inds = [4, 5, 6, 7, 9]
            rev_depth = raw[:, :, rev_inds].sum(axis=2)
            fwd_depth = raw[:, :, fwd_inds].sum(axis=2)
            raw[:, minor_mask, 8] = rev_depth[:, parent_idx] - rev_depth[:, minor_mask]
            raw[:, minor_mask, 9] = fwd_depth[:, parent_idx] - fwd_depth[:, minor_mask]

        probs = ref_project(raw.reshape(-1, 10))
        mp = np.argmax(probs, axis=-1)
        sym_lut = np.array(list("*ACGT"), dtype="U1")
        gapped[:, active] = sym_lut[mp].reshape(b, -1)
        confidence[:, active] = probs.max(axis=1).reshape(b, -1)
    return gapped, confidence


def ref_diagnostics_and_protocols(gapped, confidence, depths, lev_obj):
    """Compute exact reference Z (N, 4, H, 2) and X (2, N, 4, H, 2) from gapped and confidence."""
    h = len(depths)
    n = (gapped.shape[0] - 1) // h
    e_arr, t_arr, l_arr, stop_idx = lev_obj.batch_metrics(gapped, n, h)

    q = 1.0 - np.asarray(confidence[:-1], dtype=np.float64)
    u = np.log1p(q.sum(axis=1)).reshape(n, h)
    v = np.log1p((q * q).sum(axis=1)).reshape(n, h)
    mu = u.mean(axis=0, keepdims=True)
    sigma = np.maximum(u.std(axis=0, ddof=0, keepdims=True), 0.05)
    w = 1.0 / (1.0 + np.exp((u - mu) / sigma))

    e_f = e_arr.astype(np.float64)
    t_f = t_arr.astype(np.float64)
    l_f = l_arr.astype(np.float64)

    Z = np.empty((n, 4, h, 2), dtype=np.float64)
    Z[:, 0, :, 0] = w * np.log1p(e_f)
    Z[:, 0, :, 1] = np.where(e_arr == 0, w, 0.0)
    Z[:, 1, :, 0] = w * np.arcsinh(l_f)
    Z[:, 1, :, 1] = w * np.log1p(np.abs(l_f))
    Z[:, 2, :, 0] = w * np.log1p(t_f)
    Z[:, 2, :, 1] = np.where(t_arr == 0, w, 0.0)
    Z[:, 3, :, 0] = u
    Z[:, 3, :, 1] = v

    X = np.empty((2, n, 4, h, 2), dtype=np.float64)
    X[0] = Z
    horizon = np.minimum(stop_idx[:, None], np.arange(h, dtype=np.int32)[None, :])
    X[1] = np.take_along_axis(Z, horizon[:, None, :, None], axis=2)
    return Z, X


def validate_ids_basic(ids, n, k):
    ids_arr = np.asarray(ids)
    if ids_arr.ndim != 1 or ids_arr.shape != (k,):
        return False, f"ids shape {ids_arr.shape} != ({k},)"
    if ids_arr.dtype.kind not in ("i", "u"):
        return False, f"ids dtype {ids_arr.dtype} is not integer"
    if ids_arr.size > 0:
        mn = int(ids_arr.min())
        mx = int(ids_arr.max())
        if mn < 0 or mx >= n:
            return False, f"ids out of range [{mn}, {mx}] for N={n}"
        if len(np.unique(ids_arr)) != k:
            return False, "ids contains duplicates"
    return True, "ok"


def validate_archive_representation(ids, paths):
    """Verify exact 3-capacity read representation for m in {1, 2, 3}."""
    R = paths.shape[1]
    ids_i = np.asarray(ids, dtype=np.int64)
    if len(ids_i) != 3 * R:
        return False, f"archive ids length {len(ids_i)} != 3R={3 * R}"
    starts = paths[ids_i, 0]
    ends = paths[ids_i, R - 1]
    for m in (1, 2, 3):
        s_cnt = np.bincount(starts[: m * R], minlength=R)
        e_cnt = np.bincount(ends[: m * R], minlength=R)
        if not np.all(s_cnt == m):
            return False, f"capacity m={m}: start counts min={s_cnt.min()} max={s_cnt.max()} != {m}"
        if not np.all(e_cnt == m):
            return False, f"capacity m={m}: end counts min={e_cnt.min()} max={e_cnt.max()} != {m}"
    return True, "ok"


def compute_window_block_errors(X, ids, R):
    """Exact CONTRACT.md 4-block error across both protocols and 3 archive capacities."""
    H = X.shape[3]
    mean_all = X.mean(axis=1)
    std_all = np.maximum(0.15, X.std(axis=1, ddof=0))
    ids_i = np.asarray(ids, dtype=np.int64)
    errs = np.empty(4, dtype=np.float64)
    denom = 12.0 * H  # 2 protocols * 3 capacities * H depths * 2 coords
    for b in range(4):
        acc = 0.0
        for m in (1, 2, 3):
            sub_mean = X[:, ids_i[: m * R], b, :, :].mean(axis=1)
            D = (sub_mean - mean_all[:, b, :, :]) / std_all[:, b, :, :]
            acc += m * float(np.sum(D * D))
        errs[b] = np.sqrt(acc / denom)
    return errs


def get_peak_memory_bytes():
    # On Linux, ru_maxrss is in KiB
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_bytes = max(self_kb, child_kb) * 1024
    cuda_bytes = 0
    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                cuda_bytes = int(torch.cuda.max_memory_allocated())
        except Exception:
            pass
    return rss_bytes + cuda_bytes, rss_bytes, cuda_bytes


def verify_starter_prefixes(workspace):
    """Check pipeline.py unchanged and features.py / labels.py preserved through docstring."""
    issues = []
    pipe_path = os.path.join(workspace, "pipeline.py")
    if not os.path.isfile(pipe_path):
        return ["missing pipeline.py"]
    pipe_hash = hashlib.sha256(open(pipe_path, "rb").read()).hexdigest()
    if pipe_hash != PIPELINE_SHA256:
        issues.append(f"pipeline.py modified (sha256={pipe_hash})")

    # Starter prefix hashes up to and including the method docstring
    expected_prefixes = {
        "features.py": (
            FEATURES_DOCSTRING,
            "db7a1504148120b686dd83ba8ab8d225a0d43356def91b1cd1861bd1a55a4fbd",
        ),
        "labels.py": (
            LABELS_DOCSTRING,
            "f9f2524644ffdbb74cde469e34121d391c2b15148e729db2438eefe189956e2a",
        ),
    }
    for fname, (doc_marker, exp_sha) in expected_prefixes.items():
        fpath = os.path.join(workspace, fname)
        if not os.path.isfile(fpath):
            issues.append(f"missing {fname}")
            continue
        txt = open(fpath, "r", encoding="utf-8").read()
        idx = txt.find(doc_marker)
        if idx < 0:
            issues.append(f"{fname}: missing preserved method docstring")
            continue
        prefix = txt[: idx + len(doc_marker)]
        got_sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        if got_sha != exp_sha:
            issues.append(f"{fname}: code before/through final method docstring modified")
    return issues


def run_determinism_subprocess(workspace, tiles_path, order_reversed):
    """Run a fresh Python worker subprocess with 2 CPU threads and 60s timeout."""
    code = r"""
import sys, os, io, contextlib, json, hashlib
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
from workloads import generate_quality_window, load_tile_catalog

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import pipeline

catalog = load_tile_catalog(sys.argv[3])
rng0 = np.random.default_rng(99991)
wA = generate_quality_window(catalog, 0, 3, rng0)
rng1 = np.random.default_rng(99992)
wB = generate_quality_window(catalog, 2, 7, rng1)

rev = (sys.argv[4] == "1")
seq = [("B", wB), ("A", wA), ("A2", wA)] if rev else [("A", wA), ("B", wB)]
out = {}
with contextlib.redirect_stdout(buf):
    for name, (obs, pos, paths, depths, k) in seq:
        g, c, z, ids = pipeline.evaluate(obs, pos, paths, depths, k)
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(g).tobytes())
        h.update(np.ascontiguousarray(c, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(z, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(ids, dtype=np.int64).tobytes())
        out[name] = {
            "hash": h.hexdigest(),
            "ids": np.asarray(ids, dtype=np.int64).tolist(),
        }
print(json.dumps({"stdout_len": len(buf.getvalue()), "out": out}))
"""
    env = os.environ.copy()
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "2"
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        [sys.executable, "-c", code, workspace, tests_dir, tiles_path, "1" if order_reversed else "0"],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Fresh worker failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--tiles", required=True)
    parser.add_argument("--lev-lib", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    cases = []
    families = {}
    metrics = {}

    def record(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": str(detail)})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    lev_obj = RefLevenshtein(args.lev_lib)

    # ------------------------------------------------------------------
    # Family 1: Integration Integrity & Anti-Bypass
    # ------------------------------------------------------------------
    fam1 = "integration_and_antibypass"
    prefix_issues = verify_starter_prefixes(args.workspace)
    record(fam1, "starter_code_preservation", len(prefix_issues) == 0, "; ".join(prefix_issues) or "ok")

    sys.path.insert(0, args.workspace)
    stdout_buf = io.StringIO()
    import_ok = False
    pipeline_mod = features_mod = labels_mod = None
    try:
        with contextlib.redirect_stdout(stdout_buf):
            import features as features_mod
            import labels as labels_mod
            import pipeline as pipeline_mod
        import_ok = True
        record(fam1, "clean_import_no_stdout", len(stdout_buf.getvalue()) == 0,
               "ok" if len(stdout_buf.getvalue()) == 0 else f"stdout leaked {len(stdout_buf.getvalue())} bytes")
    except Exception as exc:
        record(fam1, "clean_import_no_stdout", False, f"import error: {exc}")

    if import_ok:
        # Verify pipeline.evaluate actually comes from /workspace/pipeline.py and invokes encoder & decoder methods
        try:
            eval_file = os.path.realpath(pipeline_mod.evaluate.__code__.co_filename)
            expected_file = os.path.realpath(os.path.join(args.workspace, "pipeline.py"))
            record(fam1, "pipeline_entrypoint_authentic", eval_file == expected_file,
                   f"co_filename={eval_file}")

            call_counts = {"post": 0, "proj": 0, "dec": 0, "comp": 0}
            orig_post = features_mod.CountsFeatureEncoder._post_process_pileup
            orig_proj = features_mod.CountsFeatureEncoder.project
            orig_dec = labels_mod.HaploidLabelScheme.decode_consensus
            orig_comp = labels_mod.HaploidLabelScheme.compress

            def wrap_post(self, *a, **kw):
                call_counts["post"] += 1
                return orig_post(self, *a, **kw)

            def wrap_proj(self, *a, **kw):
                call_counts["proj"] += 1
                return orig_proj(self, *a, **kw)

            def wrap_dec(self, *a, **kw):
                call_counts["dec"] += 1
                return orig_dec(self, *a, **kw)

            def wrap_comp(self, *a, **kw):
                call_counts["comp"] += 1
                return orig_comp(self, *a, **kw)

            features_mod.CountsFeatureEncoder._post_process_pileup = wrap_post
            features_mod.CountsFeatureEncoder.project = wrap_proj
            labels_mod.HaploidLabelScheme.decode_consensus = wrap_dec
            labels_mod.HaploidLabelScheme.compress = wrap_comp
            try:
                catalog = load_tile_catalog(args.tiles)
                obs = np.ascontiguousarray(catalog[0][0][:6, :40])
                pos = np.ascontiguousarray(catalog[0][1][:40].copy())
                pos[:, 0] -= pos[0, 0]
                # Ensure consecutive minors on this tiny slice
                ch = np.empty(len(pos), dtype=bool)
                ch[0] = True
                ch[1:] = pos[1:, 0] != pos[:-1, 0]
                st_idx = np.flatnonzero(ch)
                cnts = np.diff(np.append(st_idx, len(pos)))
                pos[:, 1] = np.arange(len(pos), dtype=np.int32) - np.repeat(st_idx, cnts)
                paths = np.array([[0,1,2,3,4,5],[1,2,3,4,5,0],[2,3,4,5,0,1],[3,4,5,0,1,2]], dtype=np.int64)
                depths = np.array([2, 4], dtype=np.int64)
                for a in (obs, pos, paths, depths):
                    a.flags.writeable = False
                call_buf = io.StringIO()
                with contextlib.redirect_stdout(call_buf):
                    pipeline_mod.evaluate(obs, pos, paths, depths, 2)
                traced_ok = all(call_counts[k] == 1 for k in call_counts) and len(call_buf.getvalue()) == 0
                record(fam1, "runtime_upstream_execution_trace", traced_ok,
                       f"calls={call_counts}, stdout_len={len(call_buf.getvalue())}")
            finally:
                features_mod.CountsFeatureEncoder._post_process_pileup = orig_post
                features_mod.CountsFeatureEncoder.project = orig_proj
                labels_mod.HaploidLabelScheme.decode_consensus = orig_dec
                labels_mod.HaploidLabelScheme.compress = orig_comp
        except Exception as exc:
            record(fam1, "runtime_upstream_execution_trace", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 2: Direct Encoder Probes
    # ------------------------------------------------------------------
    fam2 = "direct_encoder_probes"
    if import_ok:
        for name, feats in generate_direct_encoder_probes():
            try:
                enc = features_mod.CountsFeatureEncoder()
                # Contract: only sample.features is guaranteed on direct calls
                sample = SimpleNamespace(features=feats)
                call_buf = io.StringIO()
                with contextlib.redirect_stdout(call_buf):
                    probs = np.asarray(enc.project(sample), dtype=np.float64)
                ref = ref_project(feats)
                ok = True
                msg = "ok"
                if len(call_buf.getvalue()) != 0:
                    ok, msg = False, "stdout leaked"
                elif probs.shape != ref.shape:
                    ok, msg = False, f"shape {probs.shape} != {ref.shape}"
                elif not np.isfinite(probs).all():
                    ok, msg = False, "non-finite probs"
                elif probs.min() < 0.0:
                    ok, msg = False, f"negative prob {probs.min()}"
                else:
                    row_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
                    abs_err = float(np.max(np.abs(probs - ref)))
                    if row_err > 1e-8 or abs_err > 1e-8:
                        ok, msg = False, f"abs_err={abs_err:.3e}, row_sum_err={row_err:.3e}"
                    else:
                        msg = f"max_abs_err={abs_err:.2e}"
                record(fam2, name, ok, msg)
            except Exception as exc:
                record(fam2, name, False, f"exception: {exc}")
    else:
        record(fam2, "skipped_due_to_import_failure", False, "import failed")

    # ------------------------------------------------------------------
    # Family 3: Direct Decoder Probes (without self.paths)
    # ------------------------------------------------------------------
    fam3 = "direct_decoder_probes"
    if import_ok:
        for name, gapped, conf, depths, k in generate_direct_decoder_probes():
            try:
                scheme = labels_mod.HaploidLabelScheme()
                assert not hasattr(scheme, "paths")
                call_buf = io.StringIO()
                with contextlib.redirect_stdout(call_buf):
                    Z_got, ids_got = scheme.compress(gapped, conf, depths, k)
                Z_got = np.asarray(Z_got, dtype=np.float64)
                ref_Z, _ = ref_diagnostics_and_protocols(gapped, conf, depths, lev_obj)
                N = (gapped.shape[0] - 1) // len(depths)
                ids_ok, ids_msg = validate_ids_basic(ids_got, N, k)
                ok = True
                msg = "ok"
                if len(call_buf.getvalue()) != 0:
                    ok, msg = False, "stdout leaked"
                elif Z_got.shape != ref_Z.shape:
                    ok, msg = False, f"Z shape {Z_got.shape} != {ref_Z.shape}"
                elif not np.isfinite(Z_got).all():
                    ok, msg = False, "Z has non-finite values"
                elif not ids_ok:
                    ok, msg = False, ids_msg
                else:
                    z_err = float(np.max(np.abs(Z_got - ref_Z)))
                    if z_err > 1e-8:
                        ok, msg = False, f"Z max_abs_err={z_err:.3e} > 1e-8"
                    else:
                        msg = f"Z_err={z_err:.2e}"
                record(fam3, name, ok, msg)
            except Exception as exc:
                record(fam3, name, False, f"exception: {exc}")
    else:
        record(fam3, "skipped_due_to_import_failure", False, "import failed")

    # ------------------------------------------------------------------
    # Family 4: Boundary & Structural Integrated Cases
    # ------------------------------------------------------------------
    fam4 = "boundary_and_structural_regimes"
    if import_ok:
        catalog = load_tile_catalog(args.tiles)
        for name, obs, pos, paths, depths, k, is_archive in generate_boundary_and_structural_cases(catalog):
            try:
                call_buf = io.StringIO()
                with contextlib.redirect_stdout(call_buf):
                    g_got, c_got, Z_got, ids_got = pipeline_mod.evaluate(obs, pos, paths, depths, k)
                ref_g, ref_c = ref_decode_pipeline(obs, pos, paths, depths)
                ref_Z, _ = ref_diagnostics_and_protocols(ref_g, ref_c, depths, lev_obj)
                N = len(paths)
                ok = True
                msg = "ok"
                if len(call_buf.getvalue()) != 0:
                    ok, msg = False, "stdout leaked"
                elif g_got.shape != ref_g.shape or not np.array_equal(g_got, ref_g):
                    ok, msg = False, "decoded gapped symbols mismatch"
                elif c_got.shape != ref_c.shape or float(np.max(np.abs(c_got - ref_c))) > 1e-8:
                    ok, msg = False, f"confidence mismatch max_err={float(np.max(np.abs(c_got - ref_c))):.3e}"
                elif Z_got.shape != ref_Z.shape or not np.isfinite(Z_got).all():
                    ok, msg = False, f"invalid Z shape/finite: {Z_got.shape}"
                elif float(np.max(np.abs(Z_got - ref_Z))) > 1e-8:
                    ok, msg = False, f"Z mismatch max_err={float(np.max(np.abs(Z_got - ref_Z))):.3e}"
                else:
                    ids_ok, ids_msg = validate_ids_basic(ids_got, N, k)
                    if not ids_ok:
                        ok, msg = False, ids_msg
                    elif is_archive:
                        rep_ok, rep_msg = validate_archive_representation(ids_got, paths)
                        if not rep_ok:
                            ok, msg = False, rep_msg
                record(fam4, name, ok, msg)
            except Exception as exc:
                record(fam4, name, False, f"exception: {exc}")
    else:
        record(fam4, "skipped_due_to_import_failure", False, "import failed")

    # ------------------------------------------------------------------
    # Family 5: Fresh-Worker Determinism & Cross-Window Isolation
    # ------------------------------------------------------------------
    fam5 = "determinism_and_isolation"
    if import_ok:
        try:
            r1 = run_determinism_subprocess(args.workspace, args.tiles, order_reversed=False)
            r2 = run_determinism_subprocess(args.workspace, args.tiles, order_reversed=True)
            same_A = (r1["out"]["A"]["hash"] == r2["out"]["A"]["hash"])
            same_A_repeat = (r2["out"]["A"]["hash"] == r2["out"]["A2"]["hash"])
            same_B = (r1["out"]["B"]["hash"] == r2["out"]["B"]["hash"])
            no_stdout = (r1["stdout_len"] == 0 and r2["stdout_len"] == 0)
            record(fam5, "fresh_worker_and_interleaving_A", same_A and same_A_repeat,
                   "ok" if (same_A and same_A_repeat) else "non-deterministic or stateful on Window A")
            record(fam5, "fresh_worker_and_interleaving_B", same_B,
                   "ok" if same_B else "non-deterministic or stateful on Window B")
            record(fam5, "fresh_worker_no_stdout", no_stdout,
                   "ok" if no_stdout else f"stdout_lens=({r1['stdout_len']},{r2['stdout_len']})")
        except Exception as exc:
            record(fam5, "fresh_worker_determinism_probe", False, f"exception: {exc}")
    else:
        record(fam5, "skipped_due_to_import_failure", False, "import failed")

    # ------------------------------------------------------------------
    # Families 6-9: Four Acquisition Regimes x 140 Real Nanopore Windows
    # ------------------------------------------------------------------
    all_window_errs = []
    regime_means = {}
    quality_all_exact_and_valid = True

    if import_ok:
        suite = generate_quality_suite(args.tiles, per_regime=140)
        for reg in range(4):
            fam_reg = REGIME_NAMES[reg]
            reg_errs = []
            exact_fail = 0
            rep_fail = 0
            exc_fail = 0
            stdout_fail = 0
            first_err_msg = ""

            for win_id, obs, pos, paths, depths, k in suite[reg]:
                try:
                    call_buf = io.StringIO()
                    with contextlib.redirect_stdout(call_buf):
                        g_got, c_got, Z_got, ids_got = pipeline_mod.evaluate(obs, pos, paths, depths, k)
                    if len(call_buf.getvalue()) != 0:
                        stdout_fail += 1
                        if not first_err_msg:
                            first_err_msg = f"{win_id}: stdout leaked"
                    ref_g, ref_c = ref_decode_pipeline(obs, pos, paths, depths)
                    ref_Z, ref_X = ref_diagnostics_and_protocols(ref_g, ref_c, depths, lev_obj)

                    exact_ok = (
                        g_got.shape == ref_g.shape
                        and np.array_equal(g_got, ref_g)
                        and c_got.shape == ref_c.shape
                        and np.isfinite(c_got).all()
                        and float(np.max(np.abs(c_got - ref_c))) <= 1e-8
                        and Z_got.shape == ref_Z.shape
                        and np.isfinite(Z_got).all()
                        and float(np.max(np.abs(Z_got - ref_Z))) <= 1e-8
                    )
                    if not exact_ok:
                        exact_fail += 1
                        if not first_err_msg:
                            first_err_msg = f"{win_id}: exactness failure"

                    N = len(paths)
                    ids_ok, ids_msg = validate_ids_basic(ids_got, N, k)
                    if ids_ok:
                        rep_ok, rep_msg = validate_archive_representation(ids_got, paths)
                    else:
                        rep_ok, rep_msg = False, ids_msg

                    if not rep_ok:
                        rep_fail += 1
                        if not first_err_msg:
                            first_err_msg = f"{win_id}: {rep_msg}"
                        reg_errs.append(np.full(4, np.nan))
                    else:
                        errs = compute_window_block_errors(ref_X, ids_got, obs.shape[0])
                        reg_errs.append(errs)
                except Exception as exc:
                    exc_fail += 1
                    if not first_err_msg:
                        first_err_msg = f"{win_id}: exception {exc}"
                    reg_errs.append(np.full(4, np.nan))

            reg_errs_arr = np.asarray(reg_errs, dtype=np.float64)
            windows_ok = (exact_fail == 0 and rep_fail == 0 and exc_fail == 0 and stdout_fail == 0)
            if not windows_ok:
                quality_all_exact_and_valid = False
            record(
                fam_reg,
                "windows_exactness_and_3cap_representation",
                windows_ok,
                "140/140 ok" if windows_ok else f"exact_fail={exact_fail} rep_fail={rep_fail} exc_fail={exc_fail} stdout_fail={stdout_fail} ({first_err_msg})",
            )

            if np.isfinite(reg_errs_arr).all():
                rm = reg_errs_arr.mean(axis=0)
                regime_means[fam_reg] = [float(x) for x in rm]
                all_window_errs.append(reg_errs_arr)
                for b in range(4):
                    val = float(rm[b])
                    ceil = float(REGIME_CEILINGS[b])
                    headroom = (ceil - val) / ceil * 100.0
                    record(
                        fam_reg,
                        f"ceiling_{BLOCK_NAMES[b]}",
                        val <= ceil,
                        f"mean={val:.6f} ceil={ceil:.6f} headroom={headroom:.2f}%",
                    )
            else:
                regime_means[fam_reg] = None
                for b in range(4):
                    record(fam_reg, f"ceiling_{BLOCK_NAMES[b]}", False, "invalid windows prevented scoring")
    else:
        for reg in range(4):
            record(REGIME_NAMES[reg], "skipped_due_to_import_failure", False, "import failed")

    # ------------------------------------------------------------------
    # Family 10: Pooled 560-Window SLA & Peak Memory Budget
    # ------------------------------------------------------------------
    fam10 = "pooled_sla_and_resource_budget"
    if len(all_window_errs) == 4 and quality_all_exact_and_valid:
        pooled_arr = np.vstack(all_window_errs)
        pooled_mean = pooled_arr.mean(axis=0)
        metrics["pooled_means"] = {BLOCK_NAMES[b]: float(pooled_mean[b]) for b in range(4)}
        metrics["pooled_headroom_pct"] = {
            BLOCK_NAMES[b]: float((POOLED_CEILINGS[b] - pooled_mean[b]) / POOLED_CEILINGS[b] * 100.0)
            for b in range(4)
        }
        for b in range(4):
            val = float(pooled_mean[b])
            ceil = float(POOLED_CEILINGS[b])
            hr = (ceil - val) / ceil * 100.0
            record(fam10, f"pooled_ceiling_{BLOCK_NAMES[b]}", val <= ceil,
                   f"mean={val:.6f} ceil={ceil:.6f} headroom={hr:.2f}%")
    else:
        metrics["pooled_means"] = None
        for b in range(4):
            record(fam10, f"pooled_ceiling_{BLOCK_NAMES[b]}", False, "quality suite incomplete or invalid")

    peak_total, peak_rss, peak_cuda = get_peak_memory_bytes()
    metrics["peak_memory_bytes"] = peak_total
    metrics["peak_rss_bytes"] = peak_rss
    metrics["peak_cuda_bytes"] = peak_cuda
    metrics["regime_means"] = regime_means
    metrics["elapsed_sec"] = round(time.monotonic() - t_start, 3)

    record(
        fam10,
        "peak_memory_under_3GiB",
        peak_total < MEM_LIMIT_BYTES,
        f"peak={peak_total / (1024 ** 2):.1f} MiB (rss={peak_rss / (1024 ** 2):.1f}, cuda={peak_cuda / (1024 ** 2):.1f})",
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results_obj = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "metrics": metrics,
        "cases": cases,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    with open(args.results, "w", encoding="utf-8") as f:
        json.dump(results_obj, f, indent=2)
    with open(args.reward, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"VERIFIER_SUMMARY total={total} pass={passed} fail={failed} reward={reward:.1f} elapsed={metrics['elapsed_sec']}s", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        # Fallback safe write if args were provided
        try:
            idx_res = sys.argv.index("--results") + 1
            idx_rew = sys.argv.index("--reward") + 1
            os.makedirs(os.path.dirname(os.path.abspath(sys.argv[idx_res])), exist_ok=True)
            with open(sys.argv[idx_res], "w", encoding="utf-8") as f:
                json.dump({"counts": {"total": 1, "pass": 0, "fail": 1}, "error": str(exc), "families": {}, "cases": []}, f, indent=2)
            with open(sys.argv[idx_rew], "w", encoding="utf-8") as f:
                f.write("0.0\n")
        except Exception:
            pass
        sys.exit(0)
