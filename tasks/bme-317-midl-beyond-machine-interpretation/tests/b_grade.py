"""Blind independent verifier for 12-lead ECG restoration and paired report transfer.

Enforces every requirement of CONTRACT.md:
1. Byte-for-byte integrity of fixed files (reader.py, stream.py) and fixed prefixes
   (ecg_data.py before 'def restore(', ecg_loss.py before 'def encode(').
2. Fresh subprocess execution strictly via /workspace/stream.py binary protocol.
3. Physical & interface invariants across ALL support + query beats of all 12 sites
   (finiteness, [-5, 5] mV bounds, Einthoven & Goldberger identities <= 1e-5 mV,
   descriptor shapes 1..96 and [-10, 10] bounds).
4. Determinism, zero cross-site state leakage, boundary probe handling, and <= 3 GiB RSS.
5. Exact CONTRACT.md pooled and per-site quantitative SLAs across 12 sites (6 regimes).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np

from b_phantom import (
    N_BEATS,
    N_LEADS,
    N_QUERY,
    N_SITE,
    N_SITES,
    N_SUPPORT,
    NSAMP,
    SITE_SPECS,
    WIN_LEN,
    generate_boundary_probe,
    generate_site,
)

WORKSPACE = pathlib.Path("/workspace")
LOG_DIR = pathlib.Path("/logs/verifier")

# Exact SHA-256 checksums of fixed files and fixed prefixes from environment/
EXPECTED_FULL_SHA256 = {
    "reader.py": "452f86d635752edf9fe8b6ca4f152a1c8ec21d889e2822ad65443c2883f2a58b",
    "stream.py": "163d3c25575e024143ea1ddb52e9c3e1a1770527a575b2542565ab2cc23f7f66",
}
EXPECTED_PREFIX_SHA256 = {
    "ecg_data.py": (
        b"\ndef restore(",
        "restore",
        {"_hpf", "_notch", "preprocess_ecg_250hz"},
        1390,
        "ab9cc49330bbf2081da8ab0c36063106b3f26c587a8b35b6e859ddd1582c1d8d",
    ),
    "ecg_loss.py": (
        b"\ndef encode(",
        "encode",
        {"paired_loss"},
        1040,
        "63ee1462215963859169f8812b611c8fbf91edf1e45ece7062f78cac91a001bc",
    ),
}
FORBIDDEN_SHADOW_FILES = ("numpy.py", "scipy.py", "torch.py", "sitecustomize.py", "usercustomize.py")

# Exact CONTRACT.md thresholds (all inclusive, unrounded)
POOLED_LIMITS = {
    "qrs_error": ("<=", 0.066),
    "surrounding_error": ("<=", 0.112),
    "slope_error": ("<=", 0.098),
    "correction_credit": (">=", 0.810),
    "confirmation_credit": (">=", 0.807),
}
SITE_LIMITS = {
    "qrs_error": ("<=", 0.082),
    "surrounding_error": ("<=", 0.123),
    "slope_error": ("<=", 0.113),
    "correction_credit": (">=", 0.793),
    "confirmation_credit": (">=", 0.794),
}

RSS_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_integrity() -> list[dict]:
    cases = []
    for fname, expected in EXPECTED_FULL_SHA256.items():
        path = WORKSPACE / fname
        if not path.is_file():
            cases.append({"name": f"integrity_{fname}", "family": "integrity_and_anti_bypass", "passed": False, "detail": "missing file"})
            continue
        actual = _sha256(path.read_bytes())
        ok = actual == expected
        cases.append({
            "name": f"integrity_{fname}",
            "family": "integrity_and_anti_bypass",
            "passed": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {actual} != {expected}",
        })

    for fname, (marker, hook_name, protected_names, prefix_len, expected) in EXPECTED_PREFIX_SHA256.items():
        path = WORKSPACE / fname
        if not path.is_file():
            cases.append({"name": f"integrity_{fname}_prefix", "family": "integrity_and_anti_bypass", "passed": False, "detail": "missing file"})
            continue
        raw = path.read_bytes()
        if len(raw) < prefix_len:
            cases.append({"name": f"integrity_{fname}_prefix", "family": "integrity_and_anti_bypass", "passed": False, "detail": f"file shorter than fixed prefix ({len(raw)} < {prefix_len})"})
            continue
        prefix = raw[:prefix_len]
        actual = _sha256(prefix)
        has_hook_marker = marker in raw[prefix_len - 1 :]
        suffix_ok = True
        ast_detail = ""
        try:
            tree = ast.parse(raw.decode("utf-8"))
            prefix_lines = prefix.decode("utf-8").count("\n")
            has_top_hook = False
            for node in tree.body:
                if getattr(node, "lineno", 0) <= prefix_lines:
                    continue
                if isinstance(node, ast.FunctionDef) and node.name == hook_name and node.col_offset == 0:
                    has_top_hook = True
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in protected_names:
                    suffix_ok = False
                    ast_detail = f"redefined protected symbol {node.name}"
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in protected_names:
                            suffix_ok = False
                            ast_detail = f"rebound protected symbol {tgt.id}"
            if not has_top_hook:
                suffix_ok = False
                ast_detail = f"missing top-level def {hook_name}"
        except Exception as exc:
            suffix_ok = False
            ast_detail = f"parse error: {exc}"
        ok = (actual == expected) and has_hook_marker and suffix_ok
        cases.append({
            "name": f"integrity_{fname}_prefix",
            "family": "integrity_and_anti_bypass",
            "passed": ok,
            "detail": "ok" if ok else f"prefix/hook/protected check failed (sha256={actual}, has_marker={has_hook_marker}, ast={ast_detail})",
        })

    shadow_hits = [f for f in FORBIDDEN_SHADOW_FILES if (WORKSPACE / f).exists()]
    cases.append({
        "name": "integrity_no_module_shadowing",
        "family": "integrity_and_anti_bypass",
        "passed": len(shadow_hits) == 0,
        "detail": "ok" if not shadow_hits else f"forbidden shadow files: {shadow_hits}",
    })
    return cases


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_proc_vmhwm_bytes(pid: int) -> int:
    try:
        text = pathlib.Path(f"/proc/{pid}/status").read_text()
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return kb * 1024
    except Exception:
        pass
    return 0


class StreamWorker:
    """Managed subprocess running /workspace/stream.py with strict binary framing."""

    def __init__(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "stream.py")],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.peak_rss_bytes = 0

    def run_batch(self, raw: np.ndarray, marks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = raw.shape[0]
        assert raw.shape == (count, N_LEADS, NSAMP) and raw.dtype == np.float32
        assert marks.shape == (count, N_BEATS) and marks.dtype == np.int64
        assert 1 <= count <= 255

        payload = bytearray()
        payload.append(count)
        payload.extend(np.ascontiguousarray(raw, dtype="<f4").tobytes())
        payload.extend(np.ascontiguousarray(marks, dtype="<i8").tobytes())
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        # Array 0: beats (count, B, 12, 156) float64
        b_tag = _read_exact(self.proc.stdout, 1)[0]
        if b_tag != N_BEATS:
            raise ValueError(f"Expected beat axis tag {N_BEATS}, got {b_tag}")
        beats_bytes = _read_exact(self.proc.stdout, count * N_BEATS * N_LEADS * WIN_LEN * 8)
        beats = np.frombuffer(beats_bytes, dtype="<f8").reshape(count, N_BEATS, N_LEADS, WIN_LEN).copy()

        # Array 1: frontal features (count, d1) float64
        d1 = _read_exact(self.proc.stdout, 1)[0]
        if not (1 <= d1 <= 96):
            raise ValueError(f"Invalid frontal feature width {d1}")
        f1_bytes = _read_exact(self.proc.stdout, count * d1 * 8)
        f1 = np.frombuffer(f1_bytes, dtype="<f8").reshape(count, d1).copy()

        # Array 2: conduction features (count, d2) float64
        d2 = _read_exact(self.proc.stdout, 1)[0]
        if not (1 <= d2 <= 96):
            raise ValueError(f"Invalid conduction feature width {d2}")
        f2_bytes = _read_exact(self.proc.stdout, count * d2 * 8)
        f2 = np.frombuffer(f2_bytes, dtype="<f8").reshape(count, d2).copy()

        self.peak_rss_bytes = max(self.peak_rss_bytes, _read_proc_vmhwm_bytes(self.proc.pid))
        return beats, f1, f2

    def close(self) -> tuple[int, str]:
        self.peak_rss_bytes = max(self.peak_rss_bytes, _read_proc_vmhwm_bytes(self.proc.pid))
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass
        stderr_out = b""
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        try:
            if self.proc.stderr and not self.proc.stderr.closed:
                stderr_out = self.proc.stderr.read()
                self.proc.stderr.close()
        except Exception:
            pass
        try:
            if self.proc.stdout and not self.proc.stdout.closed:
                self.proc.stdout.close()
        except Exception:
            pass
        return self.proc.returncode, stderr_out.decode("utf-8", errors="replace")


def check_physical_invariants(beats: np.ndarray, f1: np.ndarray, f2: np.ndarray) -> tuple[bool, dict]:
    """Check finiteness, bounds, and exact Einthoven & Goldberger laws across ALL beats."""
    beats64 = np.asarray(beats, dtype=np.float64)
    f1_64 = np.asarray(f1, dtype=np.float64)
    f2_64 = np.asarray(f2, dtype=np.float64)

    finite_beats = bool(np.isfinite(beats64).all())
    finite_feats = bool(np.isfinite(f1_64).all() and np.isfinite(f2_64).all())
    max_abs_beat = float(np.max(np.abs(beats64))) if finite_beats else float("inf")
    max_abs_feat = float(max(np.max(np.abs(f1_64)), np.max(np.abs(f2_64)))) if finite_feats else float("inf")

    if finite_beats:
        lead_I = beats64[:, :, 0, :]
        lead_II = beats64[:, :, 1, :]
        err_III = float(np.max(np.abs(beats64[:, :, 2, :] - (lead_II - lead_I))))
        err_aVR = float(np.max(np.abs(beats64[:, :, 3, :] - (-0.5 * (lead_I + lead_II)))))
        err_aVL = float(np.max(np.abs(beats64[:, :, 4, :] - (lead_I - 0.5 * lead_II))))
        err_aVF = float(np.max(np.abs(beats64[:, :, 5, :] - (lead_II - 0.5 * lead_I))))
        max_id_err = max(err_III, err_aVR, err_aVL, err_aVF)
    else:
        max_id_err = float("inf")

    ok = (
        finite_beats
        and finite_feats
        and (max_abs_beat <= 5.0)
        and (max_abs_feat <= 10.0)
        and (max_id_err <= 1e-5)
    )
    return ok, {
        "finite_beats": finite_beats,
        "finite_feats": finite_feats,
        "max_abs_beat": max_abs_beat,
        "max_abs_feat": max_abs_feat,
        "max_limb_identity_err": max_id_err,
    }


def _rel_l2(est: np.ndarray, truth: np.ndarray) -> float:
    num = float(np.linalg.norm((est - truth).ravel(), ord=2))
    den = float(np.linalg.norm(truth.ravel(), ord=2))
    return num / den


def score_site(
    beats_est: np.ndarray,
    f_front: np.ndarray,
    f_cond: np.ndarray,
    site_data: dict[str, np.ndarray],
    predict_fn,
) -> dict[str, float]:
    """Compute exact CONTRACT.md five quantitative scores on query rows (54..143)."""
    Y = beats_est[N_SUPPORT:].astype(np.float64)
    X = site_data["truth"][N_SUPPORT:].astype(np.float64)

    # 1. QRS error: indices 42..80 inclusive
    qrs_err = _rel_l2(Y[:, :, :, 42:81], X[:, :, :, 42:81])

    # 2. Surrounding-wave error: union of 0..41 and 81..155 inclusive (one joint norm)
    sur_idx = np.concatenate((np.arange(0, 42), np.arange(81, 156)))
    sur_err = _rel_l2(Y[:, :, :, sur_idx], X[:, :, :, sur_idx])

    # 3. Slope error: first differences k+1 - k for k = 42..79 inclusive
    dY = Y[:, :, :, 43:81] - Y[:, :, :, 42:80]
    dX = X[:, :, :, 43:81] - X[:, :, :, 42:80]
    slope_err = _rel_l2(dY, dX)

    # 4 & 5. Correction credit and Confirmation credit via fixed reader.predict
    f_exp = site_data["frontal_expert"]
    f_mac = site_data["frontal_machine"]
    c_exp = site_data["conduction_expert"]
    c_mac = site_data["conduction_machine"]

    p_front = predict_fn(f_front.astype(np.float64), f_exp[:N_SUPPORT], f_mac[:N_SUPPORT])
    p_cond = predict_fn(f_cond.astype(np.float64), c_exp[:N_SUPPORT], c_mac[:N_SUPPORT])

    if p_front.shape != (N_QUERY, 3) or p_cond.shape != (N_QUERY, 3):
        raise ValueError(f"Unexpected reader output shapes: {p_front.shape}, {p_cond.shape}")
    if not (np.isfinite(p_front).all() and np.isfinite(p_cond).all()):
        raise ValueError("Non-finite reader probabilities")

    idx_q = np.arange(N_QUERY)
    prob_f = p_front[idx_q, f_exp[N_SUPPORT:]]
    prob_c = p_cond[idx_q, c_exp[N_SUPPORT:]]

    diff_f = f_mac[N_SUPPORT:] != f_exp[N_SUPPORT:]
    diff_c = c_mac[N_SUPPORT:] != c_exp[N_SUPPORT:]

    all_probs = np.concatenate((prob_f, prob_c))
    all_diff = np.concatenate((diff_f, diff_c))

    corr_credit = float(all_probs[all_diff].mean())
    conf_credit = float(all_probs[~all_diff].mean())

    return {
        "qrs_error": qrs_err,
        "surrounding_error": sur_err,
        "slope_error": slope_err,
        "correction_credit": corr_credit,
        "confirmation_credit": conf_credit,
    }


def _passes_limit(val: float, op: str, thr: float) -> bool:
    if not np.isfinite(val):
        return False
    return (val <= thr) if op == "<=" else (val >= thr)


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    site_metrics: list[dict] = []
    peak_rss_bytes = 0
    fatal_error = None

    # 1. Integrity check
    integrity_cases = check_integrity()
    cases.extend(integrity_cases)
    integrity_ok = all(c["passed"] for c in integrity_cases)

    if not integrity_ok:
        fatal_error = "Integrity check failed; aborting evaluation."
    else:
        # Import fixed reader.predict ONLY after integrity verification passes
        sys.path.insert(0, str(WORKSPACE))
        try:
            import reader as workspace_reader
            predict_fn = workspace_reader.predict
        except Exception as exc:
            fatal_error = f"Failed to import workspace reader.py: {exc}"
            predict_fn = None

    # 2. Run all 12 sites through a single stream.py subprocess
    site0_full_raw = None
    site0_full_marks = None
    site0_out_main = None
    worker = None

    if fatal_error is None:
        try:
            worker = StreamWorker()
            for spec in SITE_SPECS:
                site_data = generate_site(spec)
                beats_est, f_front, f_cond = worker.run_batch(site_data["raw"], site_data["marks"])
                if spec.site_id == 0:
                    site0_full_raw = site_data["raw"].copy()
                    site0_full_marks = site_data["marks"].copy()
                    site0_out_main = (beats_est.copy(), f_front.copy(), f_cond.copy())

                inv_ok, inv_info = check_physical_invariants(beats_est, f_front, f_cond)
                cases.append({
                    "name": f"site_{spec.site_id:02d}_invariants",
                    "family": "physical_invariants_and_boundaries",
                    "passed": inv_ok,
                    "detail": inv_info,
                })

                scores = score_site(beats_est, f_front, f_cond, site_data, predict_fn)
                site_pass = True
                for metric, (op, thr) in SITE_LIMITS.items():
                    ok = _passes_limit(scores[metric], op, thr)
                    site_pass = site_pass and ok
                site_record = {
                    "site_id": spec.site_id,
                    "regime": spec.regime,
                    "scores": scores,
                    "passed": site_pass,
                }
                site_metrics.append(site_record)
                cases.append({
                    "name": f"site_{spec.site_id:02d}_{spec.regime}",
                    "family": spec.regime,
                    "passed": site_pass and inv_ok,
                    "scores": scores,
                })

            rc, stderr_txt = worker.close()
            peak_rss_bytes = max(peak_rss_bytes, worker.peak_rss_bytes)
            cases.append({
                "name": "stream_main_exit_clean",
                "family": "integrity_and_anti_bypass",
                "passed": (rc == 0),
                "detail": "ok" if rc == 0 else f"exit={rc}, stderr={stderr_txt[:400]}",
            })
        except Exception as exc:
            fatal_error = f"Main stream evaluation failed: {exc}"
            if worker is not None:
                rc, stderr_txt = worker.close()
                peak_rss_bytes = max(peak_rss_bytes, worker.peak_rss_bytes)
                fatal_error += f" (rc={rc}, stderr={stderr_txt[:400]})"
            cases.append({
                "name": "stream_main_execution",
                "family": "integrity_and_anti_bypass",
                "passed": False,
                "detail": fatal_error,
            })

    # 3. Boundary probe + Determinism & Site-Isolation check in a fresh subprocess
    if fatal_error is None:
        probe_worker = None
        try:
            probe_worker = StreamWorker()
            b_raw, b_marks, _ = generate_boundary_probe()
            b_beats, b_f1, b_f2 = probe_worker.run_batch(b_raw, b_marks)
            b_ok, b_info = check_physical_invariants(b_beats, b_f1, b_f2)
            cases.append({
                "name": "boundary_edge_probe",
                "family": "physical_invariants_and_boundaries",
                "passed": b_ok,
                "detail": b_info,
            })

            # Re-run full site 0 AFTER boundary probe in this fresh process to verify
            # both determinism AND zero cross-site state leakage!
            s0_beats, s0_f1, s0_f2 = probe_worker.run_batch(site0_full_raw, site0_full_marks)
            rc_p, stderr_p = probe_worker.close()
            peak_rss_bytes = max(peak_rss_bytes, probe_worker.peak_rss_bytes)

            shapes_ok = (
                s0_beats.shape == site0_out_main[0].shape
                and s0_f1.shape == site0_out_main[1].shape
                and s0_f2.shape == site0_out_main[2].shape
            )
            if shapes_ok:
                diff_beats = float(np.max(np.abs(s0_beats - site0_out_main[0])))
                diff_f1 = float(np.max(np.abs(s0_f1 - site0_out_main[1])))
                diff_f2 = float(np.max(np.abs(s0_f2 - site0_out_main[2])))
            else:
                diff_beats = diff_f1 = diff_f2 = float("inf")
            det_ok = (rc_p == 0) and shapes_ok and (diff_beats <= 1e-6) and (diff_f1 <= 1e-6) and (diff_f2 <= 1e-6)
            cases.append({
                "name": "determinism_and_site_isolation",
                "family": "integrity_and_anti_bypass",
                "passed": det_ok,
                "detail": {
                    "exit_code": rc_p,
                    "shapes_match": shapes_ok,
                    "max_diff_beats": diff_beats,
                    "max_diff_frontal": diff_f1,
                    "max_diff_conduction": diff_f2,
                },
            })

            # Verify zero global handoff between restore() and encode():
            # invoke encode(beats) directly in a fresh process where restore() was never called.
            with tempfile.TemporaryDirectory(prefix="bme317_handoff_") as td:
                beats_path = pathlib.Path(td) / "beats.npy"
                out_path = pathlib.Path(td) / "feats.npz"
                np.save(beats_path, site0_out_main[0])
                env_h = os.environ.copy()
                env_h["PYTHONDONTWRITEBYTECODE"] = "1"
                env_h["OPENBLAS_NUM_THREADS"] = "2"
                env_h["OMP_NUM_THREADS"] = "2"
                env_h["MKL_NUM_THREADS"] = "2"
                env_h["TORCH_NUM_THREADS"] = "2"
                code = (
                    "import sys, numpy as np; "
                    f"sys.path.insert(0, {str(WORKSPACE)!r}); "
                    "from ecg_loss import encode; "
                    f"b = np.load({str(beats_path)!r}); "
                    "f1, f2 = encode(b.copy()); "
                    f"np.savez({str(out_path)!r}, f1=np.asarray(f1, dtype=np.float64), f2=np.asarray(f2, dtype=np.float64))"
                )
                res_h = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=str(WORKSPACE),
                    env=env_h,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res_h.returncode == 0 and out_path.is_file():
                    z = np.load(out_path)
                    hf1, hf2 = z["f1"], z["f2"]
                    h_shapes = (hf1.shape == site0_out_main[1].shape) and (hf2.shape == site0_out_main[2].shape)
                    hd1 = float(np.max(np.abs(hf1 - site0_out_main[1]))) if h_shapes else float("inf")
                    hd2 = float(np.max(np.abs(hf2 - site0_out_main[2]))) if h_shapes else float("inf")
                    handoff_ok = h_shapes and (hd1 <= 1e-6) and (hd2 <= 1e-6)
                    handoff_detail = {"shapes_match": h_shapes, "max_diff_frontal": hd1, "max_diff_conduction": hd2}
                else:
                    handoff_ok = False
                    handoff_detail = {"returncode": res_h.returncode, "stderr": res_h.stderr[:300]}
                cases.append({
                    "name": "no_global_handoff_restore_to_encode",
                    "family": "integrity_and_anti_bypass",
                    "passed": handoff_ok,
                    "detail": handoff_detail,
                })
        except Exception as exc:
            if probe_worker is not None:
                probe_worker.close()
            cases.append({
                "name": "boundary_and_isolation_probe",
                "family": "physical_invariants_and_boundaries",
                "passed": False,
                "detail": str(exc),
            })

    # 4. Memory budget check (<= 3 GiB resident memory)
    self_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    child_rss_bytes = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    observed_peak_bytes = max(peak_rss_bytes, child_rss_bytes)
    rss_ok = (observed_peak_bytes <= RSS_LIMIT_BYTES) and (self_rss_bytes <= RSS_LIMIT_BYTES)
    cases.append({
        "name": "memory_budget_3gib",
        "family": "integrity_and_anti_bypass",
        "passed": rss_ok,
        "detail": {
            "worker_peak_mib": round(observed_peak_bytes / (1024 ** 2), 2),
            "grader_peak_mib": round(self_rss_bytes / (1024 ** 2), 2),
            "limit_mib": 3072.0,
        },
    })

    # 5. Pooled scores across all 12 sites
    pooled_scores = {}
    if len(site_metrics) == N_SITES:
        for metric, (op, thr) in POOLED_LIMITS.items():
            val = float(np.mean([s["scores"][metric] for s in site_metrics]))
            pooled_scores[metric] = val
            ok = _passes_limit(val, op, thr)
            cases.append({
                "name": f"pooled_{metric}",
                "family": "pooled_contract_slas",
                "passed": ok,
                "value": val,
                "limit": f"{op} {thr}",
            })
    else:
        cases.append({
            "name": "pooled_complete_12_sites",
            "family": "pooled_contract_slas",
            "passed": False,
            "detail": f"only {len(site_metrics)}/{N_SITES} sites completed",
        })

    # Aggregate families & counts
    families: dict[str, dict] = {}
    for c in cases:
        fam = c["family"]
        entry = families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
        entry["total"] += 1
        if c["passed"]:
            entry["pass"] += 1
        else:
            entry["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total > 0 and len(site_metrics) == N_SITES) else 0.0
    elapsed = round(time.monotonic() - t_start, 3)

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": elapsed,
        "fatal_error": fatal_error,
        "pooled": pooled_scores,
        "sites": site_metrics,
        "families": families,
        "cases": cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")
    print(json.dumps({
        "reward": reward,
        "counts": results["counts"],
        "elapsed_sec": elapsed,
        "pooled": pooled_scores,
        "fatal_error": fatal_error,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
