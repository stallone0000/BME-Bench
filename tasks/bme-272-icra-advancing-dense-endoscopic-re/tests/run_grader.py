"""Rolling-shutter hidden verifier for bme-272-icra-advancing-dense-endoscopic-re.

Implements all contract, physical, anti-bypass, determinism, boundary, pooled
and worst-regime SLAs strictly from CONTRACT.md.
"""
import hashlib
import json
import os
import pickle
import pwd
import signal
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
TRUSTED_DIR = os.path.join(TESTS_DIR, "trusted_pipeline")
WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier")
INNER_TIMEOUT_SEC = float(os.environ.get("BME_INNER_TIMEOUT_SEC", "540.0"))
MAX_RSS_MB = 3072.0  # 3 GiB total budget per CONTRACT.md

sys.path.insert(0, TRUSTED_DIR)
sys.path.insert(0, TESTS_DIR)
from renderer import render  # noqa: E402
from synth_endoscope import generate_suite, H_EVAL, W_EVAL, N_FRAMES  # noqa: E402

# Frozen public file SHA-256 hashes from PUBLIC-HANDOFF.md
FROZEN_PIPELINE_SHA256 = {
    "CONTRACT.md": "a005fd93f8004f555861564dc5a57ae354faf63db9202c8fcbbe990ba522ca9d",
    "engine.py": "c216597362495158dc15148ba864a8bb20677b9e996f96a24c7659d8e9ecab3b",
    "geometry.py": "afbcb0ad72720a39baab87d936ecf1b856d18fae53d5d46f4544247e16abb954",
    "renderer.py": "4397e6a160ed3e9b7943966e85c8f5b03840db88887d0a337f9ffc4325475029",
    "smoke.py": "51e27b800ab3596b4e2a255dc3aaaa71f79b34d16d47a3d8fdd60611ba14bab9",
}
STARTER_SUBMISSION_SHA256 = {
    "tracking.py": "e46ac11a1e452f5dbaff814157e2ed676ecd17fc4d3878fcd2c4f310c5bdd7e7",
    "mapping.py": "a90ba98c911d8722385421fefe51ab9fd3c6016495e02ce2bdf3ca8107db9aa6",
}

# Exact CONTRACT.md thresholds (no rounding precedes comparisons)
POOLED_LIMITS = {
    "scan_mm": 0.0575,
    "position_mm": 0.204,
    "rotation_deg": 0.303,
    "depth_mm": 0.032,
    "normal_deg": 0.975,
    "color": 0.00475,
}
REGIME_LIMITS = {
    "scan_mm": 0.067,
    "position_mm": 0.24,
    "rotation_deg": 0.35,
    "depth_mm": 0.0415,
    "normal_deg": 1.145,
    "color": 0.00515,
}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _send_obj(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(data))
    buf = memoryview(hdr + data)
    sent = 0
    while sent < len(buf):
        n = os.write(fd, buf[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker pipe closed")
        sent += n


def _read_exact(fd, n, deadline):
    import select
    chunks = []
    rem = n
    while rem > 0:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Inner suite timeout exceeded")
        r, _, _ = select.select([fd], [], [], min(left, 1.0))
        if not r:
            continue
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_obj(fd, deadline):
    hdr = _read_exact(fd, 8, deadline)
    if hdr is None:
        return None
    (size,) = struct.unpack("<Q", hdr)
    payload = _read_exact(fd, size, deadline)
    if payload is None:
        raise EOFError("Worker exited mid-message")
    return pickle.loads(payload)


class IsolatedWorker:
    """Runs candidate tracking.py + mapping.py in a clean temp dir as nobody."""

    def __init__(self, workspace_dir):
        self.workspace_dir = workspace_dir
        self.tmpdir = None
        self.proc = None
        self.req_w = None
        self.resp_r = None
        self.stdout_bytes = b""
        self.stderr_text = ""

    def start(self, deadline):
        self.tmpdir = tempfile.mkdtemp(prefix="bme272_eval_", dir="/tmp")
        os.chmod(self.tmpdir, 0o755)
        for name in ("engine.py", "geometry.py", "renderer.py"):
            dst = os.path.join(self.tmpdir, name)
            shutil.copy2(os.path.join(TRUSTED_DIR, name), dst)
            os.chmod(dst, 0o644)
        for name in ("tracking.py", "mapping.py"):
            dst = os.path.join(self.tmpdir, name)
            shutil.copy2(os.path.join(self.workspace_dir, name), dst)
            os.chmod(dst, 0o644)
        harness_dst = os.path.join(self.tmpdir, "_worker_harness.py")
        shutil.copy2(os.path.join(TESTS_DIR, "worker_harness.py"), harness_dst)
        os.chmod(harness_dst, 0o644)

        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        self.req_w = req_w
        self.resp_r = resp_r

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.tmpdir,
            "TMPDIR": self.tmpdir,
            "PYTHONHASHSEED": "0",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NVIDIA_VISIBLE_DEVICES": "void",
        }

        preexec = None
        if os.geteuid() == 0:
            pw = pwd.getpwnam("nobody")

            def _drop_privs():
                os.setgid(pw.pw_gid)
                os.setuid(pw.pw_uid)
                os.umask(0o022)

            preexec = _drop_privs

        cmd = [sys.executable, "-B", harness_dst, str(req_r), str(resp_w), self.tmpdir]
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.tmpdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(req_r, resp_w),
            preexec_fn=preexec,
        )
        os.close(req_r)
        os.close(resp_w)

        hello = _recv_obj(self.resp_r, deadline)
        if hello is None or not hello.get("ok"):
            stderr_msg = ""
            if self.proc is not None:
                try:
                    _, err = self.proc.communicate(timeout=2.0)
                    stderr_msg = (err or b"").decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            err = hello.get("traceback", "Worker failed to start") if hello else f"Worker crashed on startup: {stderr_msg[:400]}"
            raise RuntimeError(err)
        return hello

    def run_burst(self, burst, deadline):
        _send_obj(self.req_w, {
            "cmd": "run_burst",
            "depth": burst["depth_obs"],
            "rgb": burst["rgb_obs"],
            "K": burst["K"],
            "prior": burst["prior"],
        })
        resp = _recv_obj(self.resp_r, deadline)
        if resp is None:
            raise RuntimeError("Worker terminated unexpectedly during burst")
        return resp

    def close(self):
        try:
            if self.req_w is not None:
                try:
                    _send_obj(self.req_w, {"cmd": "exit"})
                except Exception:
                    pass
                try:
                    os.close(self.req_w)
                except OSError:
                    pass
                self.req_w = None
            if self.resp_r is not None:
                try:
                    os.close(self.resp_r)
                except OSError:
                    pass
                self.resp_r = None
            if self.proc is not None:
                try:
                    out, err = self.proc.communicate(timeout=5.0)
                    self.stdout_bytes = out or b""
                    self.stderr_text = (err or b"").decode("utf-8", errors="replace")
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    out, err = self.proc.communicate()
                    self.stdout_bytes = out or b""
                    self.stderr_text = (err or b"").decode("utf-8", errors="replace")
                self.proc = None
        finally:
            if self.tmpdir and os.path.isdir(self.tmpdir):
                shutil.rmtree(self.tmpdir, ignore_errors=True)
                self.tmpdir = None


def check_physical_invariants(poses, depth, rgb, scan):
    """Verify every numerical & physical constraint in CONTRACT.md."""
    errors = []
    for name, arr, shape in (("poses", poses, (N_FRAMES, 4, 4)),
                             ("scan", scan, (N_FRAMES, 2, 3)),
                             ("depth", depth, (H_EVAL, W_EVAL)),
                             ("rgb", rgb, (H_EVAL, W_EVAL, 3))):
        if not isinstance(arr, np.ndarray) or arr.shape != shape or arr.dtype.kind != "f":
            errors.append(f"{name}: invalid type/shape")
            return errors
        if not np.isfinite(arr).all():
            errors.append(f"{name}: non-finite values")
            return errors

    if np.max(np.abs(poses[0] - np.eye(4))) > 1e-5:
        errors.append(f"pose[0] != I (max err {np.max(np.abs(poses[0] - np.eye(4))):.2e})")

    if np.max(np.abs(scan[0])) > 1e-5 or np.max(np.abs(scan)) > 2.0:
        errors.append("scan reference or bounds")
    # Increasing read time must not overtake the moving projection.
    for phase in (-1., 1.):
        velocity = scan[:, 0] + 2 * phase * scan[:, 1]
        if np.max(np.linalg.norm(velocity, axis=1)) > 4.:
            errors.append("scan speed bound")

    eye3 = np.eye(3)
    for t in range(N_FRAMES):
        T = poses[t]
        if np.max(np.abs(T[3] - np.array([0.0, 0.0, 0.0, 1.0]))) > 1e-5:
            errors.append(f"pose[{t}] last row != (0,0,0,1)")
        R = T[:3, :3]
        tv = T[:3, 3]
        if np.max(np.abs(R)) > 1.001:
            errors.append(f"pose[{t}] |R| > 1.001 ({np.max(np.abs(R)):.4f})")
        ortho = np.max(np.abs(R @ R.T - eye3))
        if ortho > 1e-5:
            errors.append(f"pose[{t}] R R^T != I ({ortho:.2e})")
        det = np.linalg.det(R)
        if abs(det - 1.0) > 1e-5:
            errors.append(f"pose[{t}] det(R) != 1 ({det:.6f})")
        if np.min(tv) < -10.0 or np.max(tv) > 10.0:
            errors.append(f"pose[{t}] translation out of [-10,10]: [{np.min(tv):.3f}, {np.max(tv):.3f}]")

    if np.min(depth) < 18.0 or np.max(depth) > 65.0:
        errors.append(f"depth out of [18,65]: [{np.min(depth):.3f}, {np.max(depth):.3f}]")
    if np.min(rgb) < 0.0 or np.max(rgb) > 1.0:
        errors.append(f"rgb out of [0,1]: [{np.min(rgb):.4f}, {np.max(rgb):.4f}]")

    return errors


def score_burst(poses_pred, depth_pred, rgb_pred, burst, scan):
    """Compute the exact 6 CONTRACT.md error metrics and check render mass >= 0.1."""
    poses_gt = burst["poses_gt"]
    pos_errs = []
    rot_errs = []
    for t in range(1, N_FRAMES):
        R_p, t_p = poses_pred[t, :3, :3], poses_pred[t, :3, 3]
        R_g, t_g = poses_gt[t, :3, :3], poses_gt[t, :3, 3]
        c_diff = -R_p.T @ t_p + R_g.T @ t_g
        pos_errs.append(float(np.linalg.norm(c_diff)))
        cos_ang = np.clip((np.trace(R_p @ R_g.T) - 1.0) * 0.5, -1.0, 1.0)
        rot_errs.append(float(np.degrees(np.arccos(cos_ang))))

    pred_view, pred_mass = render(depth_pred, rgb_pred, burst["K"], burst["query"])
    gt_view, gt_mass = render(burst["depth_gt"], burst["rgb_gt"], burst["K"], burst["query"])

    sl = (slice(6, H_EVAL - 6), slice(6, W_EVAL - 6))
    min_mass = float(np.min(pred_mass[sl]))
    if min_mass < 0.1:
        return None, f"Rendered mass below 0.1 at scored pixel: min={min_mass:.5f}"

    pv = pred_view[sl]
    gv = gt_view[sl]
    depth_rmse = float(np.sqrt(np.mean((pv[..., 0] - gv[..., 0]) ** 2)))
    dots = np.clip(np.sum(pv[..., 1:4] * gv[..., 1:4], axis=-1), -1.0, 1.0)
    normal_mae = float(np.mean(np.degrees(np.arccos(dots))))
    color_rmse = float(np.sqrt(np.mean((pv[..., 4:7] - gv[..., 4:7]) ** 2)))

    phase = np.linspace(-1., 1., H_EVAL)
    delta = np.column_stack([phase, phase**2]) @ (scan[1:] - burst['scan_gt'][1:])
    return {
        "scan_mm": float(np.linalg.norm(delta, axis=2).mean()),
        "position_mm": float(np.mean(pos_errs)),
        "rotation_deg": float(np.mean(rot_errs)),
        "depth_mm": depth_rmse,
        "normal_deg": normal_mae,
        "color": color_rmse,
        "min_mass": min_mass,
    }, None


def main():
    t0 = time.monotonic()
    deadline = t0 + INNER_TIMEOUT_SEC
    os.makedirs(LOG_DIR, exist_ok=True)

    cases = []
    families = {}

    def add_case(family, case_id, passed, detail=""):
        cases.append({
            "family": family,
            "id": case_id,
            "passed": bool(passed),
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity, Untouched-Starter Rejection & Anti-Bypass
    # ------------------------------------------------------------------
    integrity_ok = True
    for fname, expected_sha in FROZEN_PIPELINE_SHA256.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        if not os.path.isfile(fpath) or os.path.islink(fpath):
            add_case("F01_integrity_and_antibypass", f"frozen_{fname}", False,
                     f"{fname} missing or symlink")
            integrity_ok = False
        else:
            actual = _sha256_file(fpath)
            ok = (actual == expected_sha)
            add_case("F01_integrity_and_antibypass", f"frozen_{fname}", ok,
                     "ok" if ok else f"sha256 mismatch: {actual[:12]} != {expected_sha[:12]}")
            if not ok:
                integrity_ok = False

    for fname, starter_sha in STARTER_SUBMISSION_SHA256.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        if not os.path.exists(fpath) or os.path.islink(fpath) or not stat.S_ISREG(os.lstat(fpath).st_mode):
            add_case("F01_integrity_and_antibypass", f"submission_{fname}_regular", False,
                     f"{fname} missing or not regular file")
            integrity_ok = False
            continue
        actual = _sha256_file(fpath)
        ok = (actual != starter_sha)
        add_case("F01_integrity_and_antibypass", f"submission_{fname}_modified", ok,
                 "modified" if ok else f"{fname} is untouched starter")
        if not ok:
            integrity_ok = False

    # Generate independent hidden test suite (96 bursts + 3 boundary bursts)
    # Blind unseen master seed rotated independently by Role B for Round 1
    suite, boundaries = generate_suite(master_seed=2026123201)

    peak_rss_mb = 0.0
    regime_metrics = {}
    pooled_metrics = {}
    saved_for_det = {}  # (regime_idx, burst_idx) -> (poses, depth, rgb)

    if integrity_ok:
        worker = IsolatedWorker(WORKSPACE_DIR)
        active_workers = [worker]

        def _handle_sigterm(signum, frame):
            for w in list(active_workers):
                try:
                    w.close()
                except Exception:
                    pass
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, _handle_sigterm)
        try:
            hello = worker.start(deadline)
            peak_rss_mb = max(peak_rss_mb, float(hello.get("peak_rss_mb", 0.0)))
            mod_paths = hello.get("mod_paths", {})
            in_tmpdir = all(os.path.realpath(p).startswith(os.path.realpath(worker.tmpdir))
                            for p in mod_paths.values())
            add_case("F01_integrity_and_antibypass", "isolated_pipeline_import", in_tmpdir,
                     "imports isolated to trusted temp dir" if in_tmpdir else f"unexpected paths: {mod_paths}")

            # ----------------------------------------------------------
            # Run 6 Regimes x 16 Bursts = 96 Bursts
            # ----------------------------------------------------------
            inv_failures = []
            render_failures = []
            exec_failures = []

            cutoff = None
            for r_idx, (r_name, bursts) in enumerate(suite):
                r_scores = []
                for b_idx, burst in enumerate(bursts):
                    resp = worker.run_burst(burst, deadline)
                    peak_rss_mb = max(peak_rss_mb, float(resp.get("peak_rss_mb", 0.0)))
                    if not resp.get("ok"):
                        exec_failures.append(f"{r_name}[{b_idx}]: {resp.get('error')}")
                        continue

                    poses_p = resp["final_poses"]
                    depth_p = resp["depth"]
                    rgb_p = resp["rgb"]

                    errs = check_physical_invariants(poses_p, depth_p, rgb_p, resp["scan"])
                    if errs:
                        inv_failures.append(f"{r_name}[{b_idx}]: {'; '.join(errs)}")
                        continue

                    sc, mass_err = score_burst(poses_p, depth_p, rgb_p, burst, resp["scan"])
                    if mass_err is not None:
                        render_failures.append(f"{r_name}[{b_idx}]: {mass_err}")
                        continue

                    r_scores.append(sc)
                    # Keep 4 bursts across distinct regimes for determinism & order-isolation check
                    if (r_idx, b_idx) in ((0, 0), (3, 2), (1, 9), (2, 12)):
                        saved_for_det[(r_idx, b_idx)] = (poses_p.copy(), depth_p.copy(), rgb_p.copy(), resp["scan"].copy())

                if len(r_scores) == len(bursts):
                    regime_metrics[r_name] = {
                        k: float(np.mean([s[k] for s in r_scores]))
                        for k in POOLED_LIMITS.keys()
                    }
                    regime_metrics[r_name]["min_mass"] = float(min(s["min_mass"] for s in r_scores))

                # Nonnegative errors. Even perfect remaining bursts could
                # not meet the pooled ceiling once this lower bound exceeds it.
                if 4 <= len(regime_metrics) < len(suite):
                    for k, limit in POOLED_LIMITS.items():
                        bound = sum(v[k] for v in regime_metrics.values()) / len(suite)
                        if bound > limit:
                            cutoff = f"{k} lower bound {bound:.8f} > {limit} after {r_idx+1} regimes"
                            break
                    if cutoff:
                        break
            if cutoff:
                add_case("F05_pooled_accuracy_sla", "irreversible_pooled_failure", False, cutoff)
            add_case("F02_interface_and_physical_invariants", "all_96_bursts_executed",
                     not cutoff and len(exec_failures) == 0,
                     cutoff or ("96/96 executed cleanly" if not exec_failures else "; ".join(exec_failures[:5])))
            add_case("F02_interface_and_physical_invariants", "all_96_bursts_physical_bounds",
                     len(inv_failures) == 0 and len(exec_failures) == 0,
                     "all poses SE(3), depth [18,65], rgb [0,1]" if not inv_failures else "; ".join(inv_failures[:5]))
            add_case("F02_interface_and_physical_invariants", "all_96_bursts_render_mass",
                     len(render_failures) == 0 and len(exec_failures) == 0,
                     "all scored pixels mass >= 0.1" if not render_failures else "; ".join(render_failures[:5]))

            # ----------------------------------------------------------
            # Family 4: Boundary & Numerical Stability Bursts
            # ----------------------------------------------------------
            for bname, b_burst in boundaries:
                resp = worker.run_burst(b_burst, deadline)
                peak_rss_mb = max(peak_rss_mb, float(resp.get("peak_rss_mb", 0.0)))
                if not resp.get("ok"):
                    add_case("F04_boundary_and_stability", bname, False, resp.get("error", "failed"))
                    continue
                errs = check_physical_invariants(resp["final_poses"], resp["depth"], resp["rgb"], resp["scan"])
                if errs:
                    add_case("F04_boundary_and_stability", bname, False, "; ".join(errs))
                    continue
                sc, mass_err = score_burst(resp["final_poses"], resp["depth"], resp["rgb"], b_burst, resp["scan"])
                if mass_err is not None:
                    add_case("F04_boundary_and_stability", bname, False, mass_err)
                else:
                    add_case("F04_boundary_and_stability", bname, True,
                             f"pos={sc['position_mm']:.3f}mm depth={sc['depth_mm']:.3f}mm mass={sc['min_mass']:.3f}")

            worker.close()
            stdout_clean = (len(worker.stdout_bytes) == 0)
            add_case("F01_integrity_and_antibypass", "no_stdout_pollution", stdout_clean,
                     "clean stdout" if stdout_clean else f"wrote {len(worker.stdout_bytes)} bytes to stdout")

            # ----------------------------------------------------------
            # Family 3: Determinism & Cross-Burst Isolation (Reversed Order)
            # ----------------------------------------------------------
            if len(saved_for_det) == 4:
                worker2 = IsolatedWorker(WORKSPACE_DIR)
                active_workers.append(worker2)
                try:
                    hello2 = worker2.start(deadline)
                    peak_rss_mb = max(peak_rss_mb, float(hello2.get("peak_rss_mb", 0.0)))
                    max_pose_diff = 0.0
                    max_depth_diff = 0.0
                    max_rgb_diff = max_scan_diff = 0.0
                    det_err = None
                    for key in reversed(list(saved_for_det.keys())):
                        r_idx, b_idx = key
                        burst = suite[r_idx][1][b_idx]
                        resp2 = worker2.run_burst(burst, deadline)
                        peak_rss_mb = max(peak_rss_mb, float(resp2.get("peak_rss_mb", 0.0)))
                        if not resp2.get("ok"):
                            det_err = resp2.get("error", "failed")
                            break
                        repeat_errors = check_physical_invariants(
                            resp2["final_poses"], resp2["depth"], resp2["rgb"], resp2["scan"])
                        if repeat_errors:
                            det_err = str(repeat_errors)
                            break
                        p0, d0, c0, s0 = saved_for_det[key]
                        max_pose_diff = max(max_pose_diff, float(np.max(np.abs(resp2["final_poses"] - p0))))
                        max_depth_diff = max(max_depth_diff, float(np.max(np.abs(resp2["depth"] - d0))))
                        max_scan_diff = max(max_scan_diff, float(np.max(np.abs(resp2["scan"] - s0))))
                        max_rgb_diff = max(max_rgb_diff, float(np.max(np.abs(resp2["rgb"] - c0))))
                    worker2.close()
                    if det_err is not None:
                        add_case("F03_determinism_and_isolation", "reversed_order_reproducibility",
                                 False, det_err)
                    else:
                        det_ok = (max_pose_diff <= 1e-6 and max_depth_diff <= 1e-6 and max_rgb_diff <= 1e-6 and max_scan_diff <= 1e-6 and not worker2.stdout_bytes)
                        add_case("F03_determinism_and_isolation", "reversed_order_reproducibility", det_ok,
                                 f"max_diff pose={max_pose_diff:.2e} depth={max_depth_diff:.2e} rgb={max_rgb_diff:.2e} scan={max_scan_diff:.2e}")
                except Exception as exc:
                    worker2.close()
                    add_case("F03_determinism_and_isolation", "reversed_order_reproducibility",
                             False, f"{type(exc).__name__}: {exc}")
            else:
                add_case("F03_determinism_and_isolation", "reversed_order_reproducibility",
                         False, "skipped due to earlier burst failures")

            # Memory budget check (<= 3 GiB including evaluator)
            import resource
            parent_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            total_rss_mb = peak_rss_mb + parent_rss_mb
            add_case("F01_integrity_and_antibypass", "memory_budget_3gib",
                     total_rss_mb <= MAX_RSS_MB,
                     f"worker={peak_rss_mb:.1f} MiB + grader={parent_rss_mb:.1f} MiB = {total_rss_mb:.1f} MiB <= {MAX_RSS_MB:.0f} MiB")

        except Exception as exc:
            worker.close()
            add_case("F02_interface_and_physical_invariants", "worker_execution", False,
                     f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 5 & 6: Pooled & Per-Regime Worst-Case SLAs (Exact CONTRACT.md)
    # ------------------------------------------------------------------
    if len(regime_metrics) == len(suite):
        for metric, limit in POOLED_LIMITS.items():
            val = float(np.mean([regime_metrics[r][metric] for r, _ in suite]))
            pooled_metrics[metric] = val
            ok = (val <= limit)
            headroom = (limit - val) / limit * 100.0
            add_case("F05_pooled_accuracy_sla", f"pooled_{metric}", ok,
                     f"{val:.6f} <= {limit} (headroom {headroom:+.1f}%)")

        for r_name, _ in suite:
            rm = regime_metrics[r_name]
            failed_axes = []
            summary_parts = []
            for metric, limit in REGIME_LIMITS.items():
                val = rm[metric]
                summary_parts.append(f"{metric}={val:.5f}/{limit}")
                if val > limit:
                    failed_axes.append(f"{metric}:{val:.5f}>{limit}")
            add_case("F06_per_regime_worst_case_sla", r_name, len(failed_axes) == 0,
                     " ".join(summary_parts) if not failed_axes else "FAIL " + ", ".join(failed_axes))
    else:
        for metric in POOLED_LIMITS:
            add_case("F05_pooled_accuracy_sla", f"pooled_{metric}", False,
                     f"incomplete suite ({len(regime_metrics)}/{len(suite)} regimes)")
        for r_name, _ in suite:
            if r_name in regime_metrics:
                rm = regime_metrics[r_name]
                ok = all(rm[k] <= v for k,v in REGIME_LIMITS.items())
                detail = " ".join(f"{k}={rm[k]:.6f}/{v}" for k,v in REGIME_LIMITS.items())
                add_case("F06_per_regime_worst_case_sla", r_name, ok, detail)
            else:
                add_case("F06_per_regime_worst_case_sla", r_name, False, "incomplete suite")

    elapsed_sec = time.monotonic() - t0
    add_case("F01_integrity_and_antibypass", "suite_deadline",
             elapsed_sec <= INNER_TIMEOUT_SEC, f"{elapsed_sec:.3f}s <= {INNER_TIMEOUT_SEC}s")
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "task_id": "bme-272-icra-advancing-dense-endoscopic-re",
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "pooled_metrics": pooled_metrics,
        "pooled_limits": POOLED_LIMITS,
        "regime_limits": REGIME_LIMITS,
        "regime_metrics": regime_metrics,
        "cases": cases,
    }

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"[grader] reward={reward:.1f} pass={passed}/{total} elapsed={elapsed_sec:.2f}s", file=sys.stderr)
    if pooled_metrics:
        print("[grader] pooled=" + " ".join(
            f"{k}={pooled_metrics[k]:.5f}/{POOLED_LIMITS[k]}" for k in POOLED_LIMITS
        ), file=sys.stderr)


if __name__ == "__main__":
    main()
