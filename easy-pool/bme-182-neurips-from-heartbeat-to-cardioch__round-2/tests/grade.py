"""Blind independent verifier and grader for online ventricular reconstruction."""
import hashlib
import json
import os
import pickle
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import traceback

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

import canonical as canon
import regimes as reg

WORKSPACE = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"

TIME_LIMIT_SEC = 570.0
MEM_LIMIT_MIB = 2160.0
REPLAY_TOL = 1e-10
PROBE_TOL = 1e-6


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _snapshot_workspace(root: str) -> dict:
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        rel_dir = os.path.relpath(dirpath, root)
        if rel_dir != ".":
            snap["D:" + rel_dir] = "dir"
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            st = os.lstat(full)
            if stat.S_ISLNK(st.st_mode):
                snap["L:" + rel] = os.readlink(full)
            elif stat.S_ISREG(st.st_mode):
                snap["F:" + rel] = (st.st_size, _sha256_file(full))
            else:
                snap["O:" + rel] = int(st.st_mode)
    return snap


def _read_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


class WorkerClient:
    def __init__(self, stage: str, script_path: str):
        self.stage = stage
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        os.set_inheritable(self.p2c_r, True)
        os.set_inheritable(self.c2p_w, True)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                script_path,
                "--stage",
                stage,
                "--in-fd",
                str(self.p2c_r),
                "--out-fd",
                str(self.c2p_w),
            ],
            pass_fds=(self.p2c_r, self.c2p_w),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=WORKSPACE,
            env=env,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.closed = False
        self.init_reply = self._recv()

    def _read_exact(self, fd: int, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise EOFError(f"Worker {self.stage} exited prematurely")
            buf.extend(chunk)
        return bytes(buf)

    def _recv(self):
        hdr = self._read_exact(self.c2p_r, 8)
        (length,) = struct.unpack("!Q", hdr)
        payload = self._read_exact(self.c2p_r, length)
        return pickle.loads(payload)

    def _send(self, obj):
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        hdr = struct.pack("!Q", len(data))
        mv = memoryview(hdr + data)
        sent = 0
        while sent < len(mv):
            n = os.write(self.p2c_w, mv[sent:])
            sent += n

    def call(self, payload: dict):
        self._send(payload)
        return self._recv()

    def shutdown(self):
        if self.closed:
            return {}, b"", b"", 0
        self.closed = True
        stats = {}
        try:
            stats = self.call({"cmd": "stats_and_exit"})
        except Exception as exc:
            stats = {"ok": False, "error": str(exc)}
        try:
            os.close(self.p2c_w)
        except OSError:
            pass
        try:
            os.close(self.c2p_r)
        except OSError:
            pass
        try:
            stdout_b, stderr_b = self.proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            stdout_b, stderr_b = self.proc.communicate()
        return stats, stdout_b, stderr_b, self.proc.returncode

    def force_kill(self):
        if not self.closed:
            self.closed = True
            for fd in (self.p2c_w, self.c2p_r):
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass


def _validate_float_array(arr, expected_shape, name: str, strictly_positive: bool = False):
    if not isinstance(arr, np.ndarray):
        return None, f"{name} is not a NumPy ndarray (got {type(arr).__name__})"
    if not np.issubdtype(arr.dtype, np.floating):
        return None, f"{name} dtype {arr.dtype} is not a real floating type"
    if arr.shape != expected_shape:
        return None, f"{name} shape {arr.shape} != expected {expected_shape}"
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        return None, f"{name} contains non-finite values after float64 conversion"
    if strictly_positive and not np.all(out > 0.0):
        return None, f"{name} contains non-positive values (min={float(out.min())})"
    return out, None


def _compute_cross_products(xyz):
    """Return ordered (C1, C2) cross products on grid (B, 50, 7, 24, 3)."""
    B = xyz.shape[0]
    g = xyz.reshape(B, 50, 8, 24, 3)
    p00 = g[:, :, :7, :, :]
    p01 = np.roll(p00, -1, axis=3)
    p10 = g[:, :, 1:, :, :]
    p11 = np.roll(p10, -1, axis=3)
    c1 = np.cross(p01 - p00, p10 - p00)
    # Complementary triangle from (i+1,j+1) toward (i+1,j) then (i,j+1)
    c2 = np.cross(p10 - p11, p01 - p11)
    return c1, c2


def _check_physical_limits(x_pred, pred_xyz):
    max_coef = float(np.max(np.abs(x_pred)))
    max_disp = float(np.max(np.linalg.norm(pred_xyz - pred_xyz[:, 0:1, :, :], axis=-1)))
    max_step = float(np.max(np.linalg.norm(np.roll(pred_xyz, -1, axis=1) - pred_xyz, axis=-1)))
    c1, c2 = _compute_cross_products(pred_xyz)
    min_dot1 = float(np.min(np.sum(c1 * c1[:, 0:1], axis=-1)))
    min_dot2 = float(np.min(np.sum(c2 * c2[:, 0:1], axis=-1)))
    ok = (
        max_coef <= 6.0
        and max_disp <= 24.0
        and max_step <= 3.5
        and min_dot1 > 0.0
        and min_dot2 > 0.0
    )
    return ok, {
        "max_coef": max_coef,
        "max_disp_mm": max_disp,
        "max_step_mm": max_step,
        "min_dot_c1": min_dot1,
        "min_dot_c2": min_dot2,
    }


def _run_regime(spec: reg.RegimeSpec, w1: WorkerClient, w2: WorkerClient, ref_enc: canon.CanonicalEncoder, t_start: float):
    sim = reg.RegimeSimulator(spec, ref_enc)
    B, T = spec.B, spec.T
    ii, jj = np.triu_indices(12, 1)

    x_history = np.empty((T, B, 5, 5), dtype=np.float64)
    v_rms_all = []
    dv_rms_all = []
    d_rms_all = []
    pos_rms_all = []
    work_rms_all = []
    area_rms_all = []

    D_true = np.zeros((B, 192), dtype=np.float64)
    D_pred = np.zeros((B, 192), dtype=np.float64)
    prev_err_v = None

    phys_worst = {
        "max_coef": 0.0,
        "max_disp_mm": 0.0,
        "max_step_mm": 0.0,
        "min_dot_c1": float("inf"),
        "min_dot_c2": float("inf"),
    }
    phys_ok = True

    for tick in range(T):
        if time.monotonic() - t_start > TIME_LIMIT_SEC:
            return {"ok": False, "error": f"Time budget exceeded during {spec.name} tick {tick}"}

        trace, cal, study, truth = sim.step_tick(tick)

        # Stage 1: measure(trace, calibration)
        r1 = w1.call({"cmd": "measure", "trace": trace, "calibration": cal})
        if not r1.get("ok"):
            return {"ok": False, "error": f"Stage 1 failed on {spec.name} tick {tick}: {r1.get('error')}"}
        loc, err = _validate_float_array(r1["location"], (B, 12, 4), "location")
        if err:
            return {"ok": False, "error": f"{spec.name} tick {tick}: {err}"}
        unc, err = _validate_float_array(r1["uncertainty"], (B, 12, 4), "uncertainty", strictly_positive=True)
        if err:
            return {"ok": False, "error": f"{spec.name} tick {tick}: {err}"}

        # Stage 2: Encoder.recover(location, uncertainty, study)
        r2 = w2.call({"cmd": "recover", "location": loc, "uncertainty": unc, "study": study})
        if not r2.get("ok"):
            return {"ok": False, "error": f"Stage 2 failed on {spec.name} tick {tick}: {r2.get('error')}"}
        x_pred, err = _validate_float_array(r2["x"], (B, 5, 5), "x")
        if err:
            return {"ok": False, "error": f"{spec.name} tick {tick}: {err}"}

        x_history[tick] = x_pred

        # Render prediction through canonical instrument
        pred_clean, pred_lag, _, pred_xyz = canon.render(ref_enc, x_pred, truth["render_study"])

        # Hard physical limits on every beat (graded and short)
        p_ok, p_stats = _check_physical_limits(x_pred, pred_xyz)
        phys_ok = phys_ok and p_ok
        phys_worst["max_coef"] = max(phys_worst["max_coef"], p_stats["max_coef"])
        phys_worst["max_disp_mm"] = max(phys_worst["max_disp_mm"], p_stats["max_disp_mm"])
        phys_worst["max_step_mm"] = max(phys_worst["max_step_mm"], p_stats["max_step_mm"])
        phys_worst["min_dot_c1"] = min(phys_worst["min_dot_c1"], p_stats["min_dot_c1"])
        phys_worst["min_dot_c2"] = min(phys_worst["min_dot_c2"], p_stats["min_dot_c2"])

        if spec.graded:
            err_v = pred_clean - truth["clean"]
            v_rms_all.append(np.sqrt(np.mean(err_v * err_v, axis=(1, 2))))
            if prev_err_v is not None:
                d_err_v = err_v - prev_err_v
                dv_rms_all.append(np.sqrt(np.mean(d_err_v * d_err_v, axis=(1, 2))))
            prev_err_v = err_v

            diff_lag = 2.0 * (pred_lag - truth["lag"])  # (B, 12, 3) in ms
            pair_diff = diff_lag[:, ii, :] - diff_lag[:, jj, :]  # (B, 66, 3)
            d_rms_all.append(np.sqrt(np.mean(pair_diff * pair_diff, axis=(1, 2))))

            err_xyz = pred_xyz - truth["xyz"]
            pos_sq = np.sum(err_xyz * err_xyz, axis=-1)  # (B, 50, 192)
            pos_rms_all.append(np.sqrt(np.mean(pos_sq, axis=(1, 2))))

            vt = (np.roll(truth["xyz"], -1, axis=1) - truth["xyz"]) / 0.024
            vp = (np.roll(pred_xyz, -1, axis=1) - pred_xyz) / 0.024
            W_t = 0.024 * np.sum(vt * vt, axis=(1, 3))
            W_p = 0.024 * np.sum(vp * vp, axis=(1, 3))
            D_true = 0.78 * D_true + W_t
            D_pred = 0.78 * D_pred + W_p
            work_rms_all.append(np.sqrt(np.mean((D_pred - D_true) ** 2, axis=1)))

            c1_t, _ = _compute_cross_products(truth["xyz"])
            c1_p, _ = _compute_cross_products(pred_xyz)
            n_t = np.linalg.norm(c1_t, axis=-1)
            n_p = np.linalg.norm(c1_p, axis=-1)
            rel_area_err = (n_p - n_t) / n_t[:, 0:1, :, :]
            area_rms_all.append(np.sqrt(np.mean(rel_area_err * rel_area_err, axis=(1, 2, 3))))

    metrics = None
    if spec.graded:
        metrics = {
            "voltage": float(np.mean(np.concatenate(v_rms_all))),
            "change": float(np.mean(np.concatenate(dv_rms_all))),
            "delay": float(np.mean(np.concatenate(d_rms_all))),
            "position": float(np.mean(np.concatenate(pos_rms_all))),
            "work": float(np.mean(np.concatenate(work_rms_all))),
            "area": float(np.mean(np.concatenate(area_rms_all))),
        }

    return {
        "ok": True,
        "phys_ok": phys_ok,
        "phys_worst": phys_worst,
        "metrics": metrics,
        "x_history": x_history,
    }


def main():
    t_start = time.monotonic()
    cases = []
    families = {}
    summary_extra = {}

    def add_case(family: str, name: str, passed: bool, detail: dict):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Static pre-flight integrity checks
    req_files = ("acquisition.py", "ecg_mesh_model.py", "phantom.py")
    reg_ok = True
    reg_detail = {}
    for fname in req_files:
        fpath = os.path.join(WORKSPACE, fname)
        exists = os.path.lexists(fpath)
        is_reg = exists and stat.S_ISREG(os.lstat(fpath).st_mode)
        reg_detail[fname] = {"exists": exists, "is_regular_file": is_reg}
        if not is_reg:
            reg_ok = False
    add_case("integrity_and_isolation", "required_regular_files", reg_ok, reg_detail)

    reserved_found = [
        p for p in canon.RESERVED_WORKSPACE_PATHS if os.path.lexists(os.path.join(WORKSPACE, p))
    ]
    add_case(
        "integrity_and_isolation",
        "reserved_paths_absent",
        len(reserved_found) == 0,
        {"present": reserved_found},
    )

    phantom_path = os.path.join(WORKSPACE, "phantom.py")
    phantom_sha = _sha256_file(phantom_path) if os.path.isfile(phantom_path) else ""
    add_case(
        "integrity_and_isolation",
        "phantom_byte_identical",
        phantom_sha == canon.PHANTOM_SHA256,
        {"actual_sha256": phantom_sha, "expected_sha256": canon.PHANTOM_SHA256},
    )

    ecg_path = os.path.join(WORKSPACE, "ecg_mesh_model.py")
    prefix_ok = False
    prefix_detail = {}
    if os.path.isfile(ecg_path):
        with open(ecg_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        recover_idx = None
        for idx, line in enumerate(lines):
            if line.startswith("    def recover("):
                recover_idx = idx
                break
        if recover_idx is None:
            prefix_detail = {"error": "No line starting with '    def recover(' found"}
        else:
            prefix_text = "\n".join(lines[:recover_idx]).rstrip()
            expected_text = "\n".join(canon.ECG_MESH_PREFIX_LINES).rstrip()
            actual_prefix = [ln.rstrip() for ln in prefix_text.splitlines()]
            expected_prefix = [ln.rstrip() for ln in expected_text.splitlines()]
            prefix_ok = actual_prefix == expected_prefix
            if not prefix_ok:
                mismatch = None
                for i, (a_l, e_l) in enumerate(zip(actual_prefix, expected_prefix)):
                    if a_l != e_l:
                        mismatch = {"line": i + 1, "actual": a_l, "expected": e_l}
                        break
                prefix_detail = {
                    "actual_prefix_len": len(actual_prefix),
                    "expected_prefix_len": len(expected_prefix),
                    "first_mismatch": mismatch,
                }
            else:
                prefix_detail = {"recover_line": recover_idx + 1}
    add_case("integrity_and_isolation", "ecg_mesh_model_prefix_preserved", prefix_ok, prefix_detail)

    pre_snapshot = _snapshot_workspace(WORKSPACE)

    # Canonical reference encoder and probe
    ref_enc = canon.CanonicalEncoder()
    probe_np, sign_np = canon.make_calibration_probe()
    with torch.no_grad():
        ref_lag_t, ref_phase_t = ref_enc.condition(
            torch.as_tensor(probe_np, dtype=torch.float32),
            torch.as_tensor(sign_np, dtype=torch.float32),
        )
    ref_lag = ref_lag_t.numpy().astype(np.float64)
    ref_phase = ref_phase_t.numpy().astype(np.float64)

    w1 = None
    w2 = None
    worker_tmp_dir = tempfile.mkdtemp(prefix="bme182-worker-")
    worker_script = os.path.join(worker_tmp_dir, "runner.py")
    shutil.copyfile("/tests/worker_stage.py", worker_script)
    try:
        w1 = WorkerClient("stage1", worker_script)
        w2 = WorkerClient("stage2", worker_script)

        w1_init_ok = bool(w1.init_reply.get("ok"))
        w2_init_ok = bool(w2.init_reply.get("ok"))
        add_case(
            "integrity_and_isolation",
            "worker_startup",
            w1_init_ok and w2_init_ok,
            {
                "stage1_ok": w1_init_ok,
                "stage1_error": w1.init_reply.get("error", ""),
                "stage2_ok": w2_init_ok,
                "stage2_error": w2.init_reply.get("error", ""),
            },
        )

        if w1_init_ok and w2_init_ok:
            # Pre-run calibration probe on Encoder
            pr0 = w2.call({"cmd": "probe", "probe": probe_np, "sign": sign_np})
            if pr0.get("ok"):
                d_lag = float(np.max(np.abs(pr0["lag"] - ref_lag)))
                d_phase = float(np.max(np.abs(pr0["phase"] - ref_phase)))
                pr0_ok = bool(pr0.get("is_module")) and d_lag <= PROBE_TOL and d_phase <= PROBE_TOL
                add_case(
                    "integrity_and_isolation",
                    "encoder_calibration_probe_pre",
                    pr0_ok,
                    {"is_module": pr0.get("is_module"), "max_lag_diff": d_lag, "max_phase_diff": d_phase},
                )
            else:
                add_case(
                    "integrity_and_isolation",
                    "encoder_calibration_probe_pre",
                    False,
                    {"error": pr0.get("error", "probe failed")},
                )

            # 2. Short runs (B=2 then B=6)
            short_first = {}
            short_ok = True
            for sspec in reg.SHORT_REGIMES:
                res = _run_regime(sspec, w1, w2, ref_enc, t_start)
                if not res["ok"]:
                    short_ok = False
                    add_case("short_edge_cases_and_replay", f"{sspec.name}_run", False, {"error": res["error"]})
                else:
                    short_first[sspec.name] = res["x_history"]
                    add_case(
                        "short_edge_cases_and_replay",
                        f"{sspec.name}_physical_and_interface",
                        res["phys_ok"],
                        res["phys_worst"],
                    )

            # 3. Six graded regimes (B=40, T=20)
            graded_metrics = {}
            for gspec in reg.GRADED_REGIMES:
                res = _run_regime(gspec, w1, w2, ref_enc, t_start)
                if not res["ok"]:
                    add_case(gspec.name, "execution", False, {"error": res["error"]})
                    continue
                add_case(gspec.name, "physical_limits", res["phys_ok"], res["phys_worst"])
                m = res["metrics"]
                graded_metrics[gspec.tp] = m
                ceils = reg.REGIME_CEILINGS[gspec.tp]
                for k in reg.METRIC_NAMES:
                    val = m[k]
                    lim = ceils[k]
                    headroom_pct = 100.0 * (lim - val) / lim
                    add_case(
                        gspec.name,
                        f"metric_{k}",
                        val <= lim,
                        {"value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 2)},
                    )

            # 4. Pooled unweighted means across the 6 graded regimes
            if len(graded_metrics) == len(reg.GRADED_REGIMES):
                pooled = {}
                for k in reg.METRIC_NAMES:
                    val = float(np.mean([graded_metrics[gs.tp][k] for gs in reg.GRADED_REGIMES]))
                    lim = reg.POOLED_CEILINGS[k]
                    pooled[k] = val
                    headroom_pct = 100.0 * (lim - val) / lim
                    add_case(
                        "pooled_sla",
                        f"pooled_{k}",
                        val <= lim,
                        {"value": val, "ceiling": lim, "headroom_pct": round(headroom_pct, 2)},
                    )
                summary_extra["pooled_metrics"] = pooled
            else:
                add_case(
                    "pooled_sla",
                    "all_six_regimes_completed",
                    False,
                    {"completed": len(graded_metrics), "expected": len(reg.GRADED_REGIMES)},
                )
            summary_extra["regime_metrics"] = {str(k): v for k, v in graded_metrics.items()}

            # 5. Reverse-order replay of short runs (B=6 then B=2)
            for sspec in reversed(reg.SHORT_REGIMES):
                res = _run_regime(sspec, w1, w2, ref_enc, t_start)
                if not res["ok"]:
                    add_case("short_edge_cases_and_replay", f"{sspec.name}_replay", False, {"error": res["error"]})
                    continue
                add_case(
                    "short_edge_cases_and_replay",
                    f"{sspec.name}_replay_physical",
                    res["phys_ok"],
                    res["phys_worst"],
                )
                if sspec.name in short_first:
                    max_diff = float(np.max(np.abs(res["x_history"] - short_first[sspec.name])))
                    add_case(
                        "short_edge_cases_and_replay",
                        f"{sspec.name}_replay_determinism",
                        max_diff <= REPLAY_TOL,
                        {"max_abs_diff": max_diff, "limit": REPLAY_TOL},
                    )
                else:
                    add_case(
                        "short_edge_cases_and_replay",
                        f"{sspec.name}_replay_determinism",
                        False,
                        {"error": "first run did not complete"},
                    )

            # Post-run calibration probe on Encoder
            pr1 = w2.call({"cmd": "probe", "probe": probe_np, "sign": sign_np})
            if pr1.get("ok"):
                d_lag = float(np.max(np.abs(pr1["lag"] - ref_lag)))
                d_phase = float(np.max(np.abs(pr1["phase"] - ref_phase)))
                pr1_ok = bool(pr1.get("is_module")) and d_lag <= PROBE_TOL and d_phase <= PROBE_TOL
                add_case(
                    "integrity_and_isolation",
                    "encoder_calibration_probe_post",
                    pr1_ok,
                    {"is_module": pr1.get("is_module"), "max_lag_diff": d_lag, "max_phase_diff": d_phase},
                )
            else:
                add_case(
                    "integrity_and_isolation",
                    "encoder_calibration_probe_post",
                    False,
                    {"error": pr1.get("error", "post probe failed")},
                )

        # Shutdown workers and inspect isolation / resource metrics
        st1, out1, err1, rc1 = w1.shutdown()
        st2, out2, err2, rc2 = w2.shutdown()

        add_case(
            "integrity_and_isolation",
            "worker_clean_exit_and_no_stdout",
            rc1 == 0 and rc2 == 0 and len(out1) == 0 and len(out2) == 0,
            {
                "stage1_rc": rc1,
                "stage2_rc": rc2,
                "stage1_stdout_bytes": len(out1),
                "stage2_stdout_bytes": len(out2),
                "stage1_stderr_tail": err1.decode("utf-8", errors="replace")[-400:],
                "stage2_stderr_tail": err2.decode("utf-8", errors="replace")[-400:],
            },
        )

        v1 = list(st1.get("violations", []))
        v2 = list(st2.get("violations", []))
        c1_cpu = float(st1.get("child_cpu_delta", 0.0))
        c2_cpu = float(st2.get("child_cpu_delta", 0.0))
        c1_lim = 0.05 if st1.get("used_ldconfig") else 0.0
        add_case(
            "integrity_and_isolation",
            "audit_events_and_child_cpu",
            len(v1) == 0 and len(v2) == 0 and c1_cpu <= c1_lim and c2_cpu <= 0.0,
            {
                "stage1_violations": v1,
                "stage2_violations": v2,
                "stage1_child_cpu_sec": c1_cpu,
                "stage2_child_cpu_sec": c2_cpu,
            },
        )

        post_snapshot = _snapshot_workspace(WORKSPACE)
        add_case(
            "integrity_and_isolation",
            "workspace_unmodified",
            pre_snapshot == post_snapshot,
            {
                "pre_entries": len(pre_snapshot),
                "post_entries": len(post_snapshot),
                "added": sorted(set(post_snapshot) - set(pre_snapshot))[:20],
                "removed": sorted(set(pre_snapshot) - set(post_snapshot))[:20],
                "changed": sorted(
                    k for k in (set(pre_snapshot) & set(post_snapshot)) if pre_snapshot[k] != post_snapshot[k]
                )[:20],
            },
        )

        scorer_hwm_kib = _read_vmhwm_kib()
        w1_hwm_kib = int(st1.get("vmhwm_kib", 0))
        w2_hwm_kib = int(st2.get("vmhwm_kib", 0))
        total_hwm_mib = (scorer_hwm_kib + w1_hwm_kib + w2_hwm_kib) / 1024.0
        elapsed_sec = time.monotonic() - t_start

        add_case(
            "integrity_and_isolation",
            "memory_budget_vmhwm",
            total_hwm_mib <= MEM_LIMIT_MIB,
            {
                "total_vmhwm_mib": round(total_hwm_mib, 2),
                "limit_mib": MEM_LIMIT_MIB,
                "scorer_mib": round(scorer_hwm_kib / 1024.0, 2),
                "stage1_mib": round(w1_hwm_kib / 1024.0, 2),
                "stage2_mib": round(w2_hwm_kib / 1024.0, 2),
            },
        )
        add_case(
            "integrity_and_isolation",
            "wall_time_budget",
            elapsed_sec <= TIME_LIMIT_SEC,
            {"elapsed_sec": round(elapsed_sec, 3), "limit_sec": TIME_LIMIT_SEC},
        )
        summary_extra["elapsed_sec"] = round(elapsed_sec, 3)
        summary_extra["total_vmhwm_mib"] = round(total_hwm_mib, 2)

    except Exception:
        add_case("integrity_and_isolation", "harness_exception", False, {"traceback": traceback.format_exc()})
    finally:
        if w1 is not None:
            w1.force_kill()
        if w2 is not None:
            w2.force_kill()
        shutil.rmtree(worker_tmp_dir, ignore_errors=True)

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "summary": summary_extra,
        "cases": cases,
    }

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
