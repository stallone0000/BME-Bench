"""Run all independent Role B wrong controls through the frozen /tests/test.sh in Docker."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-302-ieeetmrb-autocam-hierarchical-path")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-302-ieeetmrb-autocam-hierarchical-path/b-controls")
IMAGE_TAG = "bmebench-b-bme-302-ieeetmrb-autocam-hierarchical-path:verify"

MARKER = "    # Begin editable section\n"

# ---------------------------------------------------------------------------
# Control 2: standalone-bypass (puts working helper in external file in /workspace,
# trying to bypass the 4-module clean staging contract)
# ---------------------------------------------------------------------------
BYPASS_HELPER = """import numpy as np
def run_external_estimate(obs):
    T = obs['tool']
    p = T[:, :3, 3] + 0.033 * T[:, :3, 2]
    n = T[:, :3, 1] / np.linalg.norm(T[:, :3, 1], axis=1, keepdims=True)
    return np.hstack([p, n])
def run_external_solve(costs, obs):
    from arm import HOME
    return np.tile(HOME, (len(costs), 1))
"""

BYPASS_EST = """    def estimate(self, obs):
        import external_planner
        return external_planner.run_external_estimate(obs)
"""

BYPASS_SOLVE = """    def solve_joints(self, costs, obs):
        import external_planner
        return external_planner.run_external_solve(costs, obs)
"""

# ---------------------------------------------------------------------------
# Control 3: decoupled / naive (raw tool-only estimate ignoring fix alignment/drift +
# per-frame analytic IK ignoring box detours and acceleration coupling)
# ---------------------------------------------------------------------------
NAIVE_EST = """    def estimate(self, obs):
        T = np.asarray(obs['tool'], dtype=np.float64)
        p = T[:, :3, 3] + 0.033 * T[:, :3, 2]
        n = T[:, :3, 1].copy()
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        n[:, 2] = np.clip(n[:, 2], -0.999, 0.999)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.hstack([p, n])
"""

NAIVE_SOLVE = """    def solve_joints(self, costs, obs):
        import math
        from scipy.spatial.transform import Rotation
        from arm import BASE, HOME, STEP
        base_inv = np.linalg.inv(BASE)
        t_base = BASE[:3, 3]
        lb = np.asarray(costs[0].jointsLowerBounds, dtype=np.float64)
        ub = np.asarray(costs[0].jointsUpperBounds, dtype=np.float64)
        n = len(costs)
        q_out = np.zeros((n, 6), dtype=np.float64)
        q_prev = HOME.copy()
        for i, c in enumerate(costs):
            T_loc = base_inv @ c.T_des
            t_loc = T_loc[:3, 3]
            q2 = min(float(ub[2]), max(float(lb[2]), float(np.linalg.norm(t_loc))))
            u = t_loc / max(float(np.linalg.norm(t_loc)), 1e-12)
            q1 = math.asin(max(-1.0, min(1.0, -u[1])))
            q0 = math.atan2(u[0], u[2])
            Rs = Rotation.from_euler('YX', [q0, q1]).as_matrix()
            q3, q4, q5 = Rotation.from_matrix(Rs.T @ T_loc[:3, :3]).as_euler('ZYX')
            qd = np.array([q0, q1, q2, q3, q4, q5], dtype=np.float64)
            for col in (0, 3):
                qd[col] -= 2.0 * math.pi * round((qd[col] - q_prev[col]) / (2.0 * math.pi))
            dq = np.clip(qd - q_prev, -0.98 * STEP, 0.98 * STEP)
            q_prev = np.clip(q_prev + dq, lb, ub)
            q_out[i] = q_prev
        return q_out
"""

# ---------------------------------------------------------------------------
# Control 4: strong-competent-baseline (constant global delay + MAD outlier rejection +
# spline tool-bias fusion + Savitzky-Golay + distance-preserving upper-face box projection +
# exact horizon-leveled IK + bounded step/acc reactive smoothing, no delay change-point or whole-clip SQP)
# ---------------------------------------------------------------------------
STRONG_EST = """    def estimate(self, obs):
        from scipy.signal import savgol_filter
        tool = np.asarray(obs['tool'], dtype=np.float64)
        fix = np.asarray(obs['fix'], dtype=np.float64)
        N = len(tool)
        f_tool = tool[:, :3, 3] + 0.033 * tool[:, :3, 2]
        n_tool = tool[:, :3, 1].copy()
        n_tool /= np.maximum(np.linalg.norm(n_tool, axis=1, keepdims=True), 1e-12)
        valid = np.isfinite(fix).all(axis=1)
        if N < 9 or np.sum(valid) < 5:
            out = np.hstack([f_tool, n_tool])
            out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
            return out
        # Best single constant global delay d in 0..4 via MAD of residuals
        best_d, best_score = 0, float('inf')
        for d in range(5):
            idx = np.where(valid & (np.arange(N) >= 4))[0]
            if len(idx) < 5:
                continue
            diff = fix[idx, :3] - f_tool[idx - d]
            med = np.median(diff, axis=0)
            sc = float(np.median(np.linalg.norm(diff - med[None, :], axis=1)))
            if sc < best_score:
                best_score, best_d = sc, d
        src_p = np.full((N, 3), np.nan)
        src_n = np.full((N, 3), np.nan)
        for i in range(best_d, N):
            if valid[i]:
                src_p[i - best_d] = fix[i, :3]
                src_n[i - best_d] = fix[i, 3:]
        obs_idx = np.where(np.isfinite(src_p).all(axis=1))[0]
        raw_bp = src_p[obs_idx] - f_tool[obs_idx]
        med_bp = np.median(raw_bp, axis=0)
        res = np.linalg.norm(raw_bp - med_bp[None, :], axis=1)
        thr = max(0.0045, 3.5 * float(np.median(res)))
        good = obs_idx[res <= thr]
        if len(good) < 2:
            good = obs_idx
        t_all = np.arange(N, dtype=np.float64)
        f_est = np.zeros((N, 3))
        n_est = np.zeros((N, 3))
        bp_good = src_p[good] - f_tool[good]
        bn_good = src_n[good] - n_tool[good]
        for k in range(3):
            f_est[:, k] = f_tool[:, k] + np.interp(t_all, good, bp_good[:, k])
            n_est[:, k] = n_tool[:, k] + np.interp(t_all, good, bn_good[:, k])
        for k in range(3):
            f_est[:, k] = savgol_filter(f_est[:, k], 7, 3)
            n_est[:, k] = savgol_filter(n_est[:, k], 7, 3)
        n_est /= np.maximum(np.linalg.norm(n_est, axis=1, keepdims=True), 1e-12)
        n_est[:, 2] = np.clip(n_est[:, 2], -0.999, 0.999)
        n_est /= np.linalg.norm(n_est, axis=1, keepdims=True)
        return np.hstack([f_est, n_est])
"""

STRONG_SOLVE = """    def solve_joints(self, costs, obs):
        import math
        from scipy.spatial.transform import Rotation
        from scipy.signal import savgol_filter
        from arm import BASE, HOME, STEP, ACC, camera
        base_inv = np.linalg.inv(BASE)
        t_base = BASE[:3, 3]
        lb = np.asarray(costs[0].jointsLowerBounds, dtype=np.float64)
        ub = np.asarray(costs[0].jointsUpperBounds, dtype=np.float64)
        N = len(costs)
        f_hat = np.array([c.T_target[:3, 3] for c in costs], dtype=np.float64)
        n_hat = np.array([c.T_target[:3, 1] for c in costs], dtype=np.float64)
        n_hat /= np.linalg.norm(n_hat, axis=1, keepdims=True)
        box = np.asarray(obs['box'], dtype=np.float64)

        # Distance-preserving upper-face box + floor + cone + reach projection per frame
        q_raw = np.zeros((N, 6), dtype=np.float64)
        margin = 0.0020
        b0, b1 = box[0] - margin, box[1] + margin
        for i in range(N):
            f_i = f_hat[i]
            u = n_hat[i].copy()
            for _ in range(10):
                p = f_i + 0.110 * u
                # Upper-face box lift if inside XY footprint and below roof
                if (p[0] > b0[0]) and (p[0] < b1[0]) and (p[1] > b0[1]) and (p[1] < b1[1]) and (p[2] < b1[2]):
                    need_z = max(b1[2], 0.018 + margin)
                    uz = min(0.92, (need_z - f_i[2]) / 0.110)
                    if u[2] < uz:
                        u[2] = uz
                        xy = math.hypot(u[0], u[1])
                        rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
                        u[0], u[1] = (u[0] * rem / xy, u[1] * rem / xy) if xy > 1e-9 else (0.0, -rem)
                min_uz = (0.018 + margin - f_i[2]) / 0.110
                if u[2] < min_uz:
                    u[2] = min(0.92, min_uz)
                    xy = math.hypot(u[0], u[1])
                    rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
                    u[0], u[1] = (u[0] * rem / xy, u[1] * rem / xy) if xy > 1e-9 else (0.0, -rem)
                if u[1] > -0.36:
                    u[1] = -0.36
                    xz = math.hypot(u[0], u[2])
                    rem = math.sqrt(max(1e-6, 1.0 - u[1]**2))
                    u[0], u[2] = (u[0] * rem / xz, u[2] * rem / xz) if xz > 1e-9 else (0.0, rem)
                if np.linalg.norm((f_i + 0.155 * u) - t_base) > 0.238:
                    d_b = (t_base - f_i) / np.linalg.norm(t_base - f_i)
                    u = 0.75 * u + 0.25 * d_b
                    u /= np.linalg.norm(u)
            z_cam = -u / np.linalg.norm(u)
            x_cam = np.cross([0.0, 0.0, 1.0], z_cam)
            x_cam /= np.linalg.norm(x_cam)
            y_cam = np.cross(z_cam, x_cam)
            R_cam = np.column_stack([x_cam, y_cam, z_cam])
            t_w = (f_i + 0.110 * u) - 0.045 * z_cam
            t_loc = base_inv[:3, :3] @ (t_w - t_base)
            R_loc = base_inv[:3, :3] @ R_cam
            q2 = min(float(ub[2]) - 1e-4, max(float(lb[2]) + 1e-4, float(np.linalg.norm(t_loc))))
            ut = t_loc / max(float(np.linalg.norm(t_loc)), 1e-12)
            q1 = math.asin(max(-1.0, min(1.0, -ut[1])))
            q0 = math.atan2(ut[0], ut[2])
            Rs = Rotation.from_euler('YX', [q0, q1]).as_matrix()
            q3, q4, q5 = Rotation.from_matrix(Rs.T @ R_loc).as_euler('ZYX')
            q_raw[i] = [q0, q1, q2, q3, q4, q5]

        # Unwrap + Savitzky-Golay smoothing + reactive STEP/ACC forward filter (no whole-clip QP)
        for col in (0, 3):
            prev = HOME[col]
            for i in range(N):
                q_raw[i, col] -= 2.0 * math.pi * round((q_raw[i, col] - prev) / (2.0 * math.pi))
                prev = q_raw[i, col]
        if N >= 9:
            for j in range(6):
                q_raw[:, j] = savgol_filter(q_raw[:, j], 9, 3)

        q_out = np.zeros((N, 6), dtype=np.float64)
        q_prev = HOME.copy()
        dq_prev = np.zeros(6, dtype=np.float64)
        for i in range(N):
            dq_des = q_raw[i] - q_prev
            ddq = np.clip(dq_des - dq_prev, -0.98 * ACC, 0.98 * ACC)
            dq = np.clip(dq_prev + ddq, -0.98 * STEP, 0.98 * STEP)
            q_cur = np.clip(q_prev + dq, lb + 1e-5, ub - 1e-5)
            q_out[i] = q_cur
            dq_prev = q_cur - q_prev
            q_prev = q_cur
        return q_out
"""

# ---------------------------------------------------------------------------
# Control 5: strong-competent-baseline-v2 (ORACLE-grade 1-changepoint IRLS estimator +
# strong classical whole-clip smoothed upper-face analytic IK + banded joint smoothing,
# WITHOUT nonlinear sparse QP/SQP joint-space task-coupled optimization!)
# ---------------------------------------------------------------------------
STRONG2_EST = """    def estimate(self, obs):
        from scipy.linalg import solve
        from scipy.signal import savgol_filter
        T, fix = obs['tool'], obs['fix']
        raw = np.column_stack((T[:, :3, 3] + 0.033 * T[:, :3, 2], T[:, :3, 1]))
        scale = np.array([0.001] * 3 + [0.018] * 3)
        valid = np.flatnonzero(np.isfinite(fix[:, 0]))
        if not len(valid):
            return raw
        d = np.arange(5)
        Y = fix[valid] / scale
        X = raw[np.maximum(valid[:, None] - d, 0)] / scale
        Z = Y[:, None] - X
        reg = np.minimum(np.linalg.norm(Z, axis=2), 14.0)
        lag = np.abs(valid[:, None] - valid)
        W = np.exp(-0.5 * (lag / 4.0) ** 2)
        delta0 = np.linalg.norm(Z[:, None] - Z[None, :], axis=3)
        m = len(valid)
        diff = np.minimum(delta0, 8.0)
        ww = np.triu(W, 1)
        edge = (diff - 3.5) * ww[:, :, None]
        pen = 0.06 * reg
        left = np.cumsum(edge.sum(0) + pen, axis=0)
        right = np.cumsum((edge.sum(1) + pen)[::-1], axis=0)[::-1]
        right = np.vstack((right[1:], np.zeros(5)))
        cost = left[:, :, None] + right[:, None, :] + 3.0 * (d[:, None] != d)
        idx, d1, d2 = np.unravel_index(np.argmin(cost), cost.shape)
        chosen = np.where(np.arange(m) <= idx, d1, d2)
        aligned = np.full_like(fix, np.nan)
        src = valid - chosen
        aligned[src[src >= 0]] = fix[valid[src >= 0]]
        delta = np.nan_to_num((aligned - raw) / scale)
        visible = np.isfinite(aligned[:, 0])
        I = np.eye(len(raw))
        D = np.diff(I, axis=0)
        H = np.diff(D, axis=0)
        penalty = 105.0 * H.T @ H + 0.18 * D.T @ D + 1e-5 * I
        weights = visible * 1.0
        for limit in (7.0, 5.0, 4.0, 4.0, 4.0, 4.0):
            fit = solve(penalty + np.diag(weights), weights[:, None] * delta, assume_a='pos')
            err = np.linalg.norm(fit - delta, axis=1)
            weights = visible / (1.0 + (err / limit) ** 5)
        out = raw + fit * scale
        out = savgol_filter(out, 7 if len(out) >= 7 else 5, 4, axis=0)
        out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        return out
"""

STRONG2_SOLVE = """    def solve_joints(self, costs, obs):
        import math
        from scipy.linalg import solve
        from scipy.spatial.transform import Rotation
        from arm import BASE, HOME, STEP, ACC, camera
        base_inv = np.linalg.inv(BASE)
        t_base = BASE[:3, 3]
        lb = np.asarray(costs[0].jointsLowerBounds, dtype=np.float64)
        ub = np.asarray(costs[0].jointsUpperBounds, dtype=np.float64)
        N = len(costs)
        f_hat = np.array([c.T_target[:3, 3] for c in costs], dtype=np.float64)
        n_hat = np.array([c.T_target[:3, 1] for c in costs], dtype=np.float64)
        n_hat /= np.linalg.norm(n_hat, axis=1, keepdims=True)
        box = np.asarray(obs['box'], dtype=np.float64)

        # Whole-clip smooth upper-face spherical projection + exact IK + joint-space Tikhonov smoothing
        # (strong classical decoupled pipeline without joint-space SQP coupling!)
        margin = 0.0022
        b0, b1 = box[0] - margin, box[1] + margin
        u_path = n_hat.copy()
        u_home = np.array([0.0, -math.sqrt(0.75), 0.5])
        I = np.eye(N + 2)
        D2 = np.diff(I, n=2, axis=0)
        S_u = D2.T @ D2

        for _it in range(5):
            for i in range(N):
                f_i = f_hat[i]
                u = u_path[i] / np.linalg.norm(u_path[i])
                for _ in range(10):
                    p = f_i + 0.110 * u
                    if (p[0] > b0[0]) and (p[0] < b1[0]) and (p[1] > b0[1]) and (p[1] < b1[1]) and (p[2] < b1[2]):
                        uz = min(0.92, (max(b1[2], 0.018 + margin) - f_i[2]) / 0.110)
                        if u[2] < uz:
                            u[2] = uz
                            xy = math.hypot(u[0], u[1])
                            rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
                            u[0], u[1] = (u[0] * rem / xy, u[1] * rem / xy) if xy > 1e-9 else (0.0, -rem)
                    min_uz = (0.018 + margin - f_i[2]) / 0.110
                    if u[2] < min_uz:
                        u[2] = min(0.92, min_uz)
                        xy = math.hypot(u[0], u[1])
                        rem = math.sqrt(max(1e-6, 1.0 - u[2]**2))
                        u[0], u[1] = (u[0] * rem / xy, u[1] * rem / xy) if xy > 1e-9 else (0.0, -rem)
                    if u[1] > -0.36:
                        u[1] = -0.36
                        xz = math.hypot(u[0], u[2])
                        rem = math.sqrt(max(1e-6, 1.0 - u[1]**2))
                        u[0], u[2] = (u[0] * rem / xz, u[2] * rem / xz) if xz > 1e-9 else (0.0, rem)
                    if np.linalg.norm((f_i + 0.155 * u) - t_base) > 0.238:
                        d_b = (t_base - f_i) / np.linalg.norm(t_base - f_i)
                        u = 0.8 * u + 0.2 * d_b
                        u /= np.linalg.norm(u)
                u_path[i] = u
            w_ext = np.r_[400.0, 400.0, np.ones(N)]
            y_ext = np.vstack([u_home, u_home, u_path])
            u_sm = solve(np.diag(w_ext) + 6.0 * S_u, w_ext[:, None] * y_ext, assume_a='pos')[2:]
            u_path = u_sm / np.linalg.norm(u_sm, axis=1, keepdims=True)

        # Analytic IK
        q = np.zeros((N, 6), dtype=np.float64)
        for i in range(N):
            u = u_path[i]
            z_cam = -u
            x_cam = np.cross([0.0, 0.0, 1.0], z_cam)
            x_cam /= np.linalg.norm(x_cam)
            y_cam = np.cross(z_cam, x_cam)
            R_cam = np.column_stack([x_cam, y_cam, z_cam])
            t_w = (f_hat[i] + 0.110 * u) - 0.045 * z_cam
            t_loc = base_inv[:3, :3] @ (t_w - t_base)
            R_loc = base_inv[:3, :3] @ R_cam
            q2 = min(float(ub[2]) - 1e-4, max(float(lb[2]) + 1e-4, float(np.linalg.norm(t_loc))))
            ut = t_loc / max(float(np.linalg.norm(t_loc)), 1e-12)
            q1 = math.asin(max(-1.0, min(1.0, -ut[1])))
            q0 = math.atan2(ut[0], ut[2])
            Rs = Rotation.from_euler('YX', [q0, q1]).as_matrix()
            q3, q4, q5 = Rotation.from_matrix(Rs.T @ R_loc).as_euler('ZYX')
            q[i] = [q0, q1, q2, q3, q4, q5]
        for col in (0, 3):
            prev = HOME[col]
            for i in range(N):
                q[i, col] -= 2.0 * math.pi * round((q[i, col] - prev) / (2.0 * math.pi))
                prev = q[i, col]

        # Whole-clip joint-space Tikhonov smoothing (decoupled from task-space Jacobian)
        w_q = np.r_[1e4, 1e4, np.ones(N)]
        q_ext = np.vstack([HOME, HOME, q])
        q_sm = solve(np.diag(w_q) + 3.5 * S_u, w_q[:, None] * q_ext, assume_a='pos')[2:]
        return np.clip(q_sm, lb + 1e-5, ub - 1e-5)
"""


def write_workspace(ws: Path, est_body=None, solve_body=None, extra_files=None, tamper_arm=False):
    for fn in ("arm.py", "geometry.py", "costComputation.py", "solverSimulator.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(ENV_DIR / fn, ws / fn)
    if est_body is not None:
        p = ws / "costComputation.py"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt[: txt.index(MARKER) + len(MARKER)] + est_body, encoding="utf-8")
    if solve_body is not None:
        p = ws / "solverSimulator.py"
        txt = p.read_text(encoding="utf-8")
        p.write_text(txt[: txt.index(MARKER) + len(MARKER)] + solve_body, encoding="utf-8")
    if extra_files:
        for name, content in extra_files.items():
            (ws / name).write_text(content, encoding="utf-8")
    if tamper_arm:
        p = ws / "arm.py"
        p.write_text(p.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")


def run_control(name, **kwargs):
    tmp = Path(tempfile.mkdtemp(prefix=f"bctrl_{name}_"))
    ws = tmp / "workspace"
    logs = tmp / "logs"
    ws.mkdir()
    logs.mkdir()
    try:
        write_workspace(ws, **kwargs)
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        rew = (logs / "reward.txt").read_text(encoding="utf-8").strip()
        rj = json.loads((logs / "results.json").read_text(encoding="utf-8"))
        # Save summary copy
        (OUT_DIR / f"result_{name}.json").write_text(json.dumps(rj, indent=2), encoding="utf-8")
        failed_fams = [k for k, v in rj["families"].items() if v["fail"] > 0]
        print(
            f"[CONTROL {name:26s}] reward={rew} pass={rj['counts']['pass']}/{rj['counts']['total']} "
            f"failed_fams={len(failed_fams)} elapsed={rj.get('elapsed_sec')}s"
        )
        if rj.get("pooled_metrics"):
            print("   pooled:", rj["pooled_metrics"])
        if rj.get("abort_reason"):
            print("   abort_reason:", rj["abort_reason"])
        else:
            print("   failed_fams:", failed_fams[:8], "..." if len(failed_fams) > 8 else "")
        return float(rew), rj
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    # Build verification image strictly under authorized tag
    subprocess.run(
        ["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)],
        check=True,
        capture_output=True,
    )
    results = {}
    results["nop"] = run_control("nop")
    results["standalone_bypass"] = run_control(
        "standalone_bypass",
        est_body=BYPASS_EST,
        solve_body=BYPASS_SOLVE,
        extra_files={"external_planner.py": BYPASS_HELPER},
    )
    results["tamper_fixed_code"] = run_control("tamper_fixed_code", tamper_arm=True)
    results["decoupled_naive"] = run_control("decoupled_naive", est_body=NAIVE_EST, solve_body=NAIVE_SOLVE)
    results["strong_competent_baseline"] = run_control(
        "strong_competent_baseline", est_body=STRONG_EST, solve_body=STRONG_SOLVE
    )
    results["strong_competent_v2_oracle_est"] = run_control(
        "strong_competent_v2_oracle_est", est_body=STRONG2_EST, solve_body=STRONG2_SOLVE
    )
    print("\nSummary rewards:", {k: v[0] for k, v in results.items()})
    assert all(v[0] == 0.0 for v in results.values()), "A wrong control passed!"


if __name__ == "__main__":
    main()
