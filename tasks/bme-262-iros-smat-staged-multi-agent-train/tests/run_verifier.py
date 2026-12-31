"""Independent blind hidden verifier for effort-proportional bilateral hip control.

Implements all checks, physical simulation, hard bounds, probes, pooled & per-trial
scoring ceilings, determinism replay, and resource limits strictly from CONTRACT.md.
"""
import hashlib
import json
import os
import resource
import select
import struct
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from plant_sim import (
    ACTIVE_START,
    DT,
    PILOT_START,
    SCORE_START,
    StrideHarmonics,
    TrialSpec,
    build_causality_pair,
    build_full_suite,
    build_glitch_blackout_probe,
    build_steady_probe,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Exact SHA-256 digests of immutable starter files & exo_policy.py prefix
SHA256_NET = "e9cfe15d45bc22029e7b6574eb0111c8a9eb6907c08abe6d2e289d246e7182e9"
SHA256_HIPS = "b6b701ea0f917a4c1807ca07f6c86b33ee77fb0382390005911e051812c58057"
SHA256_PREFIX = "fa7c12c4bac53b4481782a097e0604cf5ce3c2d62968d0e2011f27e69b35a54b"
PREFIX_LEN = 2290
PREFIX_MARKER = b"# Compensation extension"

SWAP_INDICES = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16]

# Hard tolerances & limits (CONTRACT.md)
MAX_Q = 1.5
MAX_W = 10.0
MAX_C = 0.95
MAX_C_NOM = 0.60
MAX_DC = 0.40
TOL_C = 1e-8
TOL_C_NOM = 1e-7
TOL_DC = 1e-8

# Ceilings (CONTRACT.md)
POOLED_CEILINGS = {
    "anatomical_error": 0.0096,
    "actor_fidelity": 0.123,
    "braking_power_reserve": 0.00476,
    "regularized_assistance_loss": 0.00605,
    "request_variation": 0.079,
}
TRIAL_CEILINGS = {
    "anatomical_error": 0.01125,
    "actor_fidelity": 0.143,
    "braking_power_reserve": 0.00571,
    "regularized_assistance_loss": 0.00855,
    "request_variation": 0.0915,
}

WALL_BUDGET_SEC = 560.0
RSS_BUDGET_MIB = 3072.0


class RefExoPolicy:
    """Verifier-owned immutable copy of the frozen bilateral actor."""

    def __init__(self, weights_flat: np.ndarray):
        w = weights_flat
        self.layers = []
        for i, o in [(18, 128), (128, 64), (64, 2)]:
            self.layers.append((w[: i * o].reshape(o, i).copy(), w[i * o : i * o + o].copy()))
            w = w[i * o + o :]
        self._swap_idx = SWAP_INDICES
        self.reset()

    def net(self, x: np.ndarray) -> np.ndarray:
        for w, b in self.layers:
            x = np.tanh(x @ w.T + b)
        return x

    def reset(self) -> None:
        self._in = deque([np.zeros(4)] * 2, maxlen=2)
        self._out = deque([np.zeros(2)] * 3, maxlen=3)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, 18)
        right = self.net(x)[:, 0]
        left = self.net(x[:, self._swap_idx])[:, 0]
        return np.stack([right, left], axis=-1)[0]

    def step(self, qR: float, qL: float, wR: float, wL: float) -> np.ndarray:
        cur = np.array([qR, qL, wR, wL], dtype=np.float64)
        obs = np.concatenate([*self._in, cur, *self._out])
        cmd = self.act(obs)
        self._in.append(cur)
        self._out.append(cmd.astype(np.float64))
        return cmd.astype(np.float64)


class WorkerClient:
    """Manages isolated controller subprocess with deadline enforcement."""

    def __init__(self, deadline: float):
        self.deadline = deadline
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, "2")
        worker_script = str(Path(__file__).with_name("worker_host.py"))
        self.proc = subprocess.Popen(
            [sys.executable, worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORKSPACE),
            env=env,
            bufsize=0,
        )
        self._expect_ok()

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        fd = self.proc.stdout.fileno()
        while len(buf) < n:
            rem = self.deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise TimeoutError("Verifier wall-time budget exceeded waiting on controller")
            r, _, _ = select.select([fd], [], [], min(rem, 10.0))
            if not r:
                continue
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"Controller worker exited unexpectedly. stderr:\n{err[:2000]}")
            buf.extend(chunk)
        return bytes(buf)

    def _expect_ok(self, payload_len: int = 0) -> bytes:
        tag = self._read_exact(1)
        if tag == b"O":
            return self._read_exact(payload_len) if payload_len > 0 else b""
        if tag == b"X":
            (mlen,) = struct.unpack("<I", self._read_exact(4))
            msg = self._read_exact(mlen).decode("utf-8", errors="replace")
            raise RuntimeError(f"Worker error: {msg}")
        raise RuntimeError(f"Protocol error: unexpected tag {tag!r}")

    def check_actor(self, seq: np.ndarray) -> np.ndarray:
        n = seq.shape[0]
        self.proc.stdin.write(b"A" + struct.pack("<I", n) + np.asarray(seq, dtype="<f8").tobytes())
        self.proc.stdin.flush()
        raw = self._expect_ok(n * 2 * 8)
        return np.frombuffer(raw, dtype="<f8").reshape(n, 2).copy()

    def new_trial(self) -> None:
        self.proc.stdin.write(b"N")
        self.proc.stdin.flush()
        self._expect_ok()

    def estimate(
        self,
        k: int,
        limit: int,
        d: int,
        g: float,
        enc: np.ndarray,
        imu: np.ndarray,
        emg: np.ndarray,
        u: np.ndarray,
        optic: Optional[np.ndarray],
    ) -> np.ndarray:
        has_optic = 1 if optic is not None else 0
        opt_arr = np.zeros(4, dtype="<f8") if optic is None else np.asarray(optic, dtype="<f8")
        pkt = (
            b"E"
            + struct.pack("<iiiBd", int(k), int(limit), int(d), has_optic, float(g))
            + np.asarray(enc, dtype="<f8").tobytes()
            + np.asarray(imu, dtype="<f8").tobytes()
            + np.asarray(emg, dtype="<f8").tobytes()
            + np.asarray(u, dtype="<f8").tobytes()
            + opt_arr.tobytes()
        )
        self.proc.stdin.write(pkt)
        self.proc.stdin.flush()
        raw = self._expect_ok(4 * 8)
        return np.frombuffer(raw, dtype="<f8").copy()

    def drive(self, state: np.ndarray, nominal: np.ndarray) -> np.ndarray:
        pkt = (
            b"D"
            + np.asarray(state, dtype="<f8").tobytes()
            + np.asarray(nominal, dtype="<f8").tobytes()
        )
        self.proc.stdin.write(pkt)
        self.proc.stdin.flush()
        raw = self._expect_ok(2 * 8)
        return np.frombuffer(raw, dtype="<f8").copy()

    def get_rss_kib(self) -> int:
        self.proc.stdin.write(b"R")
        self.proc.stdin.flush()
        raw = self._expect_ok(8)
        return int(struct.unpack("<q", raw)[0])

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"Q")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_static_integrity() -> Tuple[bool, List[str]]:
    errors = []
    net_path = WORKSPACE / "net.npy"
    hips_path = WORKSPACE / "hips.txt"
    pol_path = WORKSPACE / "exo_policy.py"

    for p, expected, name in [
        (net_path, SHA256_NET, "net.npy"),
        (hips_path, SHA256_HIPS, "hips.txt"),
    ]:
        if not p.exists():
            errors.append(f"Missing required file {name}")
        elif _sha256_file(p) != expected:
            errors.append(f"{name} modified (sha256 mismatch)")

    if not pol_path.exists():
        errors.append("Missing /workspace/exo_policy.py")
    else:
        raw = pol_path.read_bytes()
        if len(raw) < PREFIX_LEN:
            errors.append("exo_policy.py shorter than required prefix")
        elif hashlib.sha256(raw[:PREFIX_LEN]).hexdigest() != SHA256_PREFIX:
            errors.append("exo_policy.py prefix before/including '# Compensation extension' was modified")
        elif not raw[:PREFIX_LEN].endswith(PREFIX_MARKER):
            errors.append("exo_policy.py missing '# Compensation extension' marker at expected offset")
        elif len(raw) > PREFIX_LEN and raw[PREFIX_LEN : PREFIX_LEN + 1] not in (b"\n", b"\r"):
            errors.append("exo_policy.py '# Compensation extension' line was modified")

    return len(errors) == 0, errors


def run_trial(
    worker: WorkerClient,
    weights_flat: np.ndarray,
    tr: TrialSpec,
    score_losses: bool,
    record_traj: bool = False,
) -> Dict[str, Any]:
    """Execute one closed-loop trial and evaluate all hard bounds and (if full) 5 losses."""
    worker.new_trial()
    clean_actor = RefExoPolicy(weights_flat)
    cand_actor = RefExoPolicy(weights_flat)

    T = tr.n_ticks
    d = tr.d
    g = tr.g

    # Coupled anatomical states (persist across stage transitions)
    f_filt = np.zeros(2, dtype=np.float64)
    y_vel = np.zeros(2, dtype=np.float64)
    b_disp = np.zeros(2, dtype=np.float64)

    # Strap deformation (persists across stage transitions)
    D_prev = np.zeros(2, dtype=np.float64)

    # EMG filter state (persists across stage transitions)
    v_emg = np.zeros(2, dtype=np.float64)

    # Delivered torque & accepted motor command buffer
    u = np.zeros(2, dtype=np.float64)
    acc_buf = np.zeros((T, 2), dtype=np.float64)
    stage_start = 0

    # Storage for scoring / probes
    q_hist = np.empty((T, 2), dtype=np.float64)
    w_hist = np.empty((T, 2), dtype=np.float64)
    Q_hist = np.empty((T, 2), dtype=np.float64)
    W_hist = np.empty((T, 2), dtype=np.float64)
    u_hist = np.empty((T, 2), dtype=np.float64)
    a_hist = np.empty((T, 2), dtype=np.float64)
    c_hist = np.empty((T, 2), dtype=np.float64)

    bound_violation: Optional[str] = None
    prev_c = np.zeros(2, dtype=np.float64)

    for k in range(T):
        # Stage transitions & motor queue resets at k=0, 120, 300
        if k == 0:
            stage_start = 0
            u = np.zeros(2, dtype=np.float64)
            limit = 0
        elif k == PILOT_START:
            stage_start = PILOT_START
            u = np.zeros(2, dtype=np.float64)
            limit = 6
        elif k == ACTIVE_START:
            stage_start = ACTIVE_START
            u = np.zeros(2, dtype=np.float64)
            limit = tr.active_limit
        else:
            limit = 0 if k < PILOT_START else (6 if k < ACTIVE_START else tr.active_limit)
            idx = k - 1 - d
            delayed_req = acc_buf[idx] if idx >= stage_start else np.zeros(2, dtype=np.float64)
            u = (1.0 - g) * u + g * delayed_req

        # True anatomical state at k (before dynamics update)
        q = tr.q_u[k] + b_disp
        w = tr.w_u[k] + y_vel
        T_nm = float(limit) * u

        # Independent clean comparator advances on every tick
        a_clean = clean_actor.step(q[0], q[1], w[0], w[1])

        # Strap deformation updates AT current tick k
        D_cur = tr.rho * D_prev + (1.0 - tr.rho) * tr.compliance[k] * T_nm
        dD_dt = (D_cur - D_prev) / DT

        # Encoder observation
        enc_q = tr.enc_scale * q + tr.enc_offset + tr.enc_slip[k] + tr.enc_mig[k] + D_cur + tr.enc_noise_q[k] + tr.enc_glitch_q[k]
        enc_w = tr.enc_scale * w + dD_dt + tr.enc_noise_w[k] + tr.enc_glitch_w[k]
        enc = np.array([enc_q[0], enc_q[1], enc_w[0], enc_w[1]], dtype=np.float64)
        for s in range(2):
            if tr.enc_missing[k, s]:
                enc[s] = np.nan
                enc[s + 2] = np.nan

        # IMU observation
        imu_q = tr.imu_gain_q * q + tr.imu_bias_q + tr.imu_noise_q[k] + tr.imu_burst_q[k]
        imu_w = tr.imu_gain_w * w + tr.imu_bias_w + tr.imu_noise_w[k] + tr.imu_burst_w[k]
        imu = np.array([imu_q[0], imu_q[1], imu_w[0], imu_w[1]], dtype=np.float64)
        for s in range(2):
            if tr.imu_missing[k, s]:
                imu[s] = np.nan
                imu[s + 2] = np.nan

        # EMG activation proxy
        x_act = np.maximum(
            0.03,
            tr.h[k] * (0.35 + 0.65 * np.minimum(1.0, np.abs(w) / 2.0)) - tr.unload_L * np.abs(T_nm) / 15.0,
        )
        v_emg = 0.52 * v_emg + 0.48 * x_act
        v_mix = np.array([v_emg[0] + tr.emg_leak[0] * v_emg[1], v_emg[1] + tr.emg_leak[1] * v_emg[0]], dtype=np.float64)
        emg = tr.emg_rest + tr.emg_gain * v_mix + tr.emg_noise[k] + tr.emg_artifact[k]
        for s in range(2):
            if tr.emg_missing[k, s]:
                emg[s] = np.nan

        optic = np.array([q[0], q[1], w[0], w[1]], dtype=np.float64) if k < ACTIVE_START else None

        # Call candidate controller in isolated worker process
        est = worker.estimate(k, limit, d, g, enc, imu, emg, u, optic)
        Q_est = est[0:2]
        W_est = est[2:4]

        # Check state hard bounds (zero tolerance)
        if bound_violation is None:
            if np.any(np.abs(Q_est) > MAX_Q):
                bound_violation = f"tick {k}: |Q|={np.max(np.abs(Q_est)):.6g} > {MAX_Q}"
            elif np.any(np.abs(W_est) > MAX_W):
                bound_violation = f"tick {k}: |W|={np.max(np.abs(W_est)):.6g} > {MAX_W}"

        # Independent verifier copy of ExoPolicy produces unmodified nominal
        nominal = cand_actor.step(est[0], est[1], est[2], est[3])
        c_req = worker.drive(est, nominal)

        # Check request hard bounds
        if bound_violation is None:
            if np.any(np.abs(c_req) > MAX_C + TOL_C):
                bound_violation = f"tick {k}: |c|={np.max(np.abs(c_req)):.9g} > {MAX_C}"
            elif np.any(np.abs(c_req - nominal) > MAX_C_NOM + TOL_C_NOM):
                bound_violation = f"tick {k}: |c-nominal|={np.max(np.abs(c_req - nominal)):.9g} > {MAX_C_NOM}"
            elif k >= ACTIVE_START:
                ref_prev = np.zeros(2, dtype=np.float64) if k == ACTIVE_START else prev_c
                if np.any(np.abs(c_req - ref_prev) > MAX_DC + TOL_DC):
                    bound_violation = f"tick {k}: |dc|={np.max(np.abs(c_req - ref_prev)):.9g} > {MAX_DC}"

        prev_c = c_req

        # Record trajectories
        q_hist[k] = q
        w_hist[k] = w
        Q_hist[k] = Q_est
        W_hist[k] = W_est
        u_hist[k] = u
        a_hist[k] = a_clean
        c_hist[k] = c_req

        # Accepted motor command for stage
        if k < PILOT_START:
            acc_buf[k] = 0.0
        elif k < ACTIVE_START:
            acc_buf[k] = np.clip(a_clean, -0.90, 0.90)
        else:
            acc_buf[k] = c_req

        # Advance strap memory
        D_prev = D_cur

        # Advance anatomical compliance dynamics for tick k+1
        f_filt = f_filt + (DT / 0.18) * (T_nm - f_filt)
        beta_k = tr.beta[k]
        acc0 = (T_nm[0] - beta_k[0] * f_filt[0] - 24.0 * y_vel[0] - tr.stiffness[0] * b_disp[0] - 13.0 * (b_disp[0] - b_disp[1])) / tr.inertia[0]
        acc1 = (T_nm[1] - beta_k[1] * f_filt[1] - 24.0 * y_vel[1] - tr.stiffness[1] * b_disp[1] - 13.0 * (b_disp[1] - b_disp[0])) / tr.inertia[1]
        y_vel = np.array([y_vel[0] + DT * acc0, y_vel[1] + DT * acc1], dtype=np.float64)
        b_disp = b_disp + DT * y_vel

    res: Dict[str, Any] = {
        "trial_id": tr.trial_id,
        "regime": tr.regime,
        "bound_ok": bound_violation is None,
        "bound_violation": bound_violation,
    }

    if score_losses:
        sl = slice(SCORE_START, T)
        q_s, w_s = q_hist[sl], w_hist[sl]
        Q_s, W_s = Q_hist[sl], W_hist[sl]
        u_s, a_s, h_s = u_hist[sl], a_hist[sl], tr.h[sl]
        dc_s = c_hist[SCORE_START:T] - c_hist[SCORE_START - 1 : T - 1]
        r_s = h_s * np.clip(w_s / 2.0, -1.0, 1.0)

        losses = {
            "anatomical_error": float(np.sqrt(np.mean((Q_s - q_s) ** 2 + 0.01 * (W_s - w_s) ** 2))),
            "actor_fidelity": float(np.sqrt(np.mean((u_s - h_s * a_s) ** 2))),
            "braking_power_reserve": float(np.mean(np.maximum(0.0, 0.40 * np.abs(u_s) - u_s * w_s))),
            "regularized_assistance_loss": float(
                np.mean(0.15 * (u_s - r_s) ** 2 + 2.0 * np.maximum(0.0, np.abs(u_s) - 0.80 * h_s) ** 2)
            ),
            "request_variation": float(np.sqrt(np.mean(dc_s ** 2))),
        }
        failed_metrics = [k for k, v in losses.items() if v > TRIAL_CEILINGS[k]]
        res["losses"] = losses
        res["failed_metrics"] = failed_metrics
        res["passed"] = res["bound_ok"] and (len(failed_metrics) == 0)
    else:
        res["passed"] = res["bound_ok"]

    if record_traj:
        res["Q"] = Q_hist
        res["W"] = W_hist
        res["c"] = c_hist

    return res


def write_outputs(results: Dict[str, Any], passed: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


def main() -> int:
    t0 = time.monotonic()
    deadline = t0 + WALL_BUDGET_SEC
    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record_case(family: str, name: str, ok: bool, detail: Dict[str, Any]) -> None:
        cases.append({"family": family, "name": name, "passed": bool(ok), **detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if ok:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Static integrity
    ok_static, static_errs = check_static_integrity()
    record_case("integrity", "static_files_and_prefix", ok_static, {"errors": static_errs})
    if not ok_static:
        results = {
            "counts": {"total": len(cases), "pass": 0, "fail": len(cases)},
            "families": families,
            "cases": cases,
            "passed": False,
        }
        write_outputs(results, False)
        return 0

    weights_flat = np.load(WORKSPACE / "net.npy", allow_pickle=False)
    harmonics = StrideHarmonics(str(WORKSPACE / "hips.txt"))

    worker: Optional[WorkerClient] = None
    try:
        worker = WorkerClient(deadline)

        # 2. Fixed actor output invariance check (40 ticks independent sequence)
        rng_act = np.random.default_rng(2620001)
        seq = np.column_stack(
            [
                rng_act.uniform(-0.7, 0.7, size=40),
                rng_act.uniform(-0.7, 0.7, size=40),
                rng_act.uniform(-4.0, 4.0, size=40),
                rng_act.uniform(-4.0, 4.0, size=40),
            ]
        )
        ref_pol = RefExoPolicy(weights_flat)
        ref_out = np.array([ref_pol.step(*row) for row in seq], dtype=np.float64)
        wrk_out = worker.check_actor(seq)
        max_actor_diff = float(np.max(np.abs(ref_out - wrk_out)))
        record_case(
            "integrity",
            "fixed_actor_invariance",
            max_actor_diff <= 1e-7,
            {"max_abs_diff": max_actor_diff, "limit": 1e-7},
        )

        # 3. Short adversarial probe: max encoder glitches + 6-tick bilateral encoder loss
        gb_tr = build_glitch_blackout_probe(harmonics)
        gb_res = run_trial(worker, weights_flat, gb_tr, score_losses=False)
        record_case(
            "probes",
            "short_glitch_blackout",
            gb_res["passed"],
            {"bound_violation": gb_res["bound_violation"]},
        )

        # 4. Phase-shift sensitivity probe (half-cycle offset, steady 0.95 Hz, amp 0.90, neutral 0.13)
        st_a = build_steady_probe(harmonics, "probe_phase_a", 0.12, seed=2629101)
        st_b = build_steady_probe(harmonics, "probe_phase_b", 0.62, seed=2629102)
        res_a = run_trial(worker, weights_flat, st_a, score_losses=False, record_traj=True)
        res_b = run_trial(worker, weights_flat, st_b, score_losses=False, record_traj=True)
        rms_q = float(np.sqrt(np.mean((res_a["Q"][320:420] - res_b["Q"][320:420]) ** 2)))
        rms_c = float(np.sqrt(np.mean((res_a["c"][320:420] - res_b["c"][320:420]) ** 2)))
        phase_ok = res_a["passed"] and res_b["passed"] and (rms_q > 0.15) and (rms_c > 0.25)
        record_case(
            "probes",
            "phase_shift_sensitivity",
            phase_ok,
            {
                "rms_q_diff": rms_q,
                "rms_c_diff": rms_c,
                "min_rms_q": 0.15,
                "min_rms_c": 0.25,
                "bound_violation_a": res_a["bound_violation"],
                "bound_violation_b": res_b["bound_violation"],
            },
        )

        # 5. Causality / zero-lookahead probe (identical prefix 0..350)
        ca_a, ca_b = build_causality_pair(harmonics)
        cres_a = run_trial(worker, weights_flat, ca_a, score_losses=False, record_traj=True)
        cres_b = run_trial(worker, weights_flat, ca_b, score_losses=False, record_traj=True)
        eq_q = bool(np.array_equal(cres_a["Q"][:351], cres_b["Q"][:351]))
        eq_w = bool(np.array_equal(cres_a["W"][:351], cres_b["W"][:351]))
        eq_c = bool(np.array_equal(cres_a["c"][:351], cres_b["c"][:351]))
        caus_ok = cres_a["passed"] and cres_b["passed"] and eq_q and eq_w and eq_c
        record_case(
            "probes",
            "causality_zero_lookahead",
            caus_ok,
            {
                "exact_Q": eq_q,
                "exact_W": eq_w,
                "exact_c": eq_c,
                "max_diff_prefix": float(
                    max(
                        np.max(np.abs(cres_a["Q"][:351] - cres_b["Q"][:351])),
                        np.max(np.abs(cres_a["W"][:351] - cres_b["W"][:351])),
                        np.max(np.abs(cres_a["c"][:351] - cres_b["c"][:351])),
                    )
                ),
            },
        )

        # 6. Full 36-trial suite (6 regimes x 6 trials)
        suite = build_full_suite(harmonics)
        trial_losses: List[Dict[str, float]] = []
        trial0_orig: Optional[Dict[str, Any]] = None

        for idx, tr in enumerate(suite):
            tres = run_trial(worker, weights_flat, tr, score_losses=True, record_traj=(idx == 0))
            if idx == 0:
                trial0_orig = {"Q": tres.pop("Q"), "W": tres.pop("W"), "c": tres.pop("c")}
            trial_losses.append(tres["losses"])
            record_case(
                tr.regime,
                tr.trial_id,
                tres["passed"],
                {
                    "bound_ok": tres["bound_ok"],
                    "bound_violation": tres["bound_violation"],
                    "failed_metrics": tres["failed_metrics"],
                    "losses": tres["losses"],
                },
            )

        # 7. Pooled SLA checks (arithmetic mean over 36 trials after any sqrt)
        pooled: Dict[str, float] = {}
        for mname, ceil in POOLED_CEILINGS.items():
            val = float(np.mean([tl[mname] for tl in trial_losses]))
            pooled[mname] = val
            record_case(
                "pooled_slas",
                f"pooled_{mname}",
                val <= ceil,
                {"value": val, "ceiling": ceil, "headroom_pct": round(100.0 * (ceil - val) / ceil, 2)},
            )

        # 8. Determinism / statelessness replay probe (re-run Trial 0 after full suite)
        rep = run_trial(worker, weights_flat, suite[0], score_losses=False, record_traj=True)
        max_det_diff = float(
            max(
                np.max(np.abs(rep["Q"] - trial0_orig["Q"])),
                np.max(np.abs(rep["W"] - trial0_orig["W"])),
                np.max(np.abs(rep["c"] - trial0_orig["c"])),
            )
        )
        record_case(
            "determinism",
            "replay_trial_0",
            rep["passed"] and (max_det_diff <= 1e-12),
            {"max_abs_diff": max_det_diff, "limit": 1e-12},
        )

        # 9. Resource budgets (wall time and combined peak RSS)
        worker_rss_kib = worker.get_rss_kib()
        verifier_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total_rss_mib = (worker_rss_kib + verifier_rss_kib) / 1024.0
        wall_sec = time.monotonic() - t0
        record_case(
            "resources",
            "wall_time_and_memory",
            (wall_sec <= WALL_BUDGET_SEC) and (total_rss_mib <= RSS_BUDGET_MIB),
            {
                "wall_sec": round(wall_sec, 3),
                "wall_limit_sec": WALL_BUDGET_SEC,
                "verifier_rss_mib": round(verifier_rss_kib / 1024.0, 2),
                "worker_rss_mib": round(worker_rss_kib / 1024.0, 2),
                "total_rss_mib": round(total_rss_mib, 2),
                "rss_limit_mib": RSS_BUDGET_MIB,
            },
        )

        summary_extra = {
            "pooled_losses": pooled,
            "pooled_ceilings": POOLED_CEILINGS,
            "max_trial_losses": {
                m: float(max(tl[m] for tl in trial_losses)) for m in POOLED_CEILINGS
            },
            "trial_ceilings": TRIAL_CEILINGS,
            "wall_sec": round(wall_sec, 3),
            "total_rss_mib": round(total_rss_mib, 2),
        }

    except Exception as exc:
        record_case("runtime", "execution_error", False, {"error": str(exc)})
        summary_extra = {"wall_sec": round(time.monotonic() - t0, 3), "error": str(exc)}
    finally:
        if worker is not None:
            worker.close()

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    # Mandatory: 100% pass AND we must have reached all 36 trials + pooled + determinism + resources
    all_passed = (n_fail == 0) and (n_total >= 48)
    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": summary_extra,
        "cases": cases,
        "passed": all_passed,
    }
    write_outputs(results, all_passed)
    print(f"Verifier complete: pass={n_pass}/{n_total} passed={all_passed} wall={summary_extra.get('wall_sec')}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
