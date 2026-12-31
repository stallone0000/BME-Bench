"""Independent blind verifier for wrist tremor signal recovery.

Evaluates the candidate implementation in /workspace freshly against:
1. Integration & anti-bypass checks (file integrity, immutable runner/kernels, modified modules,
   upstream call-path execution, read-only input respect).
2. Physical & contract invariants (determinism, zero cross-call state, boundary resilience,
   instrument range cap ||Y||_2 <= 2.0, smoke check).
3. 16 hidden physical regimes x 32 triplets = 512 triplets (50/50 fs=100 & fs=200 Hz)
   served via a single persistent runner.py process over stdin/stdout binary IPC.
4. Pooled SLAs (E, Q, A, C, P) and per-regime SLAs (E, A+0.3Q, C, P) per CONTRACT.md.
5. Resource/memory budget (<= 3 GiB peak total RSS).
"""
import hashlib
import json
import math
import os
import resource
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workloads import REGIME_SPECS, generate_boundary_cases, generate_triplet

WORKSPACE = Path("/workspace")
LOGS_DIR = Path("/logs/verifier")

# Expected starter SHA-256 digests from PUBLIC-HANDOFF.md
STARTER_SHA256 = {
    "runner.py": "bcdeed22c4ff59dcee65fd48a9c68e3bd2d562bca3c4bd50ce6021d3c210e0bd",
    "kernels.py": "9b02c3d0940f925f12ea2f533a55919e8313a9bf7f41c88484b9b8c2b0d2bdec",
    "utils_watch.py": "db40210d27874290f9c334435286ccadc89b903c465eb6fb234095d6d22d8d19",
    "activity_combination_loader.py": "c3d94c270de7169ddf79dfc31a743feb738b3e8708714fc869ba0afbb21d6991",
}

# Exact CONTRACT.md thresholds (all inclusive <=)
POOLED_LIMITS = {
    "E": 0.0494,
    "Q": 0.0157,
    "A": 0.0317,
    "C": 0.0250,
    "P": 0.0363,
}
REGIME_LIMITS = {
    "E": 0.0725,
    "AQ": 0.0500,
    "P": 0.0500,
    "C_indiv": 0.0344,
    "C_comb": 0.0365,
}
NORM_LIMIT = 2.0
TRIPLETS_PER_REGIME = 32
MAX_TOTAL_RSS_MIB = 3072.0  # 3 GiB


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ref_process_record(data: np.ndarray, frequency: int) -> np.ndarray:
    """Exact copy of kernels.FeatureExtractWithProcess1 for ground-truth reference."""
    accdata = np.column_stack((
        data,
        np.sqrt(data[:, 0] * data[:, 0] + data[:, 1] * data[:, 1] + data[:, 2] * data[:, 2]),
    ))
    scale = accdata.std(axis=0)
    accdata = (accdata - accdata.mean(axis=0)) / np.where(scale > 0, scale, 1)
    nyq = 0.5 * frequency
    b, a = butter(3, [0.3 / nyq, 17.0 / nyq], btype="band")
    out = np.empty_like(accdata)
    for k in range(3):
        out[:, k] = lfilter(b, a, accdata[:, k]) * scale[k]
    return out[:, :3]


def score_triplet_vectorized(ref: np.ndarray, est: np.ndarray, fs: int):
    """Exact CONTRACT.md readout metrics, vectorized across all 27 windows per activity."""
    L = 3 * fs // 2
    step = L // 2
    k_lo = int(round(0.13 * fs))
    k_hi = int(round(0.30 * fs))
    M = min(256, L)
    df = fs / M

    E_vals = []
    Q_vals = []
    A_vals = []
    C_vals = []
    P_vals = []

    for s in range(3):
        # sliding_window_view over axis=0 gives shape (n_win, 3, L)
        Xw_t = np.lib.stride_tricks.sliding_window_view(ref[s], L, axis=0)[::step]
        Yw_t = np.lib.stride_tricks.sliding_window_view(est[s], L, axis=0)[::step]
        # Transpose to (n_win, L, 3)
        Xw = np.transpose(Xw_t, (0, 2, 1))
        Yw = np.transpose(Yw_t, (0, 2, 1))
        assert Xw.shape[0] == 27 and Xw.shape[1] == L and Xw.shape[2] == 3

        # E: mean over i of ||X[i] - Y[i]||_2
        diff = Xw - Yw
        e_win = np.sqrt(np.sum(diff * diff, axis=2)).mean(axis=1)
        E_vals.append(e_win)

        # R(X), R(Y) without mean subtraction
        RX = np.sqrt(np.mean(np.sum(Xw * Xw, axis=2), axis=1))
        RY = np.sqrt(np.mean(np.sum(Yw * Yw, axis=2), axis=1))
        q_mask = RX <= 0.04
        a_mask = RX >= 0.13
        if q_mask.any():
            Q_vals.append(RY[q_mask])
        if a_mask.any():
            A_vals.append(np.abs(RX[a_mask] - RY[a_mask]))

        # C(X), C(Y): max over k in [k_lo, k_hi] of sum_i dot(Z[i], Z[i+k]) / L
        ZX = Xw - Xw.mean(axis=1, keepdims=True)
        ZY = Yw - Yw.mean(axis=1, keepdims=True)
        best_x = np.zeros(27, dtype=np.float64)
        best_y = np.zeros(27, dtype=np.float64)
        for k in range(k_lo, k_hi + 1):
            vx = np.sum(ZX[:, :L - k, :] * ZX[:, k:, :], axis=(1, 2)) / L
            vy = np.sum(ZY[:, :L - k, :] * ZY[:, k:, :], axis=(1, 2)) / L
            best_x = np.maximum(best_x, vx)
            best_y = np.maximum(best_y, vy)
        CX = np.sqrt(best_x)
        CY = np.sqrt(best_y)
        C_vals.append(np.abs(CX - CY))

        # P(X), P(Y): welch per-axis one-sided PSD with nperseg=min(256, L)
        f, px = welch(Xw_t, fs, nperseg=M)
        _, py = welch(Yw_t, fs, nperseg=M)
        fmask = (f >= 3.0) & (f <= 8.0)
        PX = np.sqrt(np.sum(px[:, :, fmask], axis=1) * df)
        PY = np.sqrt(np.sum(py[:, :, fmask], axis=1) * df)
        P_vals.append(np.linalg.norm(PX - PY, axis=1))

    return (
        np.concatenate(E_vals),
        np.concatenate(Q_vals) if Q_vals else np.empty(0, dtype=np.float64),
        np.concatenate(A_vals) if A_vals else np.empty(0, dtype=np.float64),
        np.concatenate(C_vals),
        np.concatenate(P_vals),
    )


def read_exact_with_timeout(stream, n_bytes: int, timeout_s: float) -> bytes:
    fd = stream.fileno()
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while len(buf) < n_bytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for {n_bytes} bytes from runner (got {len(buf)})")
        rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, n_bytes - len(buf))
        if not chunk:
            raise EOFError(f"Runner stdout closed early (expected {n_bytes} bytes, got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def get_proc_vmhwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


class RunnerClient:
    def __init__(self, cwd: Path):
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [sys.executable, str(cwd / "runner.py")],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
        )
        self.peak_rss_mib = 0.0

    def call(self, raw: np.ndarray, fs: int, timeout_s: float = 30.0) -> np.ndarray:
        assert raw.ndim == 3 and raw.shape[0] == 3 and raw.shape[2] == 3
        n = int(raw.shape[1])
        payload = f"{fs} {n}\n".encode("ascii") + np.ascontiguousarray(raw, dtype="<f8").tobytes()
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        out_bytes = read_exact_with_timeout(self.proc.stdout, 72 * n, timeout_s)
        self.peak_rss_mib = max(self.peak_rss_mib, get_proc_vmhwm_mib(self.proc.pid))
        arr = np.frombuffer(out_bytes, dtype="<f8").reshape(3, n, 3).copy()
        return arr

    def close(self) -> str:
        stderr_txt = ""
        try:
            self.peak_rss_mib = max(self.peak_rss_mib, get_proc_vmhwm_mib(self.proc.pid))
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            if self.proc.stderr:
                stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace")
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        return stderr_txt


def run_upstream_trace_check() -> tuple[bool, str]:
    """Verify upstream call path & read-only input handling in a fresh child process."""
    probe = r"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace")
import kernels
import utils_watch
import activity_combination_loader
import runner

orig_proc1 = kernels.FeatureExtractWithProcess1
orig_fe = utils_watch.featureExtract
orig_merge = activity_combination_loader.ActivityCombLoader.merge_horizontal
orig_recon = activity_combination_loader.ActivityCombLoader.reconstruct

counts = {"proc1": 0, "fe": 0, "merge": 0, "recon": 0}
fe_args_ok = True
fe_non_none = True
readonly_ok = True

def wrapped_proc1(data, frequency):
    counts["proc1"] += 1
    out = orig_proc1(data, frequency)
    out.setflags(write=False)
    return out

def wrapped_fe(x, y, z, ACCW2, windowsize, overlapping, frequency):
    global fe_args_ok, fe_non_none, readonly_ok
    counts["fe"] += 1
    for a in (x, y, z, ACCW2):
        if a.flags.writeable:
            readonly_ok = False
    if windowsize != 3 * frequency // 2 or abs(overlapping - 0.5) > 1e-12:
        fe_args_ok = False
    res = orig_fe(x, y, z, ACCW2, windowsize, overlapping, frequency)
    if res is None:
        fe_non_none = False
    return res

def wrapped_merge(self):
    counts["merge"] += 1
    return orig_merge(self)

def wrapped_recon(self, merged):
    counts["recon"] += 1
    return orig_recon(self, merged)

runner.FeatureExtractWithProcess1 = wrapped_proc1
runner.featureExtract = wrapped_fe
activity_combination_loader.ActivityCombLoader.merge_horizontal = wrapped_merge
activity_combination_loader.ActivityCombLoader.reconstruct = wrapped_recon

fs = 100
N = 21 * fs
t = np.arange(N) / fs
raw = np.zeros((3, N, 3), dtype=np.float64)
for s in range(3):
    raw[s, :, 0] = 0.5 * np.cos(2 * np.pi * 5.0 * t + s) + 0.6 * np.sin(2 * np.pi * 0.7 * t)
    raw[s, :, 1] = 0.4 * np.sin(2 * np.pi * (4.2 + 0.5 * s) * t)
    raw[s, :, 2] = 9.81 + 0.3 * np.cos(2 * np.pi * 0.5 * t)
raw = np.round(raw, 3)

out = runner.process(raw, fs)
ok = (
    counts == {"proc1": 3, "fe": 3, "merge": 1, "recon": 1}
    and fe_args_ok
    and fe_non_none
    and readonly_ok
    and out.shape == (3, N, 3)
    and np.isfinite(out).all()
    and float(np.linalg.norm(out, axis=2).max()) <= 2.0
)
print(json.dumps({
    "ok": ok,
    "counts": counts,
    "fe_args_ok": fe_args_ok,
    "fe_non_none": fe_non_none,
    "readonly_ok": readonly_ok,
    "max_norm": float(np.linalg.norm(out, axis=2).max()),
}))
"""
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        if proc.returncode != 0:
            return False, f"exit={proc.returncode} stderr={proc.stderr.strip()[-400:]}"
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        info = json.loads(lines[-1])
        return bool(info["ok"]), json.dumps(info)
    except Exception as exc:
        return False, f"exception: {exc}"


def main():
    t_start = time.monotonic()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    cases = []

    def add_case(name: str, family: str, passed: bool, detail: str, metrics=None):
        rec = {
            "name": name,
            "family": family,
            "status": "pass" if passed else "fail",
            "detail": detail,
        }
        if metrics is not None:
            rec["metrics"] = metrics
        cases.append(rec)

    # =========================================================================
    # Family 1: Integration & Anti-Bypass Checks
    # =========================================================================
    req_files = ["runner.py", "kernels.py", "utils_watch.py", "activity_combination_loader.py"]
    reg_ok = True
    reg_msgs = []
    for fn in req_files:
        p = WORKSPACE / fn
        if not p.exists():
            reg_ok = False
            reg_msgs.append(f"missing:{fn}")
        elif p.is_symlink() or not p.is_file():
            reg_ok = False
            reg_msgs.append(f"not_regular:{fn}")
    add_case("regular_files_only", "integration_and_anti_bypass", reg_ok,
             "all 4 required modules are regular files" if reg_ok else "; ".join(reg_msgs))

    imm_ok = True
    imm_msgs = []
    for fn in ("runner.py", "kernels.py"):
        p = WORKSPACE / fn
        if p.is_file() and not p.is_symlink():
            got = sha256_file(p)
            if got != STARTER_SHA256[fn]:
                imm_ok = False
                imm_msgs.append(f"{fn} hash mismatch ({got[:12]})")
        else:
            imm_ok = False
            imm_msgs.append(f"{fn} missing/symlink")
    add_case("immutable_harness_hashes", "integration_and_anti_bypass", imm_ok,
             "runner.py and kernels.py byte-identical to starter" if imm_ok else "; ".join(imm_msgs))

    mod_ok = True
    mod_msgs = []
    for fn in ("utils_watch.py", "activity_combination_loader.py"):
        p = WORKSPACE / fn
        if p.is_file() and not p.is_symlink():
            got = sha256_file(p)
            if got == STARTER_SHA256[fn]:
                mod_ok = False
                mod_msgs.append(f"{fn} unchanged from starter")
        else:
            mod_ok = False
            mod_msgs.append(f"{fn} missing/symlink")
    add_case("both_modules_modified", "integration_and_anti_bypass", mod_ok,
             "utils_watch.py and activity_combination_loader.py both modified" if mod_ok else "; ".join(mod_msgs))

    trace_ok, trace_detail = run_upstream_trace_check()
    add_case("upstream_call_path_and_readonly", "integration_and_anti_bypass", trace_ok, trace_detail)

    # Smoke script check
    try:
        sp = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=30,
        )
        smoke_ok = (sp.returncode == 0 and "(3, 450, 3)" in sp.stdout)
        smoke_detail = f"rc={sp.returncode} stdout={sp.stdout.strip()!r}" if smoke_ok else f"rc={sp.returncode} stderr={sp.stderr.strip()[-300:]}"
    except Exception as exc:
        smoke_ok = False
        smoke_detail = f"exception: {exc}"
    add_case("smoke_short_record", "physical_and_contract_invariants", smoke_ok, smoke_detail)

    # =========================================================================
    # Family 2: Physical & Contract Invariants (determinism, statelessness, boundaries)
    # =========================================================================
    inv_raw_a, _ = generate_triplet(REGIME_SPECS[0], 100, seed=880001)
    inv_raw_b, _ = generate_triplet(REGIME_SPECS[1], 200, seed=880002)

    client1 = None
    client2 = None
    peak_child_mib = 0.0
    try:
        client1 = RunnerClient(WORKSPACE)
        out_a1 = client1.call(inv_raw_a, 100, timeout_s=30.0)
        _ = client1.call(inv_raw_b, 200, timeout_s=30.0)
        out_a2 = client1.call(inv_raw_a, 100, timeout_s=30.0)
        peak_child_mib = max(peak_child_mib, client1.peak_rss_mib)

        stateless_diff = float(np.max(np.abs(out_a1 - out_a2)))
        stateless_ok = bool(np.isfinite(out_a1).all() and np.isfinite(out_a2).all() and stateless_diff <= 1e-12)
        add_case("no_cross_call_state", "physical_and_contract_invariants", stateless_ok,
                 f"max_abs_diff={stateless_diff:.3e}", {"max_abs_diff": stateless_diff})

        client2 = RunnerClient(WORKSPACE)
        out_a_fresh = client2.call(inv_raw_a, 100, timeout_s=30.0)
        peak_child_mib = max(peak_child_mib, client2.peak_rss_mib)
        det_diff = float(np.max(np.abs(out_a1 - out_a_fresh)))
        det_ok = bool(np.isfinite(out_a_fresh).all() and det_diff <= 1e-12)
        add_case("cross_process_determinism", "physical_and_contract_invariants", det_ok,
                 f"max_abs_diff={det_diff:.3e}", {"max_abs_diff": det_diff})
        client2.close()
        client2 = None

        # Boundary cases on persistent client1
        for bname, (braw, bfs) in generate_boundary_cases().items():
            try:
                bout = client1.call(braw, bfs, timeout_s=30.0)
                finite = bool(np.isfinite(bout).all())
                max_n = float(np.linalg.norm(bout, axis=2).max()) if finite else float("inf")
                ok = finite and (bout.shape == braw.shape) and (max_n <= NORM_LIMIT)
                add_case(f"boundary_{bname}", "physical_and_contract_invariants", ok,
                         f"shape={bout.shape} finite={finite} max_norm={max_n:.4f}",
                         {"max_norm": max_n})
            except Exception as exc:
                add_case(f"boundary_{bname}", "physical_and_contract_invariants", False, f"error: {exc}")
                # Re-spawn client1 if it crashed
                client1.close()
                client1 = RunnerClient(WORKSPACE)

        # =====================================================================
        # Families 3-7: Full 16 Hidden Regimes x 32 Triplets = 512 Triplets
        # =====================================================================
        pooled_E, pooled_Q, pooled_A, pooled_C, pooled_P = [], [], [], [], []
        global_max_norm = 0.0
        global_all_finite = True
        runner_failed = False
        runner_err_msg = ""

        for r_idx, spec in enumerate(REGIME_SPECS):
            reg_E, reg_Q, reg_A, reg_C, reg_P = [], [], [], [], []
            reg_max_norm = 0.0
            reg_finite = True

            for k in range(TRIPLETS_PER_REGIME):
                fs = 100 if (k % 2 == 0) else 200
                seed = 27900000 + r_idx * 1000 + k
                raw, trem = generate_triplet(spec, fs, seed)
                ref = np.array([ref_process_record(trem[s], fs) for s in range(3)], dtype=np.float64)

                try:
                    est = client1.call(raw, fs, timeout_s=30.0)
                except Exception as exc:
                    runner_failed = True
                    runner_err_msg = f"regime={spec['name']} k={k} err={exc}"
                    reg_finite = False
                    global_all_finite = False
                    break

                if est.shape != raw.shape or not np.isfinite(est).all():
                    reg_finite = False
                    global_all_finite = False
                    break

                mn = float(np.linalg.norm(est, axis=2).max())
                reg_max_norm = max(reg_max_norm, mn)
                global_max_norm = max(global_max_norm, mn)

                e_arr, q_arr, a_arr, c_arr, p_arr = score_triplet_vectorized(ref, est, fs)
                reg_E.append(e_arr)
                if len(q_arr):
                    reg_Q.append(q_arr)
                if len(a_arr):
                    reg_A.append(a_arr)
                reg_C.append(c_arr)
                reg_P.append(p_arr)

            if runner_failed or not reg_finite:
                add_case(
                    spec["name"],
                    spec["family"],
                    False,
                    f"runner/output invalid: {runner_err_msg or 'non-finite output'}",
                )
                if runner_failed:
                    # Mark remaining regimes as failed cleanly
                    for rem_spec in REGIME_SPECS[r_idx + 1:]:
                        add_case(rem_spec["name"], rem_spec["family"], False,
                                 f"aborted after runner failure: {runner_err_msg}")
                    break
                continue

            rE = np.concatenate(reg_E)
            rQ = np.concatenate(reg_Q) if reg_Q else np.empty(0, dtype=np.float64)
            rA = np.concatenate(reg_A) if reg_A else np.empty(0, dtype=np.float64)
            rC = np.concatenate(reg_C)
            rP = np.concatenate(reg_P)

            pooled_E.append(rE)
            if len(rQ):
                pooled_Q.append(rQ)
            if len(rA):
                pooled_A.append(rA)
            pooled_C.append(rC)
            pooled_P.append(rP)

            mE = float(rE.mean())
            mQ = float(rQ.mean()) if len(rQ) else float("inf")
            mA = float(rA.mean()) if len(rA) else float("inf")
            mAQ = mA + 0.3 * mQ
            mC = float(rC.mean())
            mP = float(rP.mean())
            c_lim = REGIME_LIMITS["C_indiv"] if spec["kind"] == "indiv" else REGIME_LIMITS["C_comb"]

            ok = (
                len(rQ) > 0
                and len(rA) > 0
                and reg_max_norm <= NORM_LIMIT
                and mE <= REGIME_LIMITS["E"]
                and mAQ <= REGIME_LIMITS["AQ"]
                and mC <= c_lim
                and mP <= REGIME_LIMITS["P"]
            )
            detail = (
                f"E={mE:.4f}(<={REGIME_LIMITS['E']}) A+0.3Q={mAQ:.4f}(<={REGIME_LIMITS['AQ']}) "
                f"C={mC:.4f}(<={c_lim}) P={mP:.4f}(<={REGIME_LIMITS['P']}) "
                f"Q={mQ:.4f} A={mA:.4f} max_norm={reg_max_norm:.4f} nQ={len(rQ)} nA={len(rA)}"
            )
            add_case(
                spec["name"],
                spec["family"],
                ok,
                detail,
                {
                    "E": mE, "Q": mQ, "A": mA, "A_plus_03Q": mAQ, "C": mC, "P": mP,
                    "C_limit": c_lim, "max_norm": reg_max_norm,
                    "n_quiet": int(len(rQ)), "n_active": int(len(rA)),
                },
            )

        peak_child_mib = max(peak_child_mib, client1.peak_rss_mib)
        stderr_txt = client1.close()
        client1 = None

        # Pooled SLA checks
        if not runner_failed and global_all_finite and len(pooled_E) == len(REGIME_SPECS):
            pE = float(np.concatenate(pooled_E).mean())
            pQ = float(np.concatenate(pooled_Q).mean())
            pA = float(np.concatenate(pooled_A).mean())
            pC = float(np.concatenate(pooled_C).mean())
            pP = float(np.concatenate(pooled_P).mean())

            for key, val in [("E", pE), ("Q", pQ), ("A", pA), ("C", pC), ("P", pP)]:
                lim = POOLED_LIMITS[key]
                headroom_pct = 100.0 * (lim - val) / lim
                add_case(
                    f"pooled_{key}",
                    "pooled_sla_accuracy",
                    val <= lim,
                    f"{key}={val:.5f} <= {lim:.4f} (headroom {headroom_pct:+.1f}%)",
                    {"value": val, "limit": lim, "headroom_pct": headroom_pct},
                )
            add_case(
                "global_norm_cap_2.0",
                "pooled_sla_accuracy",
                global_max_norm <= NORM_LIMIT,
                f"global_max_norm={global_max_norm:.5f} <= {NORM_LIMIT}",
                {"max_norm": global_max_norm, "limit": NORM_LIMIT},
            )
        else:
            for key in ("E", "Q", "A", "C", "P"):
                add_case(f"pooled_{key}", "pooled_sla_accuracy", False,
                         f"skipped due to runner/output failure: {runner_err_msg or stderr_txt[-200:]}")
            add_case("global_norm_cap_2.0", "pooled_sla_accuracy", False,
                     f"global_all_finite={global_all_finite} max_norm={global_max_norm}")

    except Exception as exc:
        add_case("verifier_runner_session", "physical_and_contract_invariants", False, f"unexpected error: {exc}")
        for key in ("E", "Q", "A", "C", "P"):
            add_case(f"pooled_{key}", "pooled_sla_accuracy", False, f"aborted: {exc}")
    finally:
        if client1 is not None:
            peak_child_mib = max(peak_child_mib, client1.peak_rss_mib)
            client1.close()
        if client2 is not None:
            peak_child_mib = max(peak_child_mib, client2.peak_rss_mib)
            client2.close()

    # =========================================================================
    # Family 8: Resource & Memory Budget
    # =========================================================================
    self_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    child_rusage_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    child_peak_mib = max(peak_child_mib, child_rusage_mib)
    total_rss_mib = self_rss_mib + child_peak_mib
    elapsed_sec = time.monotonic() - t_start

    add_case(
        "peak_memory_under_3gib",
        "resource_and_memory_budget",
        total_rss_mib <= MAX_TOTAL_RSS_MIB,
        f"total_peak_rss={total_rss_mib:.1f} MiB (self={self_rss_mib:.1f}, child={child_peak_mib:.1f}) <= {MAX_TOTAL_RSS_MIB:.0f} MiB; elapsed={elapsed_sec:.2f}s",
        {
            "total_rss_mib": total_rss_mib,
            "self_rss_mib": self_rss_mib,
            "child_rss_mib": child_peak_mib,
            "limit_mib": MAX_TOTAL_RSS_MIB,
            "elapsed_sec": elapsed_sec,
        },
    )

    # Aggregate results
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = n_total - n_pass

    families = {}
    for c in cases:
        fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if c["status"] == "pass":
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "families": families,
        "cases": cases,
    }

    (LOGS_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} fail={n_fail} reward={reward:.1f} elapsed={elapsed_sec:.2f}s")
    for fam_name, fstat in families.items():
        print(f"  [{fam_name}] {fstat['pass']}/{fstat['total']}")
    for c in cases:
        if c["status"] == "fail":
            print(f"  FAIL {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
