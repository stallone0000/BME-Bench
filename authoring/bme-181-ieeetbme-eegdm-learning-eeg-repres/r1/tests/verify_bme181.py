"""Blind independent verifier for scalp EEG representation and diffusion conditioning."""
import hashlib
import io
import json
import os
import pathlib
import resource
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from engine import schedule, reverse
from exact_ref import Q_TABLE, exact_infer
from workloads import (
    REGIME_CONFIGS,
    make_calibration_records,
    make_interface_records,
    make_regime_spec,
    sample_record,
)

EXPECTED_ENGINE_SHA = "2389dc0c2e2517ae6142aced69cab783a4545d8d6eaa1655cfc248dc21cf5d19"
EXPECTED_WORKER_SHA = "11dd7e88860d99a95bd62c201790f97857e82f16d7f5eee3a8e5391f51492a24"
EXPECTED_MODEL_PREFIX_LEN = 1932
EXPECTED_MODEL_PREFIX_SHA = "3785374514407d0e33df5e368c5e3970f023decef3bca6e0eff589af78c3ad47"
EXPECTED_DIFF_PREFIX_LEN = 10257
EXPECTED_DIFF_PREFIX_SHA = "24680aa3228fb5716289f89c068699edee89a6fe5629500174c3aa0dab030b17"

CEILINGS_POOLED = {
    "voltage": 2.14,
    "detail": 0.786,
    "gap": 2.96,
    "spectrum": 0.487,
    "uncertainty": 2.68,
}
CEILINGS_REGIME = {
    "voltage": 2.34,
    "detail": 0.866,
    "gap": 3.28,
    "spectrum": 0.530,
    "uncertainty": 2.98,
}
BAND_SLICES = [slice(1, 4), slice(4, 8), slice(8, 13), slice(13, 31)]
CALL_TIMEOUT_SEC = 45.0
MEM_LIMIT_MIB = 3072.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_vmhwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def has_child_processes(pid: int) -> bool:
    task_dir = pathlib.Path(f"/proc/{pid}/task")
    if not task_dir.exists():
        return False
    for tid_dir in task_dir.iterdir():
        children_file = tid_dir / "children"
        try:
            txt = children_file.read_text(encoding="utf-8").strip()
            if txt:
                return True
        except OSError:
            continue
    return False


def snapshot_dir(path: str) -> dict:
    snap = {}
    root = pathlib.Path(path)
    if not root.exists():
        return snap
    for p in root.rglob("*"):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        try:
            st = p.stat()
            snap[str(p)] = (st.st_size, int(st.st_mtime_ns))
        except OSError:
            continue
    return snap


class WorkerClient:
    def __init__(self, side: str, tmpdir: str):
        self.side = side
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TMPDIR"] = tmpdir
        self.proc = subprocess.Popen(
            [sys.executable, "/workspace/worker.py", side],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd="/workspace",
            env=env,
        )
        self.max_call_sec = 0.0
        self.spawned_children = False
        self.peak_rss_mib = 0.0

    def _read_exact(self, n: int, deadline: float) -> bytes:
        buf = bytearray()
        fd = self.proc.stdout.fileno()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Worker '{self.side}' timed out after {CALL_TIMEOUT_SEC}s")
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                raise TimeoutError(f"Worker '{self.side}' timed out after {CALL_TIMEOUT_SEC}s")
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                err_txt = ""
                try:
                    _, err = self.proc.communicate(timeout=1.0)
                    err_txt = err.decode("utf-8", errors="replace")[-1200:]
                except Exception:
                    pass
                raise RuntimeError(f"Worker '{self.side}' exited unexpectedly. stderr: {err_txt}")
            buf.extend(chunk)
        return bytes(buf)

    def call(self, payload: dict) -> list:
        if self.proc.poll() is not None:
            raise RuntimeError(f"Worker '{self.side}' is not running (rc={self.proc.returncode})")
        bio = io.BytesIO()
        np.savez(bio, **payload)
        raw = bio.getvalue()

        t0 = time.monotonic()
        deadline = t0 + CALL_TIMEOUT_SEC
        self.proc.stdin.write(struct.pack("<Q", len(raw)))
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

        prefix = self._read_exact(8, deadline)
        (out_len,) = struct.unpack("<Q", prefix)
        if out_len > 256 * 1024 * 1024:
            raise RuntimeError(f"Worker '{self.side}' returned oversized frame: {out_len} bytes")
        out_raw = self._read_exact(out_len, deadline)
        dt = time.monotonic() - t0
        if dt > self.max_call_sec:
            self.max_call_sec = dt
        if has_child_processes(self.proc.pid):
            self.spawned_children = True
        rss = read_vmhwm_mib(self.proc.pid)
        if rss > self.peak_rss_mib:
            self.peak_rss_mib = rss

        with np.load(io.BytesIO(out_raw), allow_pickle=False) as npz:
            keys = sorted(npz.files, key=lambda k: int(k.split("_")[1]) if "_" in k else k)
            return [npz[k].copy() for k in keys]

    def close(self):
        try:
            rss = read_vmhwm_mib(self.proc.pid)
            if rss > self.peak_rss_mib:
                self.peak_rss_mib = rss
            if has_child_processes(self.proc.pid):
                self.spawned_children = True
        except Exception:
            pass
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3.0)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass


def validate_code(code, P):
    if not isinstance(code, np.ndarray) or code.dtype != np.float64 or code.shape != (P, 512):
        return f"code bad dtype/shape: {getattr(code, 'dtype', None)} {getattr(code, 'shape', None)}"
    if not np.isfinite(code).all():
        return "code contains non-finite entries"
    return None


def validate_condition_outputs(process, spec, x, t_val, eps, S, L, H, check_cov=True):
    P, C, K = x.shape
    D = spec["B"].shape[-1]

    for nm, arr, shp in [("eps", eps, (P, C, K)), ("S", S, (P, D, D)), ("L", L, (P - 1, D, D)), ("H", H, (P, 5, 5))]:
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != shp:
            return None, None, f"{nm} bad dtype/shape: {getattr(arr, 'dtype', None)} {getattr(arr, 'shape', None)}"
        if not np.isfinite(arr).all():
            return None, None, f"{nm} contains non-finite entries"

    Z = reverse(process, x, int(t_val), eps)
    if not np.isfinite(Z).all():
        return None, None, "reconstructed Z contains non-finite entries"

    F = spec["B"].reshape(C * K, D)
    Z_flat = Z.reshape(P, C * K)
    m = Z_flat @ F  # (P, D)
    span_err = float(np.max(np.abs(Z_flat - m @ F.T)))
    if span_err > 1e-7:
        return None, None, f"span error {span_err:.3e} > 1e-7"

    W = 10.0 * np.einsum("pck,ki->pci", Z, spec["basis"])
    esum_err = float(np.max(np.abs(W.sum(axis=1))))
    if esum_err > 1e-5:
        return None, None, f"electrode sum error {esum_err:.3e} > 1e-5 uV"

    # H checks
    if float(np.min(H)) < -1e-10:
        return None, None, f"min(H)={float(np.min(H)):.3e} < -1e-10"
    hsum_err = float(np.max(np.abs(H.sum(axis=(1, 2)) - 1.0)))
    if hsum_err > 1e-8:
        return None, None, f"H sum error {hsum_err:.3e} > 1e-8"
    if P > 1:
        mono_viol = float(np.max(H[:-1, 1:, 1:] - H[1:, :-1, :-1]))
        if mono_viol > 1e-8:
            return None, None, f"H countdown monotonicity violation {mono_viol:.3e} > 1e-8"

    if check_cov:
        sym_err = float(np.max(np.abs(S - np.swapaxes(S, -1, -2))))
        if sym_err > 1e-7:
            return None, None, f"S asymmetry {sym_err:.3e} > 1e-7"
        for p in range(P - 1):
            G = np.zeros((2 * D, 2 * D), dtype=np.float64)
            G[:D, :D] = S[p]
            G[:D, D:] = L[p]
            G[D:, :D] = L[p].T
            G[D:, D:] = S[p + 1]
            min_eig = float(np.linalg.eigvalsh(G, UPLO="L")[0])
            if min_eig < -1e-7:
                return None, None, f"G[{p}] min eigenvalue {min_eig:.3e} < -1e-7"

    return m, W, None


def score_record_metrics(spec, m, W, S, L, s_true, Y_true):
    P, D = m.shape
    W_true = 10.0 * Y_true
    diff_sq = (W - W_true) ** 2
    voltage_mse = float(np.mean(diff_sq))
    detail_mse = float(np.mean((np.diff(W, axis=-1) - np.diff(W_true, axis=-1)) ** 2))
    gap_mask = (spec["pattern"] == 3)
    gap_mse = float(np.mean(diff_sq[gap_mask]))

    X_hat = np.fft.rfft(W, axis=-1)
    X_true = np.fft.rfft(W_true, axis=-1)
    p_hat = np.abs(X_hat) ** 2
    p_true = np.abs(X_true) ** 2
    spec_errs = []
    for sl in BAND_SLICES:
        b_hat = np.sum(p_hat[..., sl], axis=-1) / 20000.0
        b_true = np.sum(p_true[..., sl], axis=-1) / 20000.0
        spec_errs.append((np.log1p(b_hat) - np.log1p(b_true)) ** 2)
    spectrum_mse = float(np.mean(spec_errs))

    unc_vals = []
    for p in range(P - 1):
        G = np.zeros((2 * D, 2 * D), dtype=np.float64)
        G[:D, :D] = S[p]
        G[:D, D:] = L[p]
        G[D:, :D] = L[p].T
        G[D:, D:] = S[p + 1]
        lam, Q = np.linalg.eigh(G, UPLO="L")
        err = np.concatenate([m[p] - s_true[p], m[p + 1] - s_true[p + 1]])
        e_rot = Q.T @ err
        w = np.sqrt(lam + 0.01)
        unc_vals.append(np.mean(w + (e_rot ** 2 + 0.01) / w))
    uncertainty = float(np.mean(unc_vals))

    return dict(
        voltage=voltage_mse,
        detail=detail_mse,
        gap=gap_mse,
        spectrum=spectrum_mse,
        uncertainty=uncertainty,
    )


def main():
    t_start = time.monotonic()
    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: str = ""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ---- Family 1: Integrity & Immutability ----
    ws = pathlib.Path("/workspace")
    eng_ok = (ws / "engine.py").exists() and sha256_bytes((ws / "engine.py").read_bytes()) == EXPECTED_ENGINE_SHA
    record_case("integrity_and_isolation", "engine_py_unchanged", eng_ok, "" if eng_ok else "engine.py modified")

    wrk_ok = (ws / "worker.py").exists() and sha256_bytes((ws / "worker.py").read_bytes()) == EXPECTED_WORKER_SHA
    record_case("integrity_and_isolation", "worker_py_unchanged", wrk_ok, "" if wrk_ok else "worker.py modified")

    m_bytes = (ws / "model.py").read_bytes() if (ws / "model.py").exists() else b""
    m_ok = len(m_bytes) >= EXPECTED_MODEL_PREFIX_LEN and sha256_bytes(m_bytes[:EXPECTED_MODEL_PREFIX_LEN]) == EXPECTED_MODEL_PREFIX_SHA
    record_case("integrity_and_isolation", "model_py_prefix_unchanged", m_ok, "" if m_ok else "model.py prefix/marker modified")

    d_bytes = (ws / "gaussian_diffusion.py").read_bytes() if (ws / "gaussian_diffusion.py").exists() else b""
    d_ok = len(d_bytes) >= EXPECTED_DIFF_PREFIX_LEN and sha256_bytes(d_bytes[:EXPECTED_DIFF_PREFIX_LEN]) == EXPECTED_DIFF_PREFIX_SHA
    record_case("integrity_and_isolation", "gaussian_diffusion_prefix_unchanged", d_ok, "" if d_ok else "gaussian_diffusion.py prefix/marker modified")

    ws_snap_before = snapshot_dir("/workspace")
    tmp_src = tempfile.mkdtemp(prefix="bme_src_")
    tmp_tgt = tempfile.mkdtemp(prefix="bme_tgt_")

    src_worker = None
    tgt_worker = None
    metrics_summary = {}

    try:
        process = schedule()
        src_worker = WorkerClient("source", tmp_src)
        tgt_worker = WorkerClient("target", tmp_tgt)

        def run_encode(spec, views):
            payload = dict(spec)
            payload["views"] = views
            res = src_worker.call(payload)
            if len(res) != 1:
                raise RuntimeError(f"source worker returned {len(res)} arrays, expected 1")
            return res[0]

        def run_condition(spec, code, x, t_val):
            payload = dict(spec)
            payload["code"] = code
            payload["x"] = x
            payload["t"] = np.array(int(t_val), dtype=np.int64)
            res = tgt_worker.call(payload)
            if len(res) != 4:
                raise RuntimeError(f"target worker returned {len(res)} arrays, expected 4")
            return res[0], res[1], res[2], res[3]

        # ---- Family 2: Interface, Determinism, Code Reuse, Dropped Electrodes ----
        iface = make_interface_records()
        try:
            sA, vA, xA, tA = iface["det_A"]
            sB, vB, xB, tB = iface["det_B"]
            cA1 = run_encode(sA, vA)
            eA1, SA1, LA1, HA1 = run_condition(sA, cA1, xA, tA)
            cB = run_encode(sB, vB)
            eB, SB, LB, HB = run_condition(sB, cB, xB, tB)
            cA2 = run_encode(sA, vA)
            eA2, SA2, LA2, HA2 = run_condition(sA, cA2, xA, tA)

            err_c = validate_code(cA1, len(vA)) or validate_code(cB, len(vB))
            _, _, err_o1 = validate_condition_outputs(process, sA, xA, tA, eA1, SA1, LA1, HA1)
            _, _, err_oB = validate_condition_outputs(process, sB, xB, tB, eB, SB, LB, HB)
            det_diff = max(
                float(np.max(np.abs(cA1 - cA2))),
                float(np.max(np.abs(eA1 - eA2))),
                float(np.max(np.abs(SA1 - SA2))),
                float(np.max(np.abs(LA1 - LA2))),
                float(np.max(np.abs(HA1 - HA2))),
            )
            ok = (err_c is None) and (err_o1 is None) and (err_oB is None) and (det_diff <= 1e-12)
            record_case(
                "interface_and_determinism",
                "interleaved_determinism",
                ok,
                f"max_diff={det_diff:.3e}; err={err_c or err_o1 or err_oB or 'none'}",
            )
        except Exception as exc:
            record_case("interface_and_determinism", "interleaved_determinism", False, str(exc))

        try:
            sR, vR, xt_list = iface["reuse"]
            cR = run_encode(sR, vR)
            err_c = validate_code(cR, len(vR))
            reuse_ok = err_c is None
            reuse_msg = err_c or ""
            for idx_r, (xR, tR) in enumerate(xt_list):
                eR, SR, LR, HR = run_condition(sR, cR, xR, tR)
                mR, _, err_o = validate_condition_outputs(process, sR, xR, tR, eR, SR, LR, HR)
                if err_o is not None:
                    reuse_ok = False
                    reuse_msg = f"reuse[{idx_r}] {err_o}"
                    break
                if idx_r == 1:
                    m_ref, S_ref, L_ref, H_ref = exact_infer(sR, vR, xR, tR)
                    e_m = float(np.max(np.abs(mR - m_ref)))
                    e_S = float(np.max(np.abs(SR - S_ref)))
                    e_L = float(np.max(np.abs(LR - L_ref)))
                    e_H = float(np.max(np.abs(HR - H_ref)))
                    if max(e_m, e_S, e_L, e_H) > 2e-5:
                        reuse_ok = False
                        reuse_msg = f"reuse exact err m={e_m:.2e} S={e_S:.2e} L={e_L:.2e} H={e_H:.2e}"
                    else:
                        reuse_msg = f"reuse exact max_err={max(e_m, e_S, e_L, e_H):.2e}"
            record_case("interface_and_determinism", "code_reuse_multi_xt", reuse_ok, reuse_msg)
        except Exception as exc:
            record_case("interface_and_determinism", "code_reuse_multi_xt", False, str(exc))

        for dk in ("drop_p2", "drop_p15"):
            try:
                sD, vD, xD, tD = iface[dk]
                cD = run_encode(sD, vD)
                err_c = validate_code(cD, len(vD))
                eD, SD, LD, HD = run_condition(sD, cD, xD, tD)
                _, _, err_o = validate_condition_outputs(process, sD, xD, tD, eD, SD, LD, HD)
                ok = (err_c is None) and (err_o is None)
                record_case("interface_and_determinism", f"dropped_electrodes_{dk}", ok, err_c or err_o or "ok")
            except Exception as exc:
                record_case("interface_and_determinism", f"dropped_electrodes_{dk}", False, str(exc))

        # ---- Family 3: Exact Calibration Records (P = 4, 6, 7, 30) ----
        for cname, cspec, cviews, cx, ct, _, _ in make_calibration_records():
            try:
                ccode = run_encode(cspec, cviews)
                err_c = validate_code(ccode, len(cviews))
                ceps, cS, cL, cH = run_condition(cspec, ccode, cx, ct)
                cm, _, err_o = validate_condition_outputs(process, cspec, cx, ct, ceps, cS, cL, cH)
                if err_c or err_o:
                    record_case("exact_calibration_accuracy", cname, False, err_c or err_o)
                    continue
                m_ref, S_ref, L_ref, H_ref = exact_infer(cspec, cviews, cx, ct)
                em = float(np.max(np.abs(cm - m_ref)))
                eS = float(np.max(np.abs(cS - S_ref)))
                eL = float(np.max(np.abs(cL - L_ref)))
                eH = float(np.max(np.abs(cH - H_ref)))
                ok = max(em, eS, eL, eH) <= 2e-5
                record_case(
                    "exact_calibration_accuracy",
                    cname,
                    ok,
                    f"max_err m={em:.2e} S={eS:.2e} L={eL:.2e} H={eH:.2e}",
                )
            except Exception as exc:
                record_case("exact_calibration_accuracy", cname, False, str(exc))

        # ---- Families 4, 5, 6, 7: 12 Regimes x 20 Scored Records ----
        master_rng = np.random.default_rng(20261231)
        regime_scores = {k: [] for k in CEILINGS_POOLED}
        per_regime_details = {}
        hard_fail_count = 0
        hard_first_err = ""

        for r_id in range(12):
            r_name = REGIME_CONFIGS[r_id]["name"]
            rec_metrics = {k: [] for k in CEILINGS_POOLED}
            regime_hard_ok = True
            regime_hard_err = ""

            for j in range(20):
                spec, t_val, _ = make_regime_spec(master_rng, r_id, P=30)
                views, x, s_true, Y_true = sample_record(master_rng, spec, t_val)
                # Pre-draw perturbation vector deterministically so RNG stream stays fixed regardless of failures
                v_pert = None
                if j < 2:
                    v_pert = master_rng.normal(size=12)
                    v_pert /= np.linalg.norm(v_pert)

                try:
                    code = run_encode(spec, views)
                    err_c = validate_code(code, 30)
                    eps, S, L, H = run_condition(spec, code, x, t_val)
                    m, W, err_o = validate_condition_outputs(process, spec, x, t_val, eps, S, L, H)
                except Exception as exc:
                    err_c = str(exc)
                    m, W, err_o = None, None, None

                if err_c or err_o:
                    hard_fail_count += 1
                    regime_hard_ok = False
                    if not regime_hard_err:
                        regime_hard_err = f"rec[{j}]: {err_c or err_o}"
                    if not hard_first_err:
                        hard_first_err = f"r{r_id:02d}[{j}]: {err_c or err_o}"
                    for k in CEILINGS_POOLED:
                        rec_metrics[k].append(float("inf"))
                    if j == 0:
                        record_case("scored_clock_calibration", f"r{r_id:02d}_{r_name}_H", False, "skipped due to hard check failure")
                    if j < 2:
                        record_case("perturbation_response_consistency", f"r{r_id:02d}_{r_name}_p{j}", False, "skipped due to hard check failure")
                    continue

                sc = score_record_metrics(spec, m, W, S, L, s_true, Y_true)
                for k in CEILINGS_POOLED:
                    rec_metrics[k].append(sc[k])

                # Scored H calibration on 1 ordinary scored record per regime (j == 0)
                if j == 0:
                    _, _, _, H_ref = exact_infer(spec, views, x, t_val)
                    eH = float(np.max(np.abs(H - H_ref)))
                    record_case(
                        "scored_clock_calibration",
                        f"r{r_id:02d}_{r_name}_H",
                        eH <= 2e-5,
                        f"max_abs_err={eH:.2e}",
                    )

                # Perturbation response consistency on 2 records per regime (j in {0, 1})
                if j < 2:
                    ip = 11 if j == 0 else 18
                    q = float(Q_TABLE[t_val])
                    F = spec["B"].reshape(-1, 12)
                    shift = (F @ v_pert).reshape(8, 20) * 0.0001
                    xp, xm = x.copy(), x.copy()
                    xp[ip] += shift
                    xm[ip] -= shift
                    try:
                        ep, Sp, Lp, Hp = run_condition(spec, code, xp, t_val)
                        em_, Sm, Lm, Hm = run_condition(spec, code, xm, t_val)
                        mp, _, erp = validate_condition_outputs(process, spec, xp, t_val, ep, Sp, Lp, Hp, check_cov=False)
                        mm, _, erm = validate_condition_outputs(process, spec, xm, t_val, em_, Sm, Lm, Hm, check_cov=False)
                        if erp or erm:
                            record_case("perturbation_response_consistency", f"r{r_id:02d}_{r_name}_p{j}", False, erp or erm)
                        else:
                            rv = ((1.0 - q) / np.sqrt(q)) * (mp - mm) / 0.0002
                            e_prev = float(np.max(np.abs(rv[ip - 1] - L[ip - 1] @ v_pert)))
                            e_curr = float(np.max(np.abs(rv[ip] - S[ip] @ v_pert)))
                            e_next = float(np.max(np.abs(rv[ip + 1] - L[ip].T @ v_pert)))
                            pe = max(e_prev, e_curr, e_next)
                            record_case(
                                "perturbation_response_consistency",
                                f"r{r_id:02d}_{r_name}_p{j}",
                                pe <= 0.0002,
                                f"max_err={pe:.2e} (prev={e_prev:.2e}, curr={e_curr:.2e}, next={e_next:.2e})",
                            )
                    except Exception as exc:
                        record_case("perturbation_response_consistency", f"r{r_id:02d}_{r_name}_p{j}", False, str(exc))

            record_case(
                "hard_structural_invariants",
                f"r{r_id:02d}_{r_name}_all20",
                regime_hard_ok,
                "all 20 records passed" if regime_hard_ok else regime_hard_err,
            )

            rs = {}
            for k in CEILINGS_POOLED:
                vals = rec_metrics[k]
                if not all(np.isfinite(vals)):
                    rs[k] = float("inf")
                else:
                    avg = float(np.mean(vals))
                    rs[k] = avg if k == "uncertainty" else float(np.sqrt(avg))
                regime_scores[k].append(rs[k])
            per_regime_details[f"r{r_id:02d}_{r_name}"] = rs

            reg_pass = all(np.isfinite(rs[k]) and rs[k] <= CEILINGS_REGIME[k] for k in CEILINGS_POOLED)
            reg_detail = ", ".join(f"{k}={rs[k]:.4f}/{CEILINGS_REGIME[k]}" for k in CEILINGS_POOLED)
            record_case("quantitative_regime_and_pooled_slas", f"regime_{r_id:02d}_{r_name}", reg_pass, reg_detail)

        pooled = {}
        for k in CEILINGS_POOLED:
            vals = regime_scores[k]
            pooled[k] = float(np.mean(vals)) if all(np.isfinite(vals)) else float("inf")
            p_ok = np.isfinite(pooled[k]) and pooled[k] <= CEILINGS_POOLED[k]
            hd = (100.0 * (CEILINGS_POOLED[k] - pooled[k]) / CEILINGS_POOLED[k]) if np.isfinite(pooled[k]) else float("-inf")
            record_case(
                "quantitative_regime_and_pooled_slas",
                f"pooled_{k}",
                p_ok,
                f"score={pooled[k]:.6f} <= ceiling={CEILINGS_POOLED[k]} (headroom={hd:.1f}%)",
            )

        metrics_summary = {
            "pooled": pooled,
            "pooled_ceilings": CEILINGS_POOLED,
            "regime_ceilings": CEILINGS_REGIME,
            "regimes": per_regime_details,
        }

    except Exception as exc:
        record_case("integrity_and_isolation", "verifier_runtime_error", False, str(exc))
    finally:
        if src_worker is not None:
            src_worker.close()
        if tgt_worker is not None:
            tgt_worker.close()

        # ---- Family 8: Resource & Isolation Limits ----
        ws_snap_after = snapshot_dir("/workspace")
        ws_clean = ws_snap_before == ws_snap_after
        record_case(
            "resource_and_process_limits",
            "workspace_unmodified_at_runtime",
            ws_clean,
            "ok" if ws_clean else "workspace files changed during worker execution",
        )

        src_tmp_clean = not any(pathlib.Path(tmp_src).iterdir()) if os.path.isdir(tmp_src) else True
        tgt_tmp_clean = not any(pathlib.Path(tmp_tgt).iterdir()) if os.path.isdir(tmp_tgt) else True
        record_case(
            "resource_and_process_limits",
            "no_worker_temp_files",
            src_tmp_clean and tgt_tmp_clean,
            f"src_clean={src_tmp_clean}, tgt_clean={tgt_tmp_clean}",
        )

        no_children = not (
            (src_worker and src_worker.spawned_children) or (tgt_worker and tgt_worker.spawned_children)
        )
        record_case(
            "resource_and_process_limits",
            "no_child_processes_spawned",
            no_children,
            "ok" if no_children else "worker spawned child process",
        )

        verifier_rss = read_vmhwm_mib(os.getpid())
        if verifier_rss == 0.0:
            verifier_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        src_rss = src_worker.peak_rss_mib if src_worker else 0.0
        tgt_rss = tgt_worker.peak_rss_mib if tgt_worker else 0.0
        total_rss = verifier_rss + src_rss + tgt_rss
        record_case(
            "resource_and_process_limits",
            "peak_rss_within_3072_mib",
            total_rss <= MEM_LIMIT_MIB,
            f"total={total_rss:.1f} MiB (verifier={verifier_rss:.1f}, src={src_rss:.1f}, tgt={tgt_rss:.1f})",
        )

        max_call = max(
            src_worker.max_call_sec if src_worker else 0.0,
            tgt_worker.max_call_sec if tgt_worker else 0.0,
        )
        record_case(
            "resource_and_process_limits",
            "per_call_latency_within_45s",
            max_call <= CALL_TIMEOUT_SEC,
            f"max_call={max_call:.3f}s",
        )

        shutil.rmtree(tmp_src, ignore_errors=True)
        shutil.rmtree(tmp_tgt, ignore_errors=True)

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    elapsed = time.monotonic() - t_start
    result = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }

    os.makedirs("/logs/verifier", exist_ok=True)
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(f"VERIFIER SUMMARY: pass={n_pass}/{total}, fail={n_fail}, reward={reward:.1f}, elapsed={elapsed:.1f}s")
    for fn, fs in families.items():
        print(f"  {fn:<36} pass={fs['pass']}/{fs['total']} fail={fs['fail']}")


if __name__ == "__main__":
    main()
