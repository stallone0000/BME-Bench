#!/usr/bin/env python3
"""Blind independent verifier for arterial inflation and pulse perfusion bench."""
from __future__ import annotations

import concurrent.futures
import ctypes as ct
import gzip
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

NOBODY_UID = 65534
NOBODY_GID = 65534

MAX_FILE_BYTES = 1024 * 1024            # 1 MiB per submitted file
MAX_AS_BYTES = 2600 * 1024 * 1024       # 2600 MiB per-process address space
MAX_FSIZE_BYTES = 64 * 1024 * 1024      # 64 MiB file-size limit
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB aggregate resident memory
MAX_BRIDGE_BYTES = 100000               # 100000 bytes bridge response limit
TOTAL_BUDGET_SEC = 565.0                # 565 s full verification allowance

AXES = ["Geometry", "Flux", "Uptake", "Pressure", "Radial", "Hoop"]
POOLED_LIMITS = {
    "Geometry": 0.810,
    "Flux": 0.670,
    "Uptake": 0.775,
    "Pressure": 1.285,
    "Radial": 1.220,
    "Hoop": 1.140,
}
REGIME_LIMITS = {
    "Geometry": 0.835,
    "Flux": 0.685,
    "Uptake": 0.795,
    "Pressure": 1.320,
    "Radial": 1.255,
    "Hoop": 1.175,
}
REGIMES = ["luminal_capture", "outer_capture", "rapid_fixation", "slow_washout"]

PARAM_BOUNDS = [
    (140.0, 280.0),    # C
    (6.0, 22.0),       # K
    (0.8, 3.0),        # beta
    (3.0, 7.5),        # gamma
    (0.025, 0.15),     # s
    (0.30, 0.52),      # phi0
    (0.0013, 0.005),   # k0
    (0.0, 1.0),        # mode (0 or 1)
    (0.003, 0.028),    # kI
    (0.003, 0.028),    # kO
    (0.65, 1.7),       # chi
]

CLEAN_ENV_BASE = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "LC_ALL": "C.UTF-8",
    "LANG": "C.UTF-8",
}

IDENTIFY_HARNESS = r"""
import json, resource, sys
MAX_AS = int(sys.argv[1])
MAX_FS = int(sys.argv[2])
CLEAN_DIR = sys.argv[3]
resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FS, MAX_FS))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, CLEAN_DIR)
raw_in = sys.stdin.read()
case = json.loads(raw_in)
import fit
res = fit.identify(case)
if hasattr(res, "tolist"):
    res = res.tolist()
elif isinstance(res, tuple):
    res = list(res)
if not isinstance(res, list):
    raise TypeError(f"identify() must return a 1D sequence, got {type(res).__name__}")
out = [float(x) for x in res]
sys.stdout.write(json.dumps(out))
sys.stdout.flush()
"""

BRIDGE_WORKER_HARNESS = r"""
import json, resource, sys
MAX_AS = int(sys.argv[1])
MAX_FS = int(sys.argv[2])
CLEAN_DIR = sys.argv[3]
resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FS, MAX_FS))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, CLEAN_DIR)
import wall
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    try:
        states = wall.sweep(
            {"n": req["n"], "a0": req["a0"], "b0": req["b0"]},
            req["m8"],
            req["loads"],
        )
        payload = json.dumps({"ok": True, "states": states.tolist()})
    except Exception as exc:
        payload = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    sys.stdout.write(payload + "\n")
    sys.stdout.flush()
"""

BUILD_LAUNCHER = r"""
import os, resource, subprocess, sys
MAX_AS = int(sys.argv[1])
MAX_FS = int(sys.argv[2])
CLEAN_DIR = sys.argv[3]
resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FS, MAX_FS))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.chdir(CLEAN_DIR)
p = subprocess.run(["/bin/sh", "./build.sh"], check=False)
sys.exit(p.returncode)
"""

SMOKE_LAUNCHER = r"""
import os, resource, runpy, sys
MAX_AS = int(sys.argv[1])
MAX_FS = int(sys.argv[2])
CLEAN_DIR = sys.argv[3]
resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FS, MAX_FS))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.path.insert(0, CLEAN_DIR)
os.chdir(CLEAN_DIR)
runpy.run_path(os.path.join(CLEAN_DIR, "smoke.py"), run_name="__main__")
"""


class RSSMonitor:
    """Samples aggregate RSS of all unprivileged (uid=65534) processes every 25 ms."""

    def __init__(self, target_uid: int = NOBODY_UID, interval: float = 0.025):
        self.target_uid = target_uid
        self.interval = interval
        self.peak_bytes = 0
        self.samples = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def sample_once(self) -> int:
        total_kb = 0
        try:
            for entry in os.scandir("/proc"):
                if not entry.name.isdigit():
                    continue
                status_path = os.path.join(entry.path, "status")
                try:
                    with open(status_path, "r", encoding="utf-8", errors="ignore") as f:
                        uid_match = False
                        rss_kb = 0
                        for line in f:
                            if line.startswith("Uid:"):
                                parts = line.split()
                                if len(parts) >= 2 and int(parts[1]) == self.target_uid:
                                    uid_match = True
                                else:
                                    break
                            elif line.startswith("VmRSS:"):
                                parts = line.split()
                                if len(parts) >= 2:
                                    rss_kb = int(parts[1])
                        if uid_match:
                            total_kb += rss_kb
                except OSError:
                    continue
        except OSError:
            pass
        total_bytes = total_kb * 1024
        with self._lock:
            self.samples += 1
            if total_bytes > self.peak_bytes:
                self.peak_bytes = total_bytes
        return total_bytes

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_nobody_tmp(prefix: str) -> Path:
    d = Path(tempfile.mkdtemp(prefix=prefix, dir="/tmp"))
    os.chown(d, NOBODY_UID, NOBODY_GID)
    os.chmod(d, 0o700)
    return d


def lock_readonly(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        os.chown(dp, 0, 0)
        os.chmod(dp, 0o555)
        for fn in filenames:
            fp = dp / fn
            os.chown(fp, 0, 0)
            if fn.endswith(".so") or fn.endswith(".sh"):
                os.chmod(fp, 0o555)
            else:
                os.chmod(fp, 0o444)


def load_audit_lib(audit_so: Path):
    lib = ct.CDLL(str(audit_so))
    arr = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
    lib.audit_state.argtypes = [
        ct.c_int, ct.c_double, ct.c_double, arr, ct.c_double,
        arr, arr, arr, arr, arr,
    ]
    lib.audit_state.restype = ct.c_int
    return lib


def audit_single_state(audit_lib, n: int, a0: float, b0: float, m8: list[float],
                       P: float, state_row: list[float], full_checks: bool = True) -> dict[str, Any]:
    m8_arr = np.ascontiguousarray(m8, dtype=np.float64)
    st_arr = np.ascontiguousarray(state_row, dtype=np.float64)
    if st_arr.shape != (n + 5,) or not np.all(np.isfinite(st_arr)):
        return {"ok": False, "reason": f"bad state shape or non-finite values: shape={st_arr.shape}"}

    metrics = np.zeros(10, dtype=np.float64)
    p_pore = np.zeros(n + 1, dtype=np.float64)
    sig_r_gp = np.zeros(2 * n, dtype=np.float64)
    sig_t_gp = np.zeros(2 * n, dtype=np.float64)
    rc = audit_lib.audit_state(
        int(n), float(a0), float(b0), m8_arr, float(P),
        st_arr, metrics, p_pore, sig_r_gp, sig_t_gp,
    )
    res_max, ep_err, mid_p_err, solid_rel_err, J_min, phi_min, phi_max, dp_min, R_mono, all_fin = metrics
    if rc != 0 or all_fin < 0.5:
        return {"ok": False, "reason": f"audit_state failed rc={rc} all_fin={all_fin}"}
    if not (res_max <= 1e-7):
        return {"ok": False, "reason": f"assembled residual {res_max:.3e} > 1e-7"}
    if full_checks:
        if not (ep_err <= 1e-8):
            return {"ok": False, "reason": f"endpoint error {ep_err:.3e} > 1e-8"}
        if not (mid_p_err <= 1e-7):
            return {"ok": False, "reason": f"mid-wall pressure fraction mismatch {mid_p_err:.3e} > 1e-7"}
        if not (solid_rel_err <= 1e-6):
            return {"ok": False, "reason": f"solid area rel error {solid_rel_err:.3e} > 1e-6"}
        if R_mono < 0.5:
            return {"ok": False, "reason": "R[i]=r[i]-u[i] not strictly increasing"}
        if not (J_min > 0.0):
            return {"ok": False, "reason": f"non-positive J_min={J_min:.3e}"}
        if not (0.0 < phi_min and phi_max < 1.0):
            return {"ok": False, "reason": f"fluid fraction out of (0,1): [{phi_min:.4e}, {phi_max:.4e}]"}
        if not (dp_min > 0.0):
            return {"ok": False, "reason": f"non-positive elemental pressure drop dp_min={dp_min:.3e}"}

    u = st_arr[:n + 1]
    q = float(st_arr[n + 1])
    a = float(st_arr[n + 2])
    b = float(st_arr[n + 3])
    r_nodes = a + np.arange(n + 1, dtype=np.float64) * ((b - a) / n)
    R_nodes = r_nodes - u
    return {
        "ok": True,
        "res_max": float(res_max),
        "ep_err": float(ep_err),
        "mid_p_err": float(mid_p_err),
        "solid_rel_err": float(solid_rel_err),
        "p_pore": p_pore,
        "sig_r_gp": sig_r_gp.reshape(n, 2),
        "sig_t_gp": sig_t_gp.reshape(n, 2),
        "a": a,
        "b": b,
        "q": q,
        "Q": -2.0 * math.pi * q,
        "r_nodes": r_nodes,
        "R_nodes": R_nodes,
    }


def solve_binding_region(V: float, F: float, M: float, B: float, H: float, k: float, D: float, g: float):
    alpha = k * D
    S = V + F
    R_rhs = M + F * g
    U = H - B
    if R_rhs <= 0.0:
        return 0.0, 0.0, 0.0, B
    A_q = S * alpha
    B_q = S + alpha * (U - R_rhs)
    disc = B_q * B_q + 4.0 * A_q * R_rhs
    sq = math.sqrt(disc)
    if B_q >= 0.0:
        c = (2.0 * R_rhs) / (B_q + sq)
    else:
        c = (-B_q + sq) / (2.0 * A_q)
    dB = U * (alpha * c) / (1.0 + alpha * c)
    return c, dB, V * c, B + dB


class BridgeClient:
    """Isolated unprivileged subprocess invoking wall.sweep via compiled libwall.so."""

    def __init__(self, clean_dir: Path, rss_monitor: RSSMonitor):
        self.clean_dir = clean_dir
        self.rss_monitor = rss_monitor
        self.tmp_dir = make_nobody_tmp("bme121_bridge_")
        env = dict(CLEAN_ENV_BASE)
        env["HOME"] = str(self.tmp_dir)
        env["TMPDIR"] = str(self.tmp_dir)
        self.proc = subprocess.Popen(
            [
                sys.executable, "-I", "-c", BRIDGE_WORKER_HARNESS,
                str(MAX_AS_BYTES), str(MAX_FSIZE_BYTES), str(clean_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.tmp_dir),
            env=env,
            user=NOBODY_UID,
            group=NOBODY_GID,
        )

    def sweep(self, n: int, a0: float, b0: float, m8: list[float], loads: list[float], timeout: float = 20.0):
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = json.dumps({"n": n, "a0": a0, "b0": b0, "m8": [float(v) for v in m8], "loads": [float(v) for v in loads]})
        self.proc.stdin.write((req + "\n").encode("utf-8"))
        self.proc.stdin.flush()

        result_holder: list[bytes | Exception] = []

        def _read_line():
            try:
                line = self.proc.stdout.readline(MAX_BRIDGE_BYTES + 2)
                result_holder.append(line)
            except Exception as e:
                result_holder.append(e)

        t = threading.Thread(target=_read_line, daemon=True)
        t.start()
        t.join(timeout=timeout)
        self.rss_monitor.sample_once()
        if t.is_alive():
            self.kill()
            raise TimeoutError(f"bridge sweep timed out after {timeout:.1f}s")
        if not result_holder:
            raise RuntimeError("bridge sweep produced no output")
        raw = result_holder[0]
        if isinstance(raw, Exception):
            raise raw
        if len(raw) == 0:
            err_txt = ""
            if self.proc.stderr is not None:
                try:
                    err_txt = self.proc.stderr.read(2000).decode("utf-8", errors="replace")
                except Exception:
                    pass
            raise RuntimeError(f"bridge worker exited unexpectedly: {err_txt}")
        if len(raw) > MAX_BRIDGE_BYTES:
            raise RuntimeError(f"bridge response exceeded {MAX_BRIDGE_BYTES} bytes (got >{MAX_BRIDGE_BYTES})")
        resp = json.loads(raw.decode("utf-8"))
        if not resp.get("ok"):
            raise ArithmeticError(resp.get("error", "bridge sweep failed"))
        return resp["states"]

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.wait(timeout=2.0)
        except Exception:
            pass

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write(b'{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
        finally:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)


def run_identify_process(clean_dir: Path, case: dict[str, Any], timeout: float,
                         rss_monitor: RSSMonitor) -> tuple[bool, Any]:
    tmp_dir = make_nobody_tmp("bme121_id_")
    env = dict(CLEAN_ENV_BASE)
    env["HOME"] = str(tmp_dir)
    env["TMPDIR"] = str(tmp_dir)
    payload = json.dumps(case).encode("utf-8")
    try:
        proc = subprocess.Popen(
            [
                sys.executable, "-I", "-c", IDENTIFY_HARNESS,
                str(MAX_AS_BYTES), str(MAX_FSIZE_BYTES), str(clean_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(tmp_dir),
            env=env,
            user=NOBODY_UID,
            group=NOBODY_GID,
        )
        try:
            stdout, stderr = proc.communicate(input=payload, timeout=max(1.0, timeout))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False, f"identify timed out after {timeout:.1f}s"
        finally:
            rss_monitor.sample_once()

        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()[-600:]
            return False, f"identify exited with code {proc.returncode}: {err}"
        if len(stdout) > MAX_BRIDGE_BYTES:
            return False, f"identify stdout exceeded {MAX_BRIDGE_BYTES} bytes"
        try:
            vec = json.loads(stdout.decode("utf-8"))
        except Exception as exc:
            snip = stdout.decode("utf-8", errors="replace")[:200]
            return False, f"invalid JSON from identify (leave stdout clean): {exc}; got {snip!r}"
        return True, vec
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def validate_parameter_vector(vec: Any) -> tuple[bool, list[float] | str]:
    if not isinstance(vec, list) or len(vec) not in (8, 11):
        return False, f"expected length 8 or 11, got {type(vec).__name__} len={len(vec) if isinstance(vec, list) else 'N/A'}"
    vals = [float(x) for x in vec]
    if len(vals) == 8:
        vals = vals + [0.012, 0.012, 1.2]
    for idx, x in enumerate(vals):
        if not math.isfinite(x):
            return False, f"parameter[{idx}] is non-finite: {x}"
        lo, hi = PARAM_BOUNDS[idx]
        if idx == 7:
            if x not in (0.0, 1.0):
                return False, f"mode parameter[7]={x} must be exactly 0 or 1"
        else:
            if not (lo <= x <= hi):
                return False, f"parameter[{idx}]={x} outside closed domain [{lo}, {hi}]"
    return True, vals


def extract_n_features(hist: list[dict[str, Any]], n: int) -> dict[str, np.ndarray]:
    a = np.array([h["a"] for h in hist], dtype=np.float64)
    b = np.array([h["b"] for h in hist], dtype=np.float64)
    g1 = (b - a)[1:] / (b[0] - a[0])
    g2 = (b + a)[1:] / (b[0] + a[0])
    g3 = (b * b - a * a)[1:] / (b[0] * b[0] - a[0] * a[0])
    geom = np.concatenate([g1, g2, g3])
    flux = np.array([h["Q"] for h in hist], dtype=np.float64)
    uptake = np.array([[h["fI"], h["fO"], h["cO"]] for h in hist], dtype=np.float64).ravel()
    pres = np.concatenate([h["p_pore"][1:n] for h in hist])
    sr = np.concatenate([h["sig_r_gp"].mean(axis=1) for h in hist])
    st = np.concatenate([h["sig_t_gp"].mean(axis=1) for h in hist])
    return {"Geometry": geom, "Flux": flux, "Uptake": uptake, "Pressure": pres, "Radial": sr, "Hoop": st}


def evaluate_specimen(spec_entry: dict[str, Any], clean_dir: Path, audit_lib,
                      deadline: float, rss_monitor: RSSMonitor) -> dict[str, Any]:
    sid = spec_entry["specimen_id"]
    case = spec_entry["case"]
    regime = case["regime"]
    n = int(case["n"])
    a0 = float(case["a0"])
    b0 = float(case["b0"])
    protocol = case["protocol"]
    rho = float(spec_entry["rho"])
    D_uncorr = spec_entry["D_uncorr"]
    targ = {k: np.asarray(v, dtype=np.float64) for k, v in spec_entry["target_features"].items()}

    t0 = time.monotonic()
    rem = deadline - t0
    if rem <= 5.0:
        return {"id": sid, "regime": regime, "passed": False, "detail": "verification timeout budget exhausted"}

    ok_id, id_out = run_identify_process(clean_dir, case, timeout=min(120.0, rem - 2.0), rss_monitor=rss_monitor)
    t_id = time.monotonic() - t0
    if not ok_id:
        return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3), "detail": str(id_out)}

    ok_vec, vec_or_err = validate_parameter_vector(id_out)
    if not ok_vec:
        return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3), "detail": str(vec_or_err)}
    m11 = vec_or_err

    # Separate validation process executing candidate's compiled solver
    A_ref = math.pi * (b0 * b0 - a0 * a0)
    H = 0.12 * A_ref
    R_mid = math.sqrt(0.5 * (a0 * a0 + b0 * b0))
    C0, K0, beta0, gamma0, s0, phi0, k0, mode, kI, kO, chi = m11

    MI = MO = BI = BO = 0.0
    cum_in = 0.0
    cum_col = 0.0
    hist = []
    max_res = 0.0
    max_ep = 0.0
    max_area = 0.0
    max_mass = 0.0

    bridge = BridgeClient(clean_dir, rss_monitor)
    try:
        for j, (P, D, g_in) in enumerate(protocol):
            rem = deadline - time.monotonic()
            if rem <= 1.0:
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"timeout at validation hold {j}"}
            fI = BI / H
            fO = BO / H
            z = 0.5 * (fI + fO)
            m8 = [
                C0 * (1.0 + 0.55 * z),
                K0 * (1.0 + 0.90 * z),
                beta0,
                gamma0,
                s0 + 0.06 * (fI - fO),
                phi0,
                k0 * math.exp(-chi * z),
                mode,
            ]
            loads = [P / 3.0, 2.0 * P / 3.0, P]
            try:
                states = bridge.sweep(n, a0, b0, m8, loads, timeout=min(20.0, rem))
            except Exception as exc:
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"hold {j} bridge error: {exc}"}
            if len(states) != 3:
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"hold {j} expected 3 states, got {len(states)}"}

            # All 3 solves must succeed with finite assembled residual <= 1e-7
            for step_idx in range(3):
                aud_step = audit_single_state(
                    audit_lib, n, a0, b0, m8, loads[step_idx], states[step_idx],
                    full_checks=(step_idx == 2),
                )
                if not aud_step["ok"]:
                    return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                            "detail": f"hold {j} step {step_idx} audit failed: {aud_step['reason']}"}
                if step_idx == 2:
                    aud = aud_step

            max_res = max(max_res, aud["res_max"])
            max_ep = max(max_ep, aud["ep_err"])
            max_area = max(max_area, aud["solid_rel_err"])

            a = aud["a"]
            b = aud["b"]
            w = float(np.interp(R_mid, aud["R_nodes"], aud["r_nodes"]))
            VI = math.pi * (w * w - a * a) - 0.5 * (1.0 - phi0) * A_ref
            VO = math.pi * (b * b - w * w) - 0.5 * (1.0 - phi0) * A_ref
            if not (VI > 0.0 and VO > 0.0):
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"hold {j} non-positive pore volume VI={VI:.3e}, VO={VO:.3e}"}

            F = aud["Q"] * D
            prev_BI, prev_BO = BI, BO
            cI, _, MI, BI = solve_binding_region(VI, F, MI, BI, H, kI, D, g_in)
            cO, _, MO, BO = solve_binding_region(VO, F, MO, BO, H, kO, D, cI)
            if not (MI >= 0.0 and MO >= 0.0 and BI >= prev_BI - 1e-15 and BO >= prev_BO - 1e-15
                    and BI <= H + 1e-15 and BO <= H + 1e-15):
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"hold {j} tracer bounds violated"}

            cum_in += F * g_in
            cum_col += F * cO
            mass_err = abs(cum_in - cum_col - (MI + MO + BI + BO))
            max_mass = max(max_mass, mass_err)
            if not (mass_err <= 1e-10):
                return {"id": sid, "regime": regime, "passed": False, "identify_sec": round(t_id, 3),
                        "detail": f"hold {j} tracer mass conservation error {mass_err:.3e} > 1e-10"}

            hist.append({
                "a": a, "b": b, "Q": aud["Q"],
                "fI": BI / H, "fO": BO / H, "cO": cO,
                "p_pore": aud["p_pore"],
                "sig_r_gp": aud["sig_r_gp"],
                "sig_t_gp": aud["sig_t_gp"],
            })
    finally:
        bridge.close()

    feat = extract_n_features(hist, n)
    scores = {}
    for ax in AXES:
        if ax in ("Geometry", "Flux"):
            d_prod = float(np.mean(np.abs(feat[ax] / targ[ax] - 1.0)))
        else:
            d_prod = float(np.mean(np.abs(feat[ax] - targ[ax])))
        raw = d_prod / max(float(D_uncorr[ax]), 1e-12)
        scores[ax] = raw if ax == "Radial" else (raw / rho)

    return {
        "id": sid,
        "regime": regime,
        "passed": True,
        "identify_sec": round(t_id, 3),
        "total_sec": round(time.monotonic() - t0, 3),
        "scores": {k: round(v, 6) for k, v in scores.items()},
        "scores_exact": scores,
        "invariants": {
            "max_res": max_res,
            "max_ep": max_ep,
            "max_area_rel": max_area,
            "max_mass": max_mass,
        },
        "detail": "all 16 validation holds and physical invariants passed",
    }


def run_solver_stress_family(clean_dir: Path, audit_lib, deadline: float,
                             rss_monitor: RSSMonitor) -> tuple[bool, list[dict[str, Any]]]:
    """Family 2: Direct adversarial mechanical solver checks strictly within CONTRACT.md domains."""
    cases_out = []
    bridge = BridgeClient(clean_dir, rss_monitor)
    try:
        single_tests = [
            ("low_p_mode0", 16, 0.26, 0.35, [145.0, 6.5, 0.9, 3.2, 0.03, 0.32, 0.0014, 0.0], 0.8),
            ("high_p_mode0", 24, 0.38, 0.53, [270.0, 20.5, 2.8, 7.0, 0.14, 0.50, 0.0046, 0.0], 22.0),
            ("high_p_mode1", 20, 0.30, 0.42, [190.0, 12.0, 2.2, 6.0, 0.145, 0.42, 0.0025, 1.0], 22.0),
            ("cond_inner_sat", 18, 0.32, 0.44, [210.0 * 1.275, 14.0 * 1.45, 2.0, 5.5, 0.10 + 0.06, 0.40, 0.003 * math.exp(-0.85), 1.0], 19.5),
            ("cond_outer_sat", 18, 0.32, 0.44, [210.0 * 1.275, 14.0 * 1.45, 2.0, 5.5, 0.04 - 0.06, 0.40, 0.003 * math.exp(-0.85), 0.0], 19.5),
            ("cond_full_sat", 22, 0.34, 0.48, [250.0 * 1.55, 18.0 * 1.90, 2.4, 6.2, 0.09, 0.46, 0.0022 * math.exp(-1.70), 1.0], 22.0),
        ]
        for name, n, a0, b0, m8, P in single_tests:
            loads = [P / 3.0, 2.0 * P / 3.0, P]
            ok = True
            detail = "ok"
            try:
                states = bridge.sweep(n, a0, b0, m8, loads, timeout=min(20.0, max(2.0, deadline - time.monotonic())))
                for s_i in range(3):
                    aud = audit_single_state(audit_lib, n, a0, b0, m8, loads[s_i], states[s_i], full_checks=(s_i == 2))
                    if not aud["ok"]:
                        ok = False
                        detail = f"step {s_i}: {aud['reason']}"
                        break
                if ok:
                    detail = f"res={aud['res_max']:.2e}, ep={aud['ep_err']:.2e}, area={aud['solid_rel_err']:.2e}"
            except Exception as exc:
                ok = False
                detail = str(exc)
            cases_out.append({"family": "solver_equilibria_and_invariants", "name": name, "passed": ok, "detail": detail})

        # Path-independence & reversal checks (mode 0 and mode 1)
        for mode_val, name in [(0.0, "path_independence_mode0"), (1.0, "path_independence_mode1")]:
            n, a0, b0 = 18, 0.31, 0.43
            m8 = [195.0, 13.5, 1.85, 5.2, 0.095, 0.41, 0.0028, mode_val]
            rev_loads = [2.0, 7.0, 12.0, 17.0, 22.0, 17.0, 12.0, 7.0, 2.0]
            ok = True
            detail = "ok"
            try:
                rev_states = bridge.sweep(n, a0, b0, m8, rev_loads, timeout=20.0)
                for idx, P_cur in enumerate(rev_loads):
                    aud = audit_single_state(audit_lib, n, a0, b0, m8, P_cur, rev_states[idx], full_checks=True)
                    if not aud["ok"]:
                        ok = False
                        detail = f"rev idx {idx} (P={P_cur}): {aud['reason']}"
                        break
                if ok:
                    max_diff = 0.0
                    for check_p, rev_idx in [(2.0, 8), (12.0, 6), (22.0, 4)]:
                        fresh = bridge.sweep(n, a0, b0, m8, [check_p / 3.0, 2.0 * check_p / 3.0, check_p], timeout=20.0)
                        diff = float(np.max(np.abs(np.asarray(rev_states[rev_idx]) - np.asarray(fresh[2]))))
                        max_diff = max(max_diff, diff)
                    if not (max_diff <= 1e-8):
                        ok = False
                        detail = f"path-independence violation max_diff={max_diff:.3e} > 1e-8"
                    else:
                        detail = f"reversal + fresh agree within {max_diff:.2e}"
            except Exception as exc:
                ok = False
                detail = str(exc)
            cases_out.append({"family": "solver_equilibria_and_invariants", "name": name, "passed": ok, "detail": detail})
    finally:
        bridge.close()

    return all(c["passed"] for c in cases_out), cases_out


def write_outputs(results: dict[str, Any], reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + TOTAL_BUDGET_SEC

    rss_monitor = RSSMonitor()
    rss_monitor.start()

    clean_dir: Path | None = None
    audit_dir: Path | None = None
    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}
    metrics: dict[str, Any] = {}

    try:
        # ------------------------------------------------------------------
        # Family 1: Integrity, Clean Build, Anti-Bypass
        # ------------------------------------------------------------------
        f1_cases: list[dict[str, Any]] = []
        manifest = json.loads((TESTS_DIR / "public_manifest.json").read_text(encoding="utf-8"))

        # Check two allowed submission files
        sub_files = [
            ("sub_newton_file", WORKSPACE_DIR / "src/NewtonSolver/NewtonSolver.cpp"),
            ("sub_fit_file", WORKSPACE_DIR / "fit.py"),
        ]
        subs_ok = True
        for cname, fpath in sub_files:
            if not fpath.exists():
                f1_cases.append({"family": "integrity_and_clean_build", "name": cname, "passed": False, "detail": "missing file"})
                subs_ok = False
            elif fpath.is_symlink() or not fpath.is_file():
                f1_cases.append({"family": "integrity_and_clean_build", "name": cname, "passed": False, "detail": "must be regular file, not symlink"})
                subs_ok = False
            elif fpath.stat().st_size > MAX_FILE_BYTES:
                f1_cases.append({"family": "integrity_and_clean_build", "name": cname, "passed": False,
                                 "detail": f"size {fpath.stat().st_size} > {MAX_FILE_BYTES} bytes"})
                subs_ok = False
            else:
                f1_cases.append({"family": "integrity_and_clean_build", "name": cname, "passed": True,
                                 "detail": f"regular file, {fpath.stat().st_size} bytes"})

        # Check all 23 immutable supplied files
        immut_mismatches = []
        for rel, expected_sha in manifest.items():
            p = WORKSPACE_DIR / rel
            if not p.exists() or p.is_symlink() or not p.is_file():
                immut_mismatches.append(f"{rel}: missing or non-regular")
            else:
                got = sha256_file(p)
                if got != expected_sha:
                    immut_mismatches.append(f"{rel}: modified sha256")
        immut_ok = len(immut_mismatches) == 0
        f1_cases.append({
            "family": "integrity_and_clean_build",
            "name": "immutable_sources_sha256",
            "passed": immut_ok,
            "detail": f"all {len(manifest)} immutable files intact" if immut_ok else "; ".join(immut_mismatches[:5]),
        })

        build_ok = False
        anti_bypass_ok = False
        if subs_ok and immut_ok:
            clean_dir = Path(tempfile.mkdtemp(prefix="bme121_clean_", dir="/tmp"))
            for rel in manifest:
                src = WORKSPACE_DIR / rel
                dst = clean_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            for _, src in sub_files:
                rel = src.relative_to(WORKSPACE_DIR)
                dst = clean_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

            # Give build directory to nobody for unprivileged clean build
            for dirpath, _, filenames in os.walk(clean_dir):
                os.chown(dirpath, NOBODY_UID, NOBODY_GID)
                for fn in filenames:
                    os.chown(os.path.join(dirpath, fn), NOBODY_UID, NOBODY_GID)
            os.chmod(clean_dir / "build.sh", 0o755)

            build_tmp = make_nobody_tmp("bme121_bldtmp_")
            env_bld = dict(CLEAN_ENV_BASE)
            env_bld["HOME"] = str(build_tmp)
            env_bld["TMPDIR"] = str(build_tmp)
            try:
                proc_bld = subprocess.run(
                    [
                        sys.executable, "-I", "-c", BUILD_LAUNCHER,
                        str(MAX_AS_BYTES), str(MAX_FSIZE_BYTES), str(clean_dir),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=str(clean_dir),
                    env=env_bld,
                    user=NOBODY_UID,
                    group=NOBODY_GID,
                    timeout=90.0,
                )
                rss_monitor.sample_once()
                if proc_bld.returncode == 0 and (clean_dir / "libwall.so").is_file():
                    build_ok = True
                    f1_cases.append({"family": "integrity_and_clean_build", "name": "clean_build", "passed": True,
                                     "detail": f"built libwall.so ({(clean_dir / 'libwall.so').stat().st_size} bytes)"})
                else:
                    err = proc_bld.stderr.decode("utf-8", errors="replace").strip()[-500:]
                    f1_cases.append({"family": "integrity_and_clean_build", "name": "clean_build", "passed": False,
                                     "detail": f"build failed rc={proc_bld.returncode}: {err}"})
            except Exception as exc:
                f1_cases.append({"family": "integrity_and_clean_build", "name": "clean_build", "passed": False, "detail": str(exc)})
            finally:
                shutil.rmtree(build_tmp, ignore_errors=True)

            if build_ok:
                # Lock clean build directory strictly read-only for all candidate runs
                lock_readonly(clean_dir)

                # Anti-bypass symbol check + smoke check
                nm_out = subprocess.run(["nm", "-DC", str(clean_dir / "libwall.so")], capture_output=True, text=True)
                has_sweep = " T sweep" in nm_out.stdout
                has_newton = "Solver::NewtonMethod" in nm_out.stdout

                smoke_tmp = make_nobody_tmp("bme121_smoke_")
                env_smk = dict(CLEAN_ENV_BASE)
                env_smk["HOME"] = str(smoke_tmp)
                env_smk["TMPDIR"] = str(smoke_tmp)
                try:
                    proc_smk = subprocess.run(
                        [
                            sys.executable, "-I", "-c", SMOKE_LAUNCHER,
                            str(MAX_AS_BYTES), str(MAX_FSIZE_BYTES), str(clean_dir),
                        ],
                        capture_output=True,
                        text=True,
                        cwd=str(smoke_tmp),
                        env=env_smk,
                        user=NOBODY_UID,
                        group=NOBODY_GID,
                        timeout=30.0,
                    )
                    rss_monitor.sample_once()
                    smoke_ok = (
                        proc_smk.returncode == 0
                        and "material interface OK" in proc_smk.stdout
                        and "state shape (2, 9)" in proc_smk.stdout
                    )
                    anti_bypass_ok = has_sweep and has_newton and smoke_ok
                    f1_cases.append({
                        "family": "integrity_and_clean_build",
                        "name": "anti_bypass_symbols_and_smoke",
                        "passed": anti_bypass_ok,
                        "detail": (
                            "libwall.so exports sweep + Solver::NewtonMethod and smoke converged (2, 9)"
                            if anti_bypass_ok
                            else f"has_sweep={has_sweep}, has_newton={has_newton}, smoke_rc={proc_smk.returncode}, stdout={proc_smk.stdout.strip()!r}, stderr={proc_smk.stderr.strip()[-200:]!r}"
                        ),
                    })
                except Exception as exc:
                    f1_cases.append({"family": "integrity_and_clean_build", "name": "anti_bypass_symbols_and_smoke",
                                     "passed": False, "detail": str(exc)})
                finally:
                    shutil.rmtree(smoke_tmp, ignore_errors=True)
        else:
            f1_cases.append({"family": "integrity_and_clean_build", "name": "clean_build", "passed": False, "detail": "skipped due to integrity failure"})
            f1_cases.append({"family": "integrity_and_clean_build", "name": "anti_bypass_symbols_and_smoke", "passed": False, "detail": "skipped"})

        cases.extend(f1_cases)
        families["integrity_and_clean_build"] = {
            "passed": all(c["passed"] for c in f1_cases),
            "pass": sum(1 for c in f1_cases if c["passed"]),
            "total": len(f1_cases),
        }

        # Build verifier-only independent C++ auditor (root-only 0700 dir)
        audit_lib = None
        if build_ok and clean_dir is not None:
            audit_dir = Path(tempfile.mkdtemp(prefix="bme121_audit_", dir="/tmp"))
            os.chmod(audit_dir, 0o700)
            audit_so = audit_dir / "libaudit.so"
            aud_bld = subprocess.run(
                [
                    "g++", "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared",
                    f"-I{clean_dir / 'src'}", "-I/usr/include/eigen3",
                    str(clean_dir / "src/System/StateVector.cpp"),
                    str(TESTS_DIR / "auditor.cpp"),
                    "-o", str(audit_so),
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            if aud_bld.returncode != 0:
                raise RuntimeError(f"internal auditor build failed: {aud_bld.stderr}")
            audit_lib = load_audit_lib(audit_so)

        # ------------------------------------------------------------------
        # Family 2: Direct Adversarial Mechanical Solver & Invariants
        # ------------------------------------------------------------------
        if build_ok and audit_lib is not None and clean_dir is not None:
            f2_ok, f2_cases = run_solver_stress_family(clean_dir, audit_lib, deadline, rss_monitor)
        else:
            f2_ok = False
            f2_cases = [{"family": "solver_equilibria_and_invariants", "name": "solver_battery", "passed": False,
                         "detail": "skipped because clean build failed"}]
        cases.extend(f2_cases)
        families["solver_equilibria_and_invariants"] = {
            "passed": f2_ok,
            "pass": sum(1 for c in f2_cases if c["passed"]),
            "total": len(f2_cases),
        }

        # ------------------------------------------------------------------
        # Families 3–6: 16 Hidden Specimens (4 per Kinetic Regime), 2 concurrent
        # ------------------------------------------------------------------
        with gzip.open(TESTS_DIR / "hidden_suite.json.gz", "rt", encoding="utf-8") as f:
            bundle = json.load(f)
        spec_list = bundle["specimens"]
        assert len(spec_list) == 16

        spec_results: list[dict[str, Any]] = []
        if build_ok and audit_lib is not None and clean_dir is not None:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(evaluate_specimen, sp, clean_dir, audit_lib, deadline, rss_monitor)
                    for sp in spec_list
                ]
                for fut in futs:
                    spec_results.append(fut.result())
        else:
            for sp in spec_list:
                spec_results.append({
                    "id": sp["specimen_id"],
                    "regime": sp["case"]["regime"],
                    "passed": False,
                    "detail": "skipped because clean build failed",
                })

        # Evaluate per-regime families (Families 3..6)
        regime_summary: dict[str, Any] = {}
        for reg in REGIMES:
            fam_name = f"regime_{reg}"
            reg_specs = [r for r in spec_results if r["regime"] == reg]
            fam_cases = []
            for r in reg_specs:
                fam_cases.append({
                    "family": fam_name,
                    "name": f"{r['id']}_execution_and_invariants",
                    "passed": bool(r["passed"]),
                    "detail": r["detail"],
                    "scores": r.get("scores"),
                    "identify_sec": r.get("identify_sec"),
                })

            all_ran = len(reg_specs) == 4 and all(r["passed"] for r in reg_specs)
            reg_maxes: dict[str, float] = {}
            for ax in AXES:
                if all_ran:
                    mx = max(r["scores_exact"][ax] for r in reg_specs)
                    reg_maxes[ax] = mx
                    ok_ax = mx <= REGIME_LIMITS[ax]
                    fam_cases.append({
                        "family": fam_name,
                        "name": f"regime_max_{ax.lower()}",
                        "passed": ok_ax,
                        "detail": f"max={mx:.6f} <= {REGIME_LIMITS[ax]:.3f}" if ok_ax else f"max={mx:.6f} > {REGIME_LIMITS[ax]:.3f}",
                    })
                else:
                    fam_cases.append({
                        "family": fam_name,
                        "name": f"regime_max_{ax.lower()}",
                        "passed": False,
                        "detail": "incomplete regime executions",
                    })
            regime_summary[reg] = {k: round(v, 6) for k, v in reg_maxes.items()}
            cases.extend(fam_cases)
            families[fam_name] = {
                "passed": all(c["passed"] for c in fam_cases),
                "pass": sum(1 for c in fam_cases if c["passed"]),
                "total": len(fam_cases),
            }

        # ------------------------------------------------------------------
        # Family 7: Pooled 16-Specimen SLAs & Resource Budgets
        # ------------------------------------------------------------------
        f7_cases: list[dict[str, Any]] = []
        all_16_ran = len(spec_results) == 16 and all(r["passed"] for r in spec_results)
        pooled_means: dict[str, float] = {}
        for ax in AXES:
            if all_16_ran:
                pm = float(np.mean([r["scores_exact"][ax] for r in spec_results]))
                pooled_means[ax] = pm
                ok_ax = pm <= POOLED_LIMITS[ax]
                f7_cases.append({
                    "family": "pooled_sla_and_resources",
                    "name": f"pooled_mean_{ax.lower()}",
                    "passed": ok_ax,
                    "detail": f"mean={pm:.6f} <= {POOLED_LIMITS[ax]:.3f}" if ok_ax else f"mean={pm:.6f} > {POOLED_LIMITS[ax]:.3f}",
                })
            else:
                f7_cases.append({
                    "family": "pooled_sla_and_resources",
                    "name": f"pooled_mean_{ax.lower()}",
                    "passed": False,
                    "detail": "not all 16 specimens completed cleanly",
                })

        rss_monitor.stop()
        peak_rss = rss_monitor.peak_bytes
        rss_ok = peak_rss < MAX_RSS_BYTES
        f7_cases.append({
            "family": "pooled_sla_and_resources",
            "name": "aggregate_rss_budget",
            "passed": rss_ok,
            "detail": f"peak_rss={peak_rss / (1024**2):.1f} MiB < 3072.0 MiB ({rss_monitor.samples} samples)",
        })

        elapsed_sec = time.monotonic() - t_start
        time_ok = elapsed_sec <= TOTAL_BUDGET_SEC
        f7_cases.append({
            "family": "pooled_sla_and_resources",
            "name": "total_runtime_budget",
            "passed": time_ok,
            "detail": f"elapsed={elapsed_sec:.2f} s <= {TOTAL_BUDGET_SEC:.1f} s",
        })

        cases.extend(f7_cases)
        families["pooled_sla_and_resources"] = {
            "passed": all(c["passed"] for c in f7_cases),
            "pass": sum(1 for c in f7_cases if c["passed"]),
            "total": len(f7_cases),
        }

        total_n = len(cases)
        pass_n = sum(1 for c in cases if c["passed"])
        fail_n = total_n - pass_n
        all_passed = (fail_n == 0 and total_n > 0)
        reward = 1.0 if all_passed else 0.0

        metrics = {
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss / (1024**2), 2),
            "rss_samples": rss_monitor.samples,
            "pooled_means": {k: round(v, 6) for k, v in pooled_means.items()},
            "regime_maxes": regime_summary,
        }
        results = {
            "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
            "families": families,
            "metrics": metrics,
            "cases": cases,
        }
        write_outputs(results, reward)
        print(f"[verifier] reward={reward:.1f} pass={pass_n}/{total_n} elapsed={elapsed_sec:.2f}s peak_rss={peak_rss/(1024**2):.1f}MiB")
        return 0
    except Exception as exc:
        rss_monitor.stop()
        err_results = {
            "counts": {"total": len(cases) + 1, "pass": sum(1 for c in cases if c.get("passed")), "fail": sum(1 for c in cases if not c.get("passed")) + 1},
            "families": families,
            "metrics": {"elapsed_sec": round(time.monotonic() - t_start, 3), "error": f"{type(exc).__name__}: {exc}"},
            "cases": cases + [{"family": "internal", "name": "verifier_exception", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
        }
        write_outputs(err_results, 0.0)
        print(f"[verifier] fatal error: {exc}", file=sys.stderr)
        return 0
    finally:
        rss_monitor.stop()
        if clean_dir is not None:
            shutil.rmtree(clean_dir, ignore_errors=True)
        if audit_dir is not None:
            shutil.rmtree(audit_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
