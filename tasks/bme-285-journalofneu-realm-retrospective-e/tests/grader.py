#!/usr/bin/env python3
"""Blind independent Role B verifier for streaming cortical field recovery and motor readout."""

import hashlib
import importlib.util
import json
import os
import resource
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from phantom import REGIME_NAMES, generate_all_sessions, generate_session

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")

EXPECTED_IMMUTABLE_SHA256 = {
    "core/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "core/layers.py": "b68d9f63b063986abc59bcda9a10d31b7b5c0e58df4406be776ff1def8c8e15a",
    "student.f32": "8521496c02542850b3c0709f5084a73a1b7f9fd79c522cd97682d7804f60687f",
}
EXPECTED_PREFIX_INFO = {
    "core/encoder.py": (
        8490,
        "f9ca0b3c830c96bb9afbb958fc1e3fbd7e82fa9b9972864031f0d8bda28c43fb",
        "5589d529a16be35fa8a7d590e54e7d6ece08efaeb43f94acd843089292b0d87a",
    ),
    "core/probe.py": (
        963,
        "165a3952330892e8a5f180c21959cd95cab650c023b0334d3a9031e954c6950d",
        "3eecc90f3f3c8e18ca52164d1fe25f3fc636c451f86aba99ae0cdeabd45c7e6f",
    ),
}

POOLED_CAPS = {
    "missing_error": 0.320,
    "live_error": 0.285,
    "feature_loss": 0.0133,
    "motor_error": 0.238,
    "slow_error": 0.1225,
    "change_error": 0.0280,
}
SESSION_CAPS = {
    "missing_error": 0.350,
    "live_error": 0.313,
    "feature_loss": 0.0179,
    "motor_error": 0.272,
    "slow_error": 0.151,
    "change_error": 0.0340,
}
MAX_TOTAL_MEM_MIB = 3072.0


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("Worker pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def write_all(fd: int, data: bytes) -> None:
    mv = memoryview(data)
    total = 0
    while total < len(mv):
        written = os.write(fd, mv[total:])
        if written <= 0:
            raise BrokenPipeError("Worker pipe write failed")
        total += written


def send_msg(fd: int, meta: dict, arrays=None) -> None:
    arrays = arrays or []
    specs = []
    payloads = []
    for a in arrays:
        a_c = np.ascontiguousarray(a, dtype=np.float64)
        raw = a_c.tobytes()
        specs.append({
            "dtype": str(a_c.dtype),
            "shape": list(a_c.shape),
            "nbytes": len(raw),
        })
        payloads.append(raw)
    meta_out = dict(meta)
    meta_out["arrays"] = specs
    hdr = json.dumps(meta_out).encode("utf-8")
    write_all(fd, struct.pack("<I", len(hdr)))
    write_all(fd, hdr)
    for p in payloads:
        if p:
            write_all(fd, p)


def recv_msg(fd: int):
    hdr_len = struct.unpack("<I", read_exact(fd, 4))[0]
    meta = json.loads(read_exact(fd, hdr_len).decode("utf-8"))
    arrays = []
    for spec in meta.get("arrays", []):
        raw = read_exact(fd, spec["nbytes"])
        arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
        arrays.append(arr)
    return meta, arrays


class StageWorker:
    def __init__(self, stage: str):
        self.stage = stage
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        cmd = [
            sys.executable,
            str(TESTS_DIR / "worker.py"),
            "--stage", stage,
            "--in-fd", str(self.p2c_r),
            "--out-fd", str(self.c2p_w),
            "--workspace", str(WORKSPACE),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.p2c_r, self.c2p_w),
            env=env,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.peak_rss_kib = 0
        self.closed = False
        meta, _ = recv_msg(self.c2p_r)
        self.peak_rss_kib = max(self.peak_rss_kib, int(meta.get("rss_kib", 0)))
        if not meta.get("ok"):
            raise RuntimeError(f"Worker {stage} failed startup: {meta.get('error')}")

    def init_session(self, arrays, batch: int = 6):
        send_msg(self.p2c_w, {"cmd": "init", "batch": batch}, arrays)
        meta, _ = recv_msg(self.c2p_r)
        self.peak_rss_kib = max(self.peak_rss_kib, int(meta.get("rss_kib", 0)))
        if not meta.get("ok"):
            raise RuntimeError(f"Worker {self.stage} init failed: {meta.get('error')}")

    def step(self, arr: np.ndarray) -> np.ndarray:
        send_msg(self.p2c_w, {"cmd": "step"}, [arr])
        meta, arrays = recv_msg(self.c2p_r)
        if not meta.get("ok"):
            raise RuntimeError(f"Worker {self.stage} step failed: {meta.get('error')}")
        return arrays[0]

    def query_rss(self) -> int:
        send_msg(self.p2c_w, {"cmd": "rss"})
        meta, _ = recv_msg(self.c2p_r)
        self.peak_rss_kib = max(self.peak_rss_kib, int(meta.get("rss_kib", 0)))
        return self.peak_rss_kib

    def close(self):
        if self.closed:
            return b"", b""
        self.closed = True
        try:
            send_msg(self.p2c_w, {"cmd": "quit"})
            meta, _ = recv_msg(self.c2p_r)
            self.peak_rss_kib = max(self.peak_rss_kib, int(meta.get("rss_kib", 0)))
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            out, err = self.proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, err = self.proc.communicate()
        return out, err


def parent_peak_rss_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def load_pristine_tools():
    """Load Encoder and r2_axes strictly from verified immutable prefixes (never executing candidate suffix)."""
    pkg = types.ModuleType("_pristine_core")
    pkg.__path__ = [str(WORKSPACE / "core")]
    sys.modules["_pristine_core"] = pkg

    # Load verified layers.py
    layers_src = (WORKSPACE / "core/layers.py").read_text(encoding="utf-8")
    layers_mod = types.ModuleType("_pristine_core.layers")
    layers_mod.__file__ = str(WORKSPACE / "core/layers.py")
    layers_mod.__package__ = "_pristine_core"
    exec(compile(layers_src, str(WORKSPACE / "core/layers.py"), "exec"), layers_mod.__dict__)
    sys.modules["_pristine_core.layers"] = layers_mod

    # Load ONLY verified prefix of encoder.py
    enc_full = (WORKSPACE / "core/encoder.py").read_bytes()
    enc_prefix = enc_full[:EXPECTED_PREFIX_INFO["core/encoder.py"][0]].decode("utf-8")
    enc_mod = types.ModuleType("_pristine_core.encoder")
    enc_mod.__file__ = str(WORKSPACE / "core/encoder.py")
    enc_mod.__package__ = "_pristine_core"
    exec(compile(enc_prefix, str(WORKSPACE / "core/encoder.py"), "exec"), enc_mod.__dict__)
    sys.modules["_pristine_core.encoder"] = enc_mod

    # Load ONLY verified prefix of probe.py
    probe_full = (WORKSPACE / "core/probe.py").read_bytes()
    probe_prefix = probe_full[:EXPECTED_PREFIX_INFO["core/probe.py"][0]].decode("utf-8")
    probe_mod = types.ModuleType("_pristine_core.probe")
    probe_mod.__file__ = str(WORKSPACE / "core/probe.py")
    probe_mod.__package__ = "_pristine_core"
    exec(compile(probe_prefix, str(WORKSPACE / "core/probe.py"), "exec"), probe_mod.__dict__)
    sys.modules["_pristine_core.probe"] = probe_mod

    return enc_mod.Encoder.load(), probe_mod.r2_axes


def check_array_contract(arr: np.ndarray, expected_shape: tuple, lo: float, hi: float, name: str):
    if arr.shape != expected_shape:
        return False, f"{name} shape {arr.shape} != {expected_shape}"
    if not np.all(np.isfinite(arr)):
        return False, f"{name} contains non-finite values"
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if mn < lo or mx > hi:
        return False, f"{name} out of bounds [{lo}, {hi}]: [{mn:.6g}, {mx:.6g}]"
    return True, "ok"


def run_stream(w1: StageWorker, w2: StageWorker, x_cal, v_cal, obs_seq, batch: int = 6):
    T = obs_seq.shape[1]
    w1.init_session([x_cal], batch=batch)
    w2.init_session([x_cal, v_cal], batch=batch)
    R = np.zeros((batch, T, 96), dtype=np.float64)
    Y = np.zeros((batch, T, 2), dtype=np.float64)
    for t in range(T):
        r_t = w1.step(obs_seq[:, t, :])
        ok, msg = check_array_contract(r_t, (batch, 96), -6.0, 6.0, f"Recovery.step(t={t})")
        if not ok:
            raise ValueError(msg)
        y_t = w2.step(r_t)
        ok, msg = check_array_contract(y_t, (batch, 2), -5.0, 5.0, f"Readout.step(t={t})")
        if not ok:
            raise ValueError(msg)
        R[:, t, :] = r_t
        Y[:, t, :] = y_t
    return R, Y


def record_case(cases: list, family: str, name: str, passed: bool, detail: str, metrics=None):
    entry = {
        "family": family,
        "name": name,
        "status": "pass" if passed else "fail",
        "detail": detail,
    }
    if metrics is not None:
        entry["metrics"] = metrics
    cases.append(entry)


def finalize_and_write(cases: list, extra_summary: dict):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["status"] == "pass":
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "summary": extra_summary,
        "cases": cases,
    }
    (LOGS_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return reward


def main() -> int:
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    cases = []
    summary = {}

    # ------------------------------------------------------------------
    # F0: Integrity, immutability, and anti-bypass checks
    # ------------------------------------------------------------------
    imm_ok = True
    imm_msgs = []
    for rel, expected_sha in EXPECTED_IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            imm_ok = False
            imm_msgs.append(f"missing {rel}")
            continue
        actual = sha256_bytes(p.read_bytes())
        if actual != expected_sha:
            imm_ok = False
            imm_msgs.append(f"tampered {rel}: {actual} != {expected_sha}")
    record_case(
        cases,
        "F0_integrity_and_antibypass",
        "immutable_files_sha256",
        imm_ok,
        "all immutable files match exact SHA-256" if imm_ok else "; ".join(imm_msgs),
    )

    pre_ok = True
    pre_msgs = []
    suf_changed_ok = True
    suf_msgs = []
    for rel, (pre_len, pre_sha, starter_suf_sha) in EXPECTED_PREFIX_INFO.items():
        p = WORKSPACE / rel
        if not p.is_file():
            pre_ok = False
            suf_changed_ok = False
            pre_msgs.append(f"missing {rel}")
            suf_msgs.append(f"missing {rel}")
            continue
        raw = p.read_bytes()
        if len(raw) < pre_len or sha256_bytes(raw[:pre_len]) != pre_sha:
            pre_ok = False
            pre_msgs.append(f"prefix modified in {rel}")
        else:
            suf = raw[pre_len:]
            if sha256_bytes(suf) == starter_suf_sha:
                suf_changed_ok = False
                suf_msgs.append(f"starter suffix unchanged in {rel}")
    record_case(
        cases,
        "F0_integrity_and_antibypass",
        "immutable_prefixes_exact",
        pre_ok,
        "both immutable prefixes through # EDIT BELOW verified" if pre_ok else "; ".join(pre_msgs),
    )
    record_case(
        cases,
        "F0_integrity_and_antibypass",
        "both_suffixes_modified",
        suf_changed_ok,
        "both Recovery and Readout suffixes modified" if suf_changed_ok else "; ".join(suf_msgs),
    )

    if not (imm_ok and pre_ok):
        summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        summary["aborted"] = "integrity_check_failed"
        finalize_and_write(cases, summary)
        return 0

    # Load pristine independent Encoder & r2_axes (immune to candidate code below # EDIT BELOW)
    enc, r2_axes = load_pristine_tools()

    # Start isolated per-stage worker processes
    w1 = None
    w2 = None
    worker_stdout_bytes = 0
    max_w1_rss = 0
    max_w2_rss = 0
    try:
        w1 = StageWorker("recovery")
        w2 = StageWorker("readout")
        workers_started = True
        worker_err = "both isolated workers started cleanly"
    except Exception as exc:
        workers_started = False
        worker_err = str(exc)

    if not workers_started:
        record_case(cases, "F0_integrity_and_antibypass", "isolated_workers_and_stdout_silence", False, worker_err)
        if w1 is not None:
            w1.close()
        if w2 is not None:
            w2.close()
        summary["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        summary["aborted"] = "worker_startup_failed"
        finalize_and_write(cases, summary)
        return 0

    try:
        # ------------------------------------------------------------------
        # F1: Causality, determinism, extreme boundary stability, and input sensitivity
        # ------------------------------------------------------------------
        mini_s = generate_session(0, 880101)

        # 1) Strict zero-lookahead causality check (identical on t=0..149, divergent on t=150..219)
        try:
            obs_a = mini_s["obs"][:, :220, :].copy()
            obs_b = obs_a.copy()
            rng_c = np.random.default_rng(5511)
            obs_b[:, 150:, :] = -obs_b[:, 150:, :] + rng_c.normal(scale=1.5, size=obs_b[:, 150:, :].shape)
            obs_b[:, 150:190, :16] = np.nan
            R_a, Y_a = run_stream(w1, w2, mini_s["X_cal"], mini_s["V_cal"], obs_a, batch=6)
            R_b, Y_b = run_stream(w1, w2, mini_s["X_cal"], mini_s["V_cal"], obs_b, batch=6)
            diff_r = float(np.max(np.abs(R_a[:, :150, :] - R_b[:, :150, :])))
            diff_y = float(np.max(np.abs(Y_a[:, :150, :] - Y_b[:, :150, :])))
            causal_ok = (diff_r == 0.0 and diff_y == 0.0)
            record_case(
                cases,
                "F1_causality_determinism_and_edges",
                "strict_zero_lookahead_causality",
                causal_ok,
                f"max_diff_R={diff_r:.3e}, max_diff_Y={diff_y:.3e} on prefix t=0..149",
            )
        except Exception as exc:
            record_case(cases, "F1_causality_determinism_and_edges", "strict_zero_lookahead_causality", False, str(exc))
            R_a, Y_a = None, None

        # 2) Strict determinism check
        try:
            if R_a is not None:
                R_a2, Y_a2 = run_stream(w1, w2, mini_s["X_cal"], mini_s["V_cal"], obs_a, batch=6)
                det_r = float(np.max(np.abs(R_a - R_a2)))
                det_y = float(np.max(np.abs(Y_a - Y_a2)))
                det_ok = (det_r == 0.0 and det_y == 0.0)
                record_case(
                    cases,
                    "F1_causality_determinism_and_edges",
                    "strict_determinism",
                    det_ok,
                    f"repeat max_diff_R={det_r:.3e}, max_diff_Y={det_y:.3e}",
                )
            else:
                record_case(cases, "F1_causality_determinism_and_edges", "strict_determinism", False, "skipped due to causality run failure")
        except Exception as exc:
            record_case(cases, "F1_causality_determinism_and_edges", "strict_determinism", False, str(exc))

        # 3) Anti-bypass input sensitivity check (sign-flipped stream must produce significantly different outputs)
        try:
            if R_a is not None:
                R_neg, Y_neg = run_stream(w1, w2, -mini_s["X_cal"], -mini_s["V_cal"], -obs_a, batch=6)
                delta_r = float(np.sqrt(np.mean((R_a - R_neg) ** 2)))
                delta_y = float(np.sqrt(np.mean((Y_a - Y_neg) ** 2)))
                sens_ok = (delta_r > 0.5 and delta_y > 0.5)
                record_case(
                    cases,
                    "F0_integrity_and_antibypass",
                    "input_sensitivity_antibypass",
                    sens_ok,
                    f"sign-flip RMS delta_R={delta_r:.4f}, delta_Y={delta_y:.4f}",
                )
            else:
                record_case(cases, "F0_integrity_and_antibypass", "input_sensitivity_antibypass", False, "skipped due to prior stream failure")
        except Exception as exc:
            record_case(cases, "F0_integrity_and_antibypass", "input_sensitivity_antibypass", False, str(exc))

        # 4) Extreme boundary & numerical stability check (within CONTRACT.md guarantees: >=1 finite contact per tick, no Inf)
        try:
            obs_edge = mini_s["obs"][:, :80, :].copy()
            # 95 of 96 contacts NaN at t=0 and t=25..30 (only 1 contact finite!)
            obs_edge[:, 0, 1:] = np.nan
            obs_edge[:, 0, 0] = mini_s["X_test"][:, 0, 0]
            obs_edge[:, 25:31, :-1] = np.nan
            obs_edge[:, 25:31, -1] = mini_s["X_test"][:, 25:31, -1]
            # Extreme finite transients (+/-80) on multiple contacts & banks
            obs_edge[:, 10, 0:16] = 80.0
            obs_edge[:, 11, 16:32] = -80.0
            # Frozen zero contacts
            obs_edge[:, 40:70, 32:48] = 0.0
            R_e, Y_e = run_stream(w1, w2, mini_s["X_cal"], mini_s["V_cal"], obs_edge, batch=6)
            record_case(
                cases,
                "F1_causality_determinism_and_edges",
                "extreme_boundary_and_stability",
                True,
                f"passed 95/96-NaN + +/-80 transients + zero-flatline: R in [{R_e.min():.3f},{R_e.max():.3f}], Y in [{Y_e.min():.3f},{Y_e.max():.3f}]",
            )
        except Exception as exc:
            record_case(cases, "F1_causality_determinism_and_edges", "extreme_boundary_and_stability", False, str(exc))

        # ------------------------------------------------------------------
        # F2..F7: Full 12-session multi-regime evaluation (6 regimes x 2 sessions)
        # ------------------------------------------------------------------
        sessions = generate_all_sessions()
        rng_pick = np.random.default_rng(20260731)
        all_session_metrics = []
        session_run_ok = True

        for s in sessions:
            si = s["session_idx"]
            fam = s["regime_family"]
            picks = rng_pick.choice(6, size=2, replace=False)
            try:
                R, Y = run_stream(w1, w2, s["X_cal"], s["V_cal"], s["obs"], batch=6)
                record_case(cases, fam, f"session_{si:02d}_stream_contract", True, "500 ticks valid shape/dtype/finite/bounds")
            except Exception as exc:
                session_run_ok = False
                record_case(cases, fam, f"session_{si:02d}_stream_contract", False, str(exc))
                for mname in SESSION_CAPS:
                    record_case(cases, fam, f"session_{si:02d}_{mname}", False, "skipped due to stream failure")
                continue

            X = s["X_test"]
            V = s["V_test"]
            obs = s["obs"]
            nan_mask = np.isnan(obs)

            miss_err = float(np.sqrt(np.mean((R - X)[nan_mask] ** 2)))
            live_err = float(np.sqrt(np.mean((R - X)[~nan_mask] ** 2)))

            # Independent pristine Encoder.load().embed on 2 uniformly chosen test windows
            zx = enc.embed(X[picks])
            zr = enc.embed(R[picks])
            nx = np.linalg.norm(zx, axis=-1)
            nr = np.linalg.norm(zr, axis=-1)
            if np.any(nx == 0.0) or np.any(nr == 0.0):
                feat_loss = float("inf")
            else:
                cos = np.sum(zx * zr, axis=-1) / (nx * nr)
                feat_loss = float(1.0 - np.mean(cos))

            r2s = r2_axes(Y.reshape(-1, 2), V.reshape(-1, 2))
            mean_r2 = 0.5 * (float(r2s[0]) + float(r2s[1]))
            motor_err = float(np.sqrt(max(0.0, 1.0 - mean_r2)))

            E = Y - V
            slow_mask = np.linalg.norm(V, axis=-1) <= 0.75
            slow_err = float(np.sqrt(np.mean(E[slow_mask] ** 2)))

            dE = E[:, 1:, :] - E[:, :-1, :]
            change_err = float(np.sqrt(np.mean(dE ** 2)))

            m = {
                "missing_error": miss_err,
                "live_error": live_err,
                "feature_loss": feat_loss,
                "motor_error": motor_err,
                "slow_error": slow_err,
                "change_error": change_err,
            }
            all_session_metrics.append({"session": si, "regime": s["regime"], **m})

            for mname, cap in SESSION_CAPS.items():
                val = m[mname]
                ok = bool(np.isfinite(val) and (val <= cap))
                hd = (1.0 - val / cap) * 100.0 if np.isfinite(val) else -999.0
                record_case(
                    cases,
                    fam,
                    f"session_{si:02d}_{mname}",
                    ok,
                    f"{val:.6f} <= {cap:.6f} ({hd:+.1f}% headroom)",
                    metrics={"value": val, "cap": cap, "headroom_pct": round(hd, 2)},
                )

        max_w1_rss = w1.query_rss()
        max_w2_rss = w2.query_rss()

    finally:
        out1, err1 = w1.close()
        out2, err2 = w2.close()
        worker_stdout_bytes = len(out1) + len(out2)
        max_w1_rss = max(max_w1_rss, w1.peak_rss_kib)
        max_w2_rss = max(max_w2_rss, w2.peak_rss_kib)

    # Check stdout silence
    record_case(
        cases,
        "F0_integrity_and_antibypass",
        "isolated_workers_and_stdout_silence",
        worker_stdout_bytes == 0,
        f"worker stdout bytes={worker_stdout_bytes} (stage1={len(out1)}, stage2={len(out2)})",
    )

    # ------------------------------------------------------------------
    # F8: Pooled SLA checks & Resource budget
    # ------------------------------------------------------------------
    pooled_summary = {}
    session_max_summary = {}
    if len(all_session_metrics) == 12 and session_run_ok:
        for mname, cap in POOLED_CAPS.items():
            vals = [m[mname] for m in all_session_metrics]
            pval = float(np.mean(vals))
            wval = float(np.max(vals))
            ok = bool(np.isfinite(pval) and (pval <= cap))
            hd = (1.0 - pval / cap) * 100.0 if np.isfinite(pval) else -999.0
            pooled_summary[mname] = {"value": pval, "cap": cap, "headroom_pct": round(hd, 2), "pass": ok}
            session_max_summary[mname] = {
                "value": wval,
                "cap": SESSION_CAPS[mname],
                "headroom_pct": round((1.0 - wval / SESSION_CAPS[mname]) * 100.0, 2),
                "pass": bool(np.isfinite(wval) and wval <= SESSION_CAPS[mname]),
            }
            record_case(
                cases,
                "F8_pooled_sla_and_resources",
                f"pooled_{mname}",
                ok,
                f"{pval:.6f} <= {cap:.6f} ({hd:+.1f}% headroom)",
                metrics={"value": pval, "cap": cap, "headroom_pct": round(hd, 2)},
            )
    else:
        for mname, cap in POOLED_CAPS.items():
            record_case(
                cases,
                "F8_pooled_sla_and_resources",
                f"pooled_{mname}",
                False,
                f"incomplete sessions ({len(all_session_metrics)}/12)",
            )

    p_rss = parent_peak_rss_kib()
    total_mem_mib = (p_rss + max_w1_rss + max_w2_rss) / 1024.0
    mem_ok = total_mem_mib <= MAX_TOTAL_MEM_MIB
    record_case(
        cases,
        "F8_pooled_sla_and_resources",
        "memory_budget_under_3gib",
        mem_ok,
        f"total peak RSS = {total_mem_mib:.1f} MiB <= {MAX_TOTAL_MEM_MIB:.1f} MiB (parent={p_rss/1024:.1f}, stage1={max_w1_rss/1024:.1f}, stage2={max_w2_rss/1024:.1f})",
        metrics={"total_mib": round(total_mem_mib, 2), "limit_mib": MAX_TOTAL_MEM_MIB},
    )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "total_peak_rss_mib": round(total_mem_mib, 2),
        "pooled": pooled_summary,
        "session_max": session_max_summary,
        "sessions": all_session_metrics,
    }
    finalize_and_write(cases, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
