"""Blind independent grader for streaming chest phantom task (CONTRACT.md)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pickle
import queue
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure /tests is on path for phantom_gen and pristine ref_nets
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from phantom_gen import FAMILIES, SessionData, SessionSpec, build_session_manifest, generate_session
from ref_nets.readout import assemble, cycles

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
REF_NETS_DIR = TESTS_DIR / "ref_nets"

MAX_FILE_BYTES = 1024 * 1024  # 1 MiB
MAX_RSS_KIB = 3 * 1024 * 1024  # strictly < 3 GiB
MIN_SEPARATION_SAMPLES = 90.0  # 450 ms at 200 Hz
REPLAY_TOL = 1e-12
GLOBAL_DEADLINE_SEC = float(os.environ.get("GRADER_DEADLINE_SEC", "940.0"))
PER_SESSION_TIMEOUT_SEC = float(os.environ.get("PER_SESSION_TIMEOUT_SEC", "45.0"))

IMMUTABLE_MODULES = ("__init__.py", "equations.py", "ode_params.py", "readout.py")
EDITABLE_MODULES = ("decoder.py", "ODE_solver.py")
AXES = ("R", "RR", "T", "Wave", "Cycle", "Peak")

LIMITS: Dict[str, Dict[str, float]] = {
    "Recovery":    {"R": 2.362, "RR": 3.653, "T": 2.675, "Wave": 0.0318,  "Cycle": 0.006721, "Peak": 0.06115},
    "Alternans":   {"R": 1.881, "RR": 2.568, "T": 2.239, "Wave": 0.02732, "Cycle": 0.006706, "Peak": 0.06275},
    "Reflection":  {"R": 2.3,   "RR": 3.568, "T": 2.622, "Wave": 0.03193, "Cycle": 0.006589, "Peak": 0.05929},
    "Reposition":  {"R": 2.53,  "RR": 3.867, "T": 2.843, "Wave": 0.03509, "Cycle": 0.007291, "Peak": 0.06647},
    "Sparse":      {"R": 2.169, "RR": 3.283, "T": 2.5,   "Wave": 0.02997, "Cycle": 0.00637,  "Peak": 0.05843},
    "Dense":       {"R": 2.365, "RR": 3.554, "T": 2.71,  "Wave": 0.03333, "Cycle": 0.007237, "Peak": 0.0663},
    "Fast":        {"R": 2.336, "RR": 3.528, "T": 2.534, "Wave": 0.03953, "Cycle": 0.006836, "Peak": 0.06232},
    "Long":        {"R": 2.225, "RR": 3.354, "T": 2.621, "Wave": 0.02656, "Cycle": 0.006796, "Peak": 0.06232},
    "Fast sparse": {"R": 2.216, "RR": 3.346, "T": 2.433, "Wave": 0.03744, "Cycle": 0.006421, "Peak": 0.0594},
    "Fast dense":  {"R": 2.469, "RR": 3.686, "T": 2.696, "Wave": 0.04231, "Cycle": 0.007401, "Peak": 0.06695},
    "Long sparse": {"R": 2.137, "RR": 3.241, "T": 2.532, "Wave": 0.02533, "Cycle": 0.006313, "Peak": 0.05778},
    "Long dense":  {"R": 2.316, "RR": 3.467, "T": 2.712, "Wave": 0.02776, "Cycle": 0.007229, "Peak": 0.06597},
    "Pooled":      {"R": 2.265, "RR": 3.415, "T": 2.596, "Wave": 0.0317,  "Cycle": 0.00686,  "Peak": 0.06285},
}


def _send_msg(sock: socket.socket, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Worker socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Any:
    header = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", header)
    return pickle.loads(_recv_exact(sock, length))


class ZygoteClient:
    """Manages one Zero-Truth Zygote subprocess and streaming session calls."""

    def __init__(self, stage_dir: Path, tmp_root: Path):
        self.sock_path = str(tmp_root / f"zygote_{os.getpid()}_{time.time_ns()}.sock")
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "zygote_worker.py"), self.sock_path, str(stage_dir)],
            env=env,
            cwd=str(tmp_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # Wait for socket readiness
        deadline = time.monotonic() + 30.0
        while not os.path.exists(self.sock_path):
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"Zygote exited early ({self.proc.returncode}): {err[:400]}")
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError("Timed out waiting for zygote startup")
            time.sleep(0.02)

    def run_session(
        self,
        session: SessionData,
        max_epochs: Optional[int] = None,
        timeout_sec: float = PER_SESSION_TIMEOUT_SEC,
    ) -> Tuple[Optional[np.ndarray], int, Optional[str]]:
        """Stream epochs sequentially to a fresh forked leaf child.

        Returns (global_beats_array_or_None, peak_rss_kib, error_message_or_None).
        """
        n_epochs = len(session.epochs) if max_epochs is None else max_epochs
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_sec)
        try:
            sock.connect(self.sock_path)
            _send_msg(sock, {"cmd": "start_session", "timeout_sec": timeout_sec})

            clock_offset = 0
            out_rows: List[np.ndarray] = []
            for ep_idx in range(n_epochs):
                ep = session.epochs[ep_idx]
                _send_msg(
                    sock,
                    {
                        "cmd": "epoch",
                        "radar": ep.radar,
                        "quiet": ep.quiet,
                        "kernel": session.kernel,
                        "count": ep.count,
                    },
                )
                resp = _recv_msg(sock)
                if not resp.get("ok"):
                    return None, int(resp.get("rss_kib", 0)), str(resp.get("error", "Unknown worker error"))

                beats = resp["beats"]
                if type(beats) is not np.ndarray or beats.dtype != np.float64 or beats.shape != (ep.count, 3):
                    return None, 0, f"Invalid beats return at epoch {ep_idx}"
                if not np.isfinite(beats).all():
                    return None, 0, f"Non-finite values at epoch {ep_idx}"

                r_loc = beats[:, 0]
                s_val = beats[:, 1]
                d_val = beats[:, 2]
                if not (np.all(r_loc >= 0.0) and np.all(r_loc < float(ep.length))):
                    return None, 0, f"Epoch {ep_idx} r out of [0, {ep.length}): min={r_loc.min():.4f}, max={r_loc.max():.4f}"
                if not (np.all(s_val >= -1.0) and np.all(s_val <= 1.0)):
                    return None, 0, f"Epoch {ep_idx} s out of [-1, 1]"
                if not (np.all(d_val >= -1.0) and np.all(d_val <= 1.0)):
                    return None, 0, f"Epoch {ep_idx} d out of [-1, 1]"

                glob_ep = beats.copy()
                glob_ep[:, 0] += clock_offset
                out_rows.append(glob_ep)
                clock_offset += ep.length

            _send_msg(sock, {"cmd": "finish"})
            fin = _recv_msg(sock)
            rss_kib = int(fin.get("rss_kib", 0))
            if not fin.get("ok"):
                return None, rss_kib, str(fin.get("error", "Finish error"))
            if rss_kib >= MAX_RSS_KIB:
                return None, rss_kib, f"Peak RSS {rss_kib / 1024.0:.1f} MiB >= 3072 MiB limit"

            return np.vstack(out_rows), rss_kib, None
        except socket.timeout:
            return None, 0, f"Session timed out after {timeout_sec:.1f}s"
        except Exception as exc:
            return None, 0, f"IPC error: {type(exc).__name__}: {exc}"
        finally:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        try:
            if os.path.exists(self.sock_path):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                sock.connect(self.sock_path)
                _send_msg(sock, {"cmd": "shutdown"})
                _recv_msg(sock)
                sock.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass


def check_source_integrity_and_stage(stage_dir: Path) -> Tuple[bool, List[str]]:
    """Verify source rules from CONTRACT.md and stage ONLY authorized modules."""
    errors: List[str] = []
    ws_nets = WORKSPACE_DIR / "nets"
    if not ws_nets.is_dir() or ws_nets.is_symlink():
        return False, ["Missing or symlinked /workspace/nets directory"]

    all_modules = IMMUTABLE_MODULES + EDITABLE_MODULES
    for name in all_modules:
        cand_path = ws_nets / name
        ref_path = REF_NETS_DIR / name
        try:
            st = os.lstat(cand_path)
        except FileNotFoundError:
            errors.append(f"Missing required module: nets/{name}")
            continue
        if not stat.S_ISREG(st.st_mode):
            errors.append(f"nets/{name} is not a regular file")
            continue
        if st.st_size > MAX_FILE_BYTES:
            errors.append(f"nets/{name} exceeds 1 MiB ({st.st_size} bytes)")
            continue

        cand_bytes = cand_path.read_bytes()
        ref_bytes = ref_path.read_bytes()

        if name in IMMUTABLE_MODULES:
            if cand_bytes != ref_bytes:
                errors.append(f"Immutable module nets/{name} was modified")
        else:
            marker_idx = ref_bytes.index(b"# EDIT BELOW")
            prefix_end = ref_bytes.index(b"\n", marker_idx) + 1
            ref_prefix = ref_bytes[:prefix_end]
            if not cand_bytes.startswith(ref_prefix):
                errors.append(f"Header above/including '# EDIT BELOW' modified in nets/{name}")

    if errors:
        return False, errors

    # Stage ONLY the named modules into an isolated directory using pristine immutable modules
    staged_nets = stage_dir / "nets"
    staged_nets.mkdir(parents=True, exist_ok=True)
    for name in IMMUTABLE_MODULES:
        shutil.copyfile(REF_NETS_DIR / name, staged_nets / name)
    for name in EDITABLE_MODULES:
        shutil.copyfile(ws_nets / name, staged_nets / name)
    return True, []


def compute_session_errors(est_global: np.ndarray, session: SessionData) -> Dict[str, float]:
    """Render both true and estimated sessions independently via pristine readout and score 6 axes."""
    true_global = session.true_global
    n_total = session.total_length

    z_true = cycles(true_global)
    w_true, t_true = assemble(true_global[:, 0], z_true, n_total)

    z_est = cycles(est_global)
    w_est, t_est = assemble(est_global[:, 0], z_est, n_total)

    dr = est_global[:, 0] - true_global[:, 0]
    r_err = float(5.0 * np.mean(np.abs(dr)))
    rr_err = float(5.0 * np.mean(np.abs(np.diff(dr))))
    t_err = float(5.0 * np.mean(np.abs(t_est - t_true)))
    wave_err = float(np.sqrt(np.mean((w_est - w_true) ** 2)))
    cycle_err = float(np.sqrt(np.mean((z_est - z_true) ** 2)))

    peak_true = np.max(z_true, axis=1)
    peak_est = np.max(z_est, axis=1)
    rel_peak = np.abs(peak_est / peak_true - 1.0)
    peak_err = float(np.mean(np.sort(rel_peak)[-8:]))

    return {
        "R": r_err,
        "RR": rr_err,
        "T": t_err,
        "Wave": wave_err,
        "Cycle": cycle_err,
        "Peak": peak_err,
    }


def session_regimes(spec: SessionSpec) -> List[str]:
    return [
        spec.family,
        spec.interference,
        spec.pacing,
        f"{spec.pacing} {spec.interference.lower()}",
        "Pooled",
    ]


def write_outputs(results: Dict[str, Any], passed: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOG_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write("1.0\n" if passed else "0.0\n")


def main() -> int:
    t_start = time.monotonic()
    tmp_root = Path(tempfile.mkdtemp(prefix="bme_grade_"))
    stage_dir = tmp_root / "staged"
    cases: List[Dict[str, Any]] = []
    families_summary: Dict[str, Dict[str, Any]] = {}
    max_rss_kib = 0

    try:
        # 1. Source Integrity & Anti-Bypass Staging
        integrity_ok, integrity_errors = check_source_integrity_and_stage(stage_dir)
        cases.append(
            {
                "id": "source_integrity",
                "family": "SourceIntegrity",
                "passed": integrity_ok,
                "detail": "OK" if integrity_ok else "; ".join(integrity_errors),
            }
        )
        families_summary["SourceIntegrity"] = {
            "total": 1,
            "pass": 1 if integrity_ok else 0,
            "fail": 0 if integrity_ok else 1,
        }

        if not integrity_ok:
            results = {
                "counts": {"total": 1, "pass": 0, "fail": 1},
                "families": families_summary,
                "cases": cases,
                "runtime_sec": round(time.monotonic() - t_start, 3),
                "peak_rss_mib": 0.0,
            }
            write_outputs(results, False)
            return 0

        # 2. Run 160 Hidden Streaming Sessions
        manifest = build_session_manifest()
        regime_buckets: Dict[str, List[Optional[Dict[str, float]]]] = {k: [] for k in LIMITS}
        session_outputs: Dict[int, np.ndarray] = {}
        session_valid_count = 0
        separation_ok_count = 0
        memory_ok_count = 0
        consecutive_failures = 0
        aborted_reason: Optional[str] = None

        # Choose a deterministic hard session for replay (first Reposition Fast Dense session)
        replay_spec = next(
            s for s in manifest if s.family == "Reposition" and s.pacing == "Fast" and s.interference == "Dense"
        )
        replay_session_cache: Optional[SessionData] = None

        # Run session 0 first to detect immediate systematic crash & measure RSS before enabling 2-worker parallelism
        first_spec = manifest[0]
        rest_specs = manifest[1:]
        # Store only compact per-session outcome (never retain all 160 raw radar/quiet arrays in RAM!)
        session_outcomes: Dict[int, Tuple[Optional[Dict[str, float]], int, Optional[str], bool, Optional[np.ndarray], Optional[SessionData]]] = {}

        score_lock = threading.Lock()

        def _exec_one(zg: ZygoteClient, sp: SessionSpec):
            elapsed = time.monotonic() - t_start
            remaining = GLOBAL_DEADLINE_SEC - elapsed
            if remaining <= 20.0:
                return None, 0, f"Global watchdog deadline reached at session {sp.session_id}", False, None, None
            sess = generate_session(sp)
            sess_timeout = min(PER_SESSION_TIMEOUT_SEC, max(5.0, remaining - 15.0))
            est_g, rss_k, err_m = zg.run_session(sess, timeout_sec=sess_timeout)
            keep_sess = sess if sp.session_id == replay_spec.session_id else None
            if err_m is not None or est_g is None:
                return None, rss_k, err_m or "Unknown failure", False, None, keep_sess
            diffs = np.diff(est_g[:, 0])
            min_sep = float(np.min(diffs))
            if min_sep < MIN_SEPARATION_SAMPLES:
                return None, rss_k, f"Min inter-beat separation {min_sep * 5.0:.2f} ms < 450.0 ms", True, None, keep_sess
            with score_lock:
                errs_d = compute_session_errors(est_g, sess)
            keep_est = est_g.copy() if sp.session_id == replay_spec.session_id else None
            return errs_d, rss_k, None, True, keep_est, keep_sess

        z0 = ZygoteClient(stage_dir, tmp_root)
        z1: Optional[ZygoteClient] = None
        try:
            out0 = _exec_one(z0, first_spec)
            session_outcomes[first_spec.session_id] = out0
            if out0[1] > max_rss_kib:
                max_rss_kib = out0[1]

            # Decide worker count: 2 parallel zygotes across 2 CPUs if session 0 succeeded and RSS < 1400 MiB
            use_two = (out0[2] is None) and (out0[1] < 1400 * 1024)
            if use_two:
                z1 = ZygoteClient(stage_dir, tmp_root)
                zg_pool: "queue.Queue[ZygoteClient]" = queue.Queue()
                zg_pool.put(z0)
                zg_pool.put(z1)

                def _pool_task(sp: SessionSpec):
                    zg = zg_pool.get()
                    try:
                        return sp.session_id, _exec_one(zg, sp)
                    finally:
                        zg_pool.put(zg)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [pool.submit(_pool_task, sp) for sp in rest_specs]
                    for fut in as_completed(futs):
                        sid, res_tuple = fut.result()
                        session_outcomes[sid] = res_tuple
            else:
                # Sequential mode with fail-fast on systematic initial failures
                consec_fail = 1 if out0[2] is not None else 0
                valid_so_far = 0 if out0[2] is not None else 1
                for sp in rest_specs:
                    if consec_fail >= 8 and valid_so_far == 0:
                        aborted_reason = f"Fail-fast after {consec_fail} consecutive initial failures: {out0[2]}"
                        break
                    res_tuple = _exec_one(z0, sp)
                    session_outcomes[sp.session_id] = res_tuple
                    if res_tuple[2] is None:
                        consec_fail = 0
                        valid_so_far += 1
                    else:
                        consec_fail += 1
        finally:
            z0.close()
            if z1 is not None:
                z1.close()

        # Aggregate all 160 sessions in deterministic manifest order
        for spec in manifest:
            if spec.session_id not in session_outcomes:
                for reg in session_regimes(spec):
                    regime_buckets[reg].append(None)
                cases.append(
                    {
                        "id": f"session_{spec.session_id:03d}_{spec.family}_{spec.pacing}_{spec.interference}",
                        "family": spec.family,
                        "passed": False,
                        "detail": aborted_reason or "Skipped",
                    }
                )
                continue

            errs, rss_kib, err, mem_ok, keep_est, keep_sess = session_outcomes[spec.session_id]
            if keep_sess is not None:
                replay_session_cache = keep_sess
            if rss_kib > max_rss_kib:
                max_rss_kib = rss_kib
            if mem_ok:
                memory_ok_count += 1

            if err is not None or errs is None:
                for reg in session_regimes(spec):
                    regime_buckets[reg].append(None)
                cases.append(
                    {
                        "id": f"session_{spec.session_id:03d}_{spec.family}_{spec.pacing}_{spec.interference}",
                        "family": spec.family,
                        "passed": False,
                        "detail": err or "Unknown failure",
                    }
                )
            else:
                separation_ok_count += 1
                session_valid_count += 1
                if keep_est is not None:
                    session_outputs[spec.session_id] = keep_est
                for reg in session_regimes(spec):
                    regime_buckets[reg].append(errs)
                cases.append(
                    {
                        "id": f"session_{spec.session_id:03d}_{spec.family}_{spec.pacing}_{spec.interference}",
                        "family": spec.family,
                        "passed": True,
                        "errors": {k: round(v, 6) for k, v in errs.items()},
                    }
                )

        # 3. Interface, Bounds, Separation & Memory Invariant Case
        invariants_ok = (
            session_valid_count == len(manifest)
            and separation_ok_count == len(manifest)
            and memory_ok_count == len(manifest)
            and max_rss_kib < MAX_RSS_KIB
        )
        cases.append(
            {
                "id": "physical_invariants",
                "family": "PhysicalInvariants",
                "passed": invariants_ok,
                "detail": (
                    f"valid={session_valid_count}/{len(manifest)}, "
                    f"sep_ok={separation_ok_count}/{len(manifest)}, "
                    f"mem_ok={memory_ok_count}/{len(manifest)}, "
                    f"peak_rss_mib={max_rss_kib / 1024.0:.1f}"
                    + (f"; aborted: {aborted_reason}" if aborted_reason else "")
                ),
            }
        )
        families_summary["PhysicalInvariants"] = {
            "total": 1,
            "pass": 1 if invariants_ok else 0,
            "fail": 0 if invariants_ok else 1,
        }

        # 4. Determinism & Causal Zero-Lookahead Replay Checks (brand-new OS zygote processes)
        full_replay_ok = False
        ep0_replay_ok = False
        full_replay_detail = "Skipped (target session failed)"
        ep0_replay_detail = "Skipped (target session failed)"

        if replay_spec.session_id in session_outputs and replay_session_cache is not None:
            orig_out = session_outputs[replay_spec.session_id]
            remaining = GLOBAL_DEADLINE_SEC - (time.monotonic() - t_start)
            if remaining > 15.0:
                z_full = ZygoteClient(stage_dir, tmp_root)
                try:
                    rep_full, rss_f, err_f = z_full.run_session(
                        replay_session_cache, max_epochs=4, timeout_sec=min(PER_SESSION_TIMEOUT_SEC, remaining - 5.0)
                    )
                    max_rss_kib = max(max_rss_kib, rss_f)
                finally:
                    z_full.close()
                if err_f is None and rep_full is not None and rep_full.shape == orig_out.shape:
                    diff_full = float(np.max(np.abs(rep_full - orig_out)))
                    full_replay_ok = diff_full <= REPLAY_TOL
                    full_replay_detail = f"max_abs_diff={diff_full:.3e} (limit {REPLAY_TOL:.1e})"
                else:
                    full_replay_detail = f"Replay failed: {err_f}"

            remaining = GLOBAL_DEADLINE_SEC - (time.monotonic() - t_start)
            if remaining > 15.0:
                z_ep0 = ZygoteClient(stage_dir, tmp_root)
                try:
                    rep_ep0, rss_0, err_0 = z_ep0.run_session(
                        replay_session_cache, max_epochs=1, timeout_sec=min(PER_SESSION_TIMEOUT_SEC, remaining - 5.0)
                    )
                    max_rss_kib = max(max_rss_kib, rss_0)
                finally:
                    z_ep0.close()
                if err_0 is None and rep_ep0 is not None and rep_ep0.shape == (12, 3):
                    diff_ep0 = float(np.max(np.abs(rep_ep0 - orig_out[:12])))
                    ep0_replay_ok = diff_ep0 <= REPLAY_TOL
                    ep0_replay_detail = f"max_abs_diff={diff_ep0:.3e} (limit {REPLAY_TOL:.1e})"
                else:
                    ep0_replay_detail = f"Epoch-0 replay failed: {err_0}"

        cases.append(
            {
                "id": "replay_full_session",
                "family": "DeterminismAndCausality",
                "passed": full_replay_ok,
                "detail": full_replay_detail,
            }
        )
        cases.append(
            {
                "id": "replay_epoch0_causal",
                "family": "DeterminismAndCausality",
                "passed": ep0_replay_ok,
                "detail": ep0_replay_detail,
            }
        )
        families_summary["DeterminismAndCausality"] = {
            "total": 2,
            "pass": int(full_replay_ok) + int(ep0_replay_ok),
            "fail": 2 - int(full_replay_ok) - int(ep0_replay_ok),
        }

        # 5. Aggregate 13 Regimes x 6 Axes = 78 SLA Limits
        metrics_report: Dict[str, Dict[str, Any]] = {}
        sla_all_ok = True

        for regime, limits in LIMITS.items():
            bucket = regime_buckets[regime]
            complete = (len(bucket) > 0) and all(item is not None for item in bucket)
            reg_metrics: Dict[str, Any] = {}
            reg_pass = 0
            reg_fail = 0

            for axis in AXES:
                lim = limits[axis]
                if not complete:
                    ok = False
                    mean_val = None
                    headroom_pct = None
                else:
                    vals = [item[axis] for item in bucket if item is not None]
                    mean_val = float(np.mean(vals))
                    ok = bool(mean_val <= lim)
                    headroom_pct = float((lim - mean_val) / lim * 100.0)
                if ok:
                    reg_pass += 1
                else:
                    reg_fail += 1
                    sla_all_ok = False
                reg_metrics[axis] = {
                    "mean": mean_val,
                    "limit": lim,
                    "passed": ok,
                    "headroom_pct": round(headroom_pct, 2) if headroom_pct is not None else None,
                }
                cases.append(
                    {
                        "id": f"sla_{regime.replace(' ', '_')}_{axis}",
                        "family": f"SLA_{regime.replace(' ', '_')}",
                        "passed": ok,
                        "mean": mean_val,
                        "limit": lim,
                    }
                )

            metrics_report[regime] = reg_metrics
            families_summary[f"SLA_{regime.replace(' ', '_')}"] = {
                "total": len(AXES),
                "pass": reg_pass,
                "fail": reg_fail,
            }

        # Compute summary counts over mandatory checks (integrity + invariants + 2 replays + 78 SLAs = 82 mandatory checks)
        mandatory_cases = [c for c in cases if not c["id"].startswith("session_")]
        total_mandatory = len(mandatory_cases)
        pass_mandatory = sum(1 for c in mandatory_cases if c["passed"])
        fail_mandatory = total_mandatory - pass_mandatory

        all_passed = bool(integrity_ok and invariants_ok and full_replay_ok and ep0_replay_ok and sla_all_ok)
        results = {
            "counts": {
                "total": total_mandatory,
                "pass": pass_mandatory,
                "fail": fail_mandatory,
            },
            "session_counts": {
                "total": len(manifest),
                "valid": session_valid_count,
                "separation_ok": separation_ok_count,
                "memory_ok": memory_ok_count,
            },
            "families": families_summary,
            "metrics": metrics_report,
            "cases": mandatory_cases,
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "peak_rss_mib": round(max_rss_kib / 1024.0, 2),
        }
        write_outputs(results, all_passed)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
