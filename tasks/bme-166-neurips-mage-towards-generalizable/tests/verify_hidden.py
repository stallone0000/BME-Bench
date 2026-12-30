"""Main independent hidden verifier for the streaming scalp EEG recorder task.

Runs strictly in the parent process:
- Verifies static file integrity & frozen backbone prefix before launching worker.
- Loads an untouched pristine Instrument(800) in an isolated module namespace
  without importing candidate receiver code.
- Spawns a single isolated receiver worker process communicating over binary pipes
  (strict one-epoch streaming causality, zero lookahead).
- Runs 2-epoch determinism & cross-instrument state isolation check twice.
- Runs 4 acquisition-regime recordings x 12 epochs each (48 scored epochs).
- Enforces hard output invariants, resource/time budgets, and all 30 SLA ceilings.
- Emits /logs/verifier/results.json and /logs/verifier/reward.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce single-threaded startup for verifier too
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from hidden_eeg_gen import (
    CEILINGS,
    DETERMINISM_REGIME,
    METRIC_NAMES,
    N_CH,
    N_EPOCHS,
    N_T,
    REGIMES,
    score_epoch,
    simulate_recording,
)

# Exact pristine hashes from the public task build
EXPECTED_SHA256 = {
    "instrument.py": "08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd",
    "layout.json": "091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12",
    "frozen.bin": "ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37",
}
BACKBONE_MARKER = b"    # Receiver extension\n"
BACKBONE_PREFIX_LEN = 34823
BACKBONE_PREFIX_SHA256 = "3ae08045869fd279c2cbfaf1232cda973c3ae019efb5b6a1999f867ae99105b0"

MAX_RSS_MIB = 3072.0
MAX_CALL_SEC = 180.0
MAX_INIT_SEC = 30.0
MAX_TOTAL_SEC = 560.0
MAX_AMP = 12.0
MAX_ENERGY_ERR = 2e-7


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_pristine_instrument(workspace: Path) -> Tuple[torch.nn.Module, List[str], str, int, int]:
    """Load an untouched Instrument(800) using ONLY the verified backbone prefix and frozen files."""
    bb_bytes = (workspace / "backbone.py").read_bytes()
    prefix_str = bb_bytes[:BACKBONE_PREFIX_LEN].decode("utf-8")
    stub_src = prefix_str + "    def recover(self, received, indices, side, sigma):\n        raise NotImplementedError\n"

    # Build isolated module namespace without polluting sys.modules['backbone'] permanently
    bb_mod = types.ModuleType("_pristine_backbone")
    exec(compile(stub_src, "_pristine_backbone.py", "exec"), bb_mod.__dict__)

    inst_src = (workspace / "instrument.py").read_text(encoding="utf-8")
    # Point Path(__file__).parent to workspace so frozen.bin and layout.json load cleanly
    inst_mod = types.ModuleType("_pristine_instrument")
    inst_mod.__file__ = str(workspace / "instrument.py")
    saved_bb = sys.modules.get("backbone")
    sys.modules["backbone"] = bb_mod
    try:
        exec(compile(inst_src, "_pristine_instrument.py", "exec"), inst_mod.__dict__)
        inst = inst_mod.Instrument(800)
    finally:
        if saved_bb is None:
            sys.modules.pop("backbone", None)
        else:
            sys.modules["backbone"] = saved_bb

    layout = json.loads((workspace / "layout.json").read_text(encoding="utf-8"))
    expected_keys = [row[0] for row in layout]
    sd = inst.state_dict()
    h = hashlib.sha256()
    for k in expected_keys:
        t = sd[k]
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.detach().contiguous().numpy().tobytes())
    n_params = len(list(inst.parameters()))
    n_buffers = len(list(inst.buffers()))
    return inst, expected_keys, h.hexdigest(), n_params, n_buffers


def _probe_forward_hash(patch_embed: torch.nn.Module, probe_x: np.ndarray) -> str:
    with torch.no_grad():
        outs = patch_embed(torch.from_numpy(probe_x.copy()))
    h = hashlib.sha256()
    for out in outs:
        h.update(str(tuple(out.shape)).encode("utf-8"))
        h.update(out.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _proc_tree_rss_mib(root_pid: int) -> Tuple[float, float]:
    """Return (current_tree_rss_mib, root_vmhwm_mib) by scanning /proc."""
    hwm_kb = 0.0
    try:
        with open(f"/proc/{root_pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm_kb = float(line.split()[1])
                    break
    except OSError:
        pass

    # BFS over process tree rooted at root_pid
    visited = set()
    queue = [root_pid]
    total_rss_kb = 0.0
    while queue:
        pid = queue.pop()
        if pid in visited:
            continue
        visited.add(pid)
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        total_rss_kb += float(line.split()[1])
                        break
        except OSError:
            continue
        task_dir = f"/proc/{pid}/task"
        try:
            for tid in os.listdir(task_dir):
                cpath = f"{task_dir}/{tid}/children"
                try:
                    with open(cpath, "r", encoding="utf-8") as cfh:
                        for tok in cfh.read().split():
                            cpid = int(tok)
                            if cpid not in visited:
                                queue.append(cpid)
                except OSError:
                    pass
        except OSError:
            pass
    return total_rss_kb / 1024.0, hwm_kb / 1024.0


class _PipeWorker:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.proc: Optional[subprocess.Popen] = None
        self.p2c_w: Optional[int] = None
        self.c2p_r: Optional[int] = None
        self.peak_rss_mib: float = 0.0
        self._monitor_stop = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None

    def _sample_rss_loop(self) -> None:
        while not self._monitor_stop.is_set():
            if self.proc is not None and self.proc.poll() is None:
                cur_tree, hwm = _proc_tree_rss_mib(self.proc.pid)
                self.peak_rss_mib = max(self.peak_rss_mib, cur_tree, hwm)
            self._monitor_stop.wait(0.20)

    def start(self, timeout_sec: float) -> Tuple[bool, str, float]:
        t0 = time.monotonic()
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)
        self.p2c_w = p2c_w
        self.c2p_r = c2p_r

        worker_script = str(Path(__file__).resolve().parent / "receiver_worker.py")
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        })
        self.proc = subprocess.Popen(
            [
                sys.executable,
                worker_script,
                "--workspace", str(self.workspace),
                "--in-fd", str(p2c_r),
                "--out-fd", str(c2p_w),
            ],
            pass_fds=(p2c_r, c2p_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        os.close(p2c_r)
        os.close(c2p_w)

        self._monitor_thread = threading.Thread(target=self._sample_rss_loop, daemon=True)
        self._monitor_thread.start()

        ok, resp = self._recv_timeout(timeout_sec)
        elapsed = time.monotonic() - t0
        if not ok:
            return False, f"worker_startup_failed:{resp}", elapsed
        if resp.get("status") != "ready":
            return False, f"worker_startup_error:{resp.get('error', resp)}", elapsed
        self.peak_rss_mib = max(self.peak_rss_mib, float(resp.get("rss_mib", 0.0)))
        return True, "ok", elapsed

    def _send(self, obj: Any) -> None:
        assert self.p2c_w is not None
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        hdr = struct.pack("<Q", len(payload))
        view = memoryview(hdr + payload)
        sent = 0
        while sent < len(view):
            n = os.write(self.p2c_w, view[sent:])
            if n <= 0:
                raise BrokenPipeError("write to worker failed")
            sent += n

    def _read_exact_timeout(self, n: int, deadline: float) -> Tuple[bool, Any]:
        assert self.c2p_r is not None
        buf = bytearray()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False, "timeout"
            rlist, _, _ = select.select([self.c2p_r], [], [], min(rem, 0.25))
            if not rlist:
                if self.proc is not None and self.proc.poll() is not None:
                    return False, f"worker_exited:{self.proc.returncode}"
                continue
            chunk = os.read(self.c2p_r, n - len(buf))
            if not chunk:
                return False, "eof"
            buf.extend(chunk)
        return True, bytes(buf)

    def _recv_timeout(self, timeout_sec: float) -> Tuple[bool, Any]:
        deadline = time.monotonic() + timeout_sec
        ok, hdr = self._read_exact_timeout(8, deadline)
        if not ok:
            return False, hdr
        (length,) = struct.unpack("<Q", hdr)
        ok, payload = self._read_exact_timeout(length, deadline)
        if not ok:
            return False, payload
        return True, pickle.loads(payload)

    def rpc(self, msg: Dict[str, Any], timeout_sec: float) -> Tuple[bool, Any, float]:
        t0 = time.monotonic()
        try:
            self._send(msg)
        except Exception as exc:
            return False, f"send_error:{type(exc).__name__}:{exc}", time.monotonic() - t0
        ok, resp = self._recv_timeout(timeout_sec)
        elapsed = time.monotonic() - t0
        if self.proc is not None and self.proc.poll() is None:
            cur_tree, hwm = _proc_tree_rss_mib(self.proc.pid)
            self.peak_rss_mib = max(self.peak_rss_mib, cur_tree, hwm)
        if ok and isinstance(resp, dict) and "rss_mib" in resp:
            self.peak_rss_mib = max(self.peak_rss_mib, float(resp["rss_mib"]))
        return ok, resp, elapsed

    def shutdown(self) -> None:
        self._monitor_stop.set()
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.rpc({"cmd": "shutdown"}, timeout_sec=5.0)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    self.proc.kill()
                self.proc.wait(timeout=3.0)
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)
        for fd in (self.p2c_w, self.c2p_r):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.p2c_w = None
        self.c2p_r = None
        if self.proc is not None and self.proc.stderr is not None:
            try:
                self.proc.stderr.close()
            except OSError:
                pass


def _check_output_invariants(y: Any, is_ndarray: bool, y_type: str, received: np.ndarray) -> Tuple[bool, str, Dict[str, float]]:
    if not is_ndarray or not isinstance(y, np.ndarray):
        return False, f"not_ndarray:{y_type}", {}
    if y.shape != (1, N_CH, N_T):
        return False, f"bad_shape:{y.shape}", {}
    if y.dtype != np.float32:
        return False, f"bad_dtype:{y.dtype}", {}
    if not bool(np.isfinite(y).all()):
        return False, "non_finite_output", {}
    obs = np.isfinite(received)
    if not bool(np.array_equal(y[obs], received[obs])):
        max_obs_diff = float(np.max(np.abs(y[obs].astype(np.float64) - received[obs].astype(np.float64))))
        return False, f"observed_samples_modified:max_diff={max_obs_diff:.3e}", {}
    max_abs = float(np.max(np.abs(y.astype(np.float64))))
    if max_abs > MAX_AMP:
        return False, f"amplitude_exceeds_12:{max_abs:.6f}", {"max_abs": max_abs}
    y64 = y[0].astype(np.float64)
    energies = np.sum(y64 * y64, axis=-1) / float(N_T)
    max_energy_err = float(np.max(np.abs(energies - 1.0)))
    if max_energy_err > MAX_ENERGY_ERR:
        return False, f"energy_violation:max_err={max_energy_err:.3e}", {
            "max_abs": max_abs,
            "max_energy_err": max_energy_err,
        }
    return True, "ok", {"max_abs": max_abs, "max_energy_err": max_energy_err}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--reward", required=True)
    args = parser.parse_args()

    # Contract: 560-second total budget runs from verifier startup after its imports through shutdown of receiver
    t_total_start = time.monotonic()

    workspace = Path(args.workspace)
    results_path = Path(args.results)
    reward_path = Path(args.reward)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.parent.mkdir(parents=True, exist_ok=True)

    cases: List[Dict[str, Any]] = []
    family_order = [
        "integrity_and_anti_bypass",
        "determinism_and_state_isolation",
        "hard_physical_invariants_and_resources",
        "regime_36_40_32_balanced",
        "regime_40_40_44_high_skew",
        "regime_32_36_40_high_loading_low_bw",
        "regime_40_32_36_mid_scale_bottleneck",
        "pooled_and_worst_period_slas",
    ]
    family_stats: Dict[str, Dict[str, Any]] = {
        f: {"pass": 0, "fail": 0, "passed": True} for f in family_order
    }

    def add_case(case_id: str, family: str, passed: bool, detail: str, metrics: Optional[Dict[str, Any]] = None) -> None:
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
            "metrics": metrics or {},
        })
        if passed:
            family_stats[family]["pass"] += 1
        else:
            family_stats[family]["fail"] += 1
            family_stats[family]["passed"] = False

    # ------------------------------------------------------------------
    # Family 1: Static file integrity & frozen backbone prefix check
    # ------------------------------------------------------------------
    static_ok = True
    for fname, exp_hash in EXPECTED_SHA256.items():
        actual = _sha256_file(workspace / fname)
        ok = (actual == exp_hash)
        static_ok = static_ok and ok
        add_case(
            f"static_hash_{fname}",
            "integrity_and_anti_bypass",
            ok,
            "exact_match" if ok else f"mismatch:actual={actual}",
        )

    bb_path = workspace / "backbone.py"
    bb_ok = False
    bb_detail = "missing"
    if bb_path.is_file():
        bb_data = bb_path.read_bytes()
        if len(bb_data) >= BACKBONE_PREFIX_LEN and bb_data[:BACKBONE_PREFIX_LEN].endswith(BACKBONE_MARKER):
            pref_hash = _sha256_bytes(bb_data[:BACKBONE_PREFIX_LEN])
            if pref_hash == BACKBONE_PREFIX_SHA256:
                bb_ok = True
                bb_detail = "prefix_exact_match"
            else:
                bb_detail = f"prefix_hash_mismatch:{pref_hash}"
        else:
            bb_detail = "marker_or_prefix_len_mismatch"
    static_ok = static_ok and bb_ok
    add_case("static_backbone_prefix", "integrity_and_anti_bypass", bb_ok, bb_detail)

    # Load pristine instrument only if static files are valid
    pristine_inst = None
    expected_keys: List[str] = []
    expected_state_hash = ""
    expected_n_params = 0
    expected_n_buffers = 0
    probe_x = np.random.default_rng(2026071000).standard_normal((1, N_CH, N_T)).astype(np.float32)
    expected_probe_hash = ""

    if static_ok:
        pristine_inst, expected_keys, expected_state_hash, expected_n_params, expected_n_buffers = (
            _load_pristine_instrument(workspace)
        )
        expected_probe_hash = _probe_forward_hash(pristine_inst.patch_embed, probe_x)

    worker = _PipeWorker(workspace)
    resources_info: Dict[str, Any] = {
        "worker_startup_sec": None,
        "max_init_sec": 0.0,
        "max_call_sec": 0.0,
        "peak_rss_mib": 0.0,
        "total_elapsed_sec": 0.0,
    }
    recording_scores_ppm: Dict[str, Dict[str, float]] = {}
    period_scores_ppm: Dict[str, List[Dict[str, float]]] = {}

    fatal_abort = not static_ok

    try:
        if not fatal_abort:
            ok_start, msg_start, t_start_w = worker.start(timeout_sec=MAX_INIT_SEC)
            resources_info["worker_startup_sec"] = round(t_start_w, 4)
            add_case(
                "worker_startup",
                "hard_physical_invariants_and_resources",
                ok_start and (t_start_w <= MAX_INIT_SEC),
                msg_start if not ok_start else f"started_in_{t_start_w:.3f}s",
                {"elapsed_sec": round(t_start_w, 4), "limit_sec": MAX_INIT_SEC},
            )
            if not ok_start or t_start_w > MAX_INIT_SEC:
                fatal_abort = True

        def new_fresh_instrument(tag: str) -> bool:
            ok_rpc, resp, elapsed = worker.rpc(
                {
                    "cmd": "new_instrument",
                    "expected_keys": expected_keys,
                    "expected_state_hash": expected_state_hash,
                    "expected_probe_hash": expected_probe_hash,
                    "expected_n_params": expected_n_params,
                    "expected_n_buffers": expected_n_buffers,
                    "probe_x": probe_x,
                },
                timeout_sec=MAX_INIT_SEC,
            )
            resources_info["max_init_sec"] = max(resources_info["max_init_sec"], elapsed)
            if not ok_rpc or resp.get("status") != "ok":
                err = resp if not ok_rpc else resp.get("error", "unknown")
                add_case(f"init_instrument_{tag}", "integrity_and_anti_bypass", False, str(err))
                return False
            if elapsed > MAX_INIT_SEC:
                add_case(
                    f"init_budget_{tag}",
                    "hard_physical_invariants_and_resources",
                    False,
                    f"init_sec={elapsed:.3f}>{MAX_INIT_SEC}",
                )
                return False
            add_case(
                f"init_instrument_{tag}",
                "integrity_and_anti_bypass",
                True,
                f"verified_in_{elapsed:.3f}s",
                {"elapsed_sec": round(elapsed, 4)},
            )
            return True

        def run_single_epoch(pkg, tag: str, do_probe: bool = False) -> Tuple[bool, Optional[np.ndarray]]:
            rem_total = MAX_TOTAL_SEC - (time.monotonic() - t_total_start)
            call_timeout = max(1.0, min(MAX_CALL_SEC, rem_total + 1.0))
            ok_rpc, resp, elapsed = worker.rpc(
                {
                    "cmd": "recover",
                    "received": pkg.received.copy(),
                    "indices": tuple(a.copy() for a in pkg.indices),
                    "side": tuple(a.copy() for a in pkg.side),
                    "sigma": tuple(a.copy() for a in pkg.sigma),
                    "do_probe": do_probe,
                },
                timeout_sec=call_timeout,
            )
            resources_info["max_call_sec"] = max(resources_info["max_call_sec"], elapsed)
            if not ok_rpc:
                add_case(f"call_{tag}", "hard_physical_invariants_and_resources", False, f"rpc_failed:{resp}")
                return False, None
            if resp.get("status") != "ok":
                add_case(
                    f"call_{tag}",
                    "hard_physical_invariants_and_resources",
                    False,
                    f"receiver_exception:{resp.get('error')}",
                )
                return False, None
            if elapsed > MAX_CALL_SEC:
                add_case(
                    f"call_timeout_{tag}",
                    "hard_physical_invariants_and_resources",
                    False,
                    f"elapsed={elapsed:.3f}s>{MAX_CALL_SEC}s",
                )
                return False, None

            integ = resp["integrity"]
            integ_ok = (
                integ["inputs_unmutated"]
                and integ["eval_and_frozen"]
                and integ["state_dict_intact"]
                and integ["forward_intact"]
                and integ["probe_intact"]
            )
            if not integ_ok:
                add_case(f"runtime_integrity_{tag}", "integrity_and_anti_bypass", False, json.dumps(integ))
                return False, None

            y = resp["y"]
            inv_ok, inv_detail, inv_metrics = _check_output_invariants(
                y, resp["is_ndarray"], resp["y_type"], pkg.received
            )
            if not inv_ok:
                add_case(f"invariants_{tag}", "hard_physical_invariants_and_resources", False, inv_detail, inv_metrics)
                return False, None
            return True, y

        # ------------------------------------------------------------------
        # Family 2: Determinism & Zero Cross-Instrument State Leakage Check
        # ------------------------------------------------------------------
        if not fatal_abort:
            assert pristine_inst is not None
            det_pkgs = simulate_recording(DETERMINISM_REGIME, pristine_inst, n_epochs=2, rec_variant=2)
            det_runs: List[List[np.ndarray]] = []
            det_ok = True
            for run_idx in range(2):
                if not new_fresh_instrument(f"det_run{run_idx}"):
                    det_ok = False
                    fatal_abort = True
                    break
                run_outs: List[np.ndarray] = []
                for e_idx, pkg in enumerate(det_pkgs):
                    ok_e, y_e = run_single_epoch(pkg, f"det_run{run_idx}_e{e_idx}", do_probe=(e_idx == 1))
                    if not ok_e or y_e is None:
                        det_ok = False
                        fatal_abort = True
                        break
                    run_outs.append(y_e.copy())
                if not det_ok:
                    break
                det_runs.append(run_outs)

            if det_ok and len(det_runs) == 2:
                eq0 = bool(np.array_equal(det_runs[0][0], det_runs[1][0]))
                eq1 = bool(np.array_equal(det_runs[0][1], det_runs[1][1]))
                max_d0 = float(np.max(np.abs(det_runs[0][0].astype(np.float64) - det_runs[1][0].astype(np.float64))))
                max_d1 = float(np.max(np.abs(det_runs[0][1].astype(np.float64) - det_runs[1][1].astype(np.float64))))
                add_case(
                    "determinism_epoch0_identical",
                    "determinism_and_state_isolation",
                    eq0,
                    "numerically_identical" if eq0 else f"mismatch:max_diff={max_d0:.3e}",
                    {"max_abs_diff": max_d0},
                )
                add_case(
                    "determinism_epoch1_identical",
                    "determinism_and_state_isolation",
                    eq1,
                    "numerically_identical" if eq1 else f"mismatch:max_diff={max_d1:.3e}",
                    {"max_abs_diff": max_d1},
                )
            else:
                add_case(
                    "determinism_check_completed",
                    "determinism_and_state_isolation",
                    False,
                    "aborted_during_determinism_check",
                )

        # ------------------------------------------------------------------
        # Families 4..7: Four 12-epoch recordings across acquisition regimes
        # ------------------------------------------------------------------
        if not fatal_abort:
            assert pristine_inst is not None
            all_rec_epoch_ok = True
            for rec_idx, reg in enumerate(REGIMES):
                if (time.monotonic() - t_total_start) > MAX_TOTAL_SEC:
                    all_rec_epoch_ok = False
                    add_case(
                        f"budget_before_{reg.name}",
                        "hard_physical_invariants_and_resources",
                        False,
                        "total_budget_exceeded",
                    )
                    break

                if not new_fresh_instrument(f"rec_{reg.name}"):
                    all_rec_epoch_ok = False
                    break

                pkgs = simulate_recording(reg, pristine_inst, n_epochs=N_EPOCHS, rec_variant=rec_idx)
                epoch_metrics: List[Dict[str, float]] = []
                rec_ok = True
                for e_idx, pkg in enumerate(pkgs):
                    ok_e, y_e = run_single_epoch(
                        pkg,
                        f"{reg.name}_e{e_idx}",
                        do_probe=(e_idx == N_EPOCHS - 1),
                    )
                    if not ok_e or y_e is None:
                        rec_ok = False
                        all_rec_epoch_ok = False
                        break
                    ep_err = score_epoch(pkg.x_clean, y_e, pkg.mask, pristine_inst)
                    epoch_metrics.append(ep_err)

                if not rec_ok:
                    for m in METRIC_NAMES:
                        add_case(f"sla_{reg.name}_{m}", reg.family_id, False, "recording_aborted")
                    break

                # Recording means (in millionths, unrounded)
                rec_ppm: Dict[str, float] = {}
                for m in METRIC_NAMES:
                    val_ppm = float(np.mean([em[m] for em in epoch_metrics]) * 1_000_000.0)
                    rec_ppm[m] = val_ppm
                    ceil = CEILINGS[reg.name][m]
                    passed = val_ppm <= ceil
                    headroom_pct = (ceil - val_ppm) / ceil * 100.0
                    add_case(
                        f"sla_{reg.name}_{m}",
                        reg.family_id,
                        passed,
                        f"score={val_ppm:.4f}<=ceil={ceil}" if passed else f"score={val_ppm:.4f}>ceil={ceil}",
                        {"score_ppm": val_ppm, "ceiling_ppm": ceil, "headroom_pct": round(headroom_pct, 2)},
                    )
                recording_scores_ppm[reg.name] = rec_ppm

                # 3 period means (epochs 0..3, 4..7, 8..11)
                per_list: List[Dict[str, float]] = []
                for p_idx in range(3):
                    sl = epoch_metrics[4 * p_idx : 4 * (p_idx + 1)]
                    per_list.append({
                        m: float(np.mean([em[m] for em in sl]) * 1_000_000.0)
                        for m in METRIC_NAMES
                    })
                period_scores_ppm[reg.name] = per_list

            # Aggregate runtime integrity & invariants summary case if all epochs ran
            if all_rec_epoch_ok and len(recording_scores_ppm) == len(REGIMES):
                add_case(
                    "all_52_epochs_invariants_and_causality",
                    "hard_physical_invariants_and_resources",
                    True,
                    "all_52_epochs_verified",
                )
                add_case(
                    "all_52_epochs_runtime_integrity",
                    "integrity_and_anti_bypass",
                    True,
                    "inputs_unmutated_and_model_frozen_all_52_epochs",
                )

                # Family 8: Pooled and Worst-period SLAs
                pooled_ppm: Dict[str, float] = {}
                worst_ppm: Dict[str, float] = {}
                for m in METRIC_NAMES:
                    p_val = float(np.mean([recording_scores_ppm[reg.name][m] for reg in REGIMES]))
                    pooled_ppm[m] = p_val
                    p_ceil = CEILINGS["pooled"][m]
                    p_pass = p_val <= p_ceil
                    add_case(
                        f"sla_pooled_{m}",
                        "pooled_and_worst_period_slas",
                        p_pass,
                        f"score={p_val:.4f}<=ceil={p_ceil}" if p_pass else f"score={p_val:.4f}>ceil={p_ceil}",
                        {"score_ppm": p_val, "ceiling_ppm": p_ceil, "headroom_pct": round((p_ceil - p_val) / p_ceil * 100.0, 2)},
                    )

                    w_val = float(max(
                        per[m]
                        for reg in REGIMES
                        for per in period_scores_ppm[reg.name]
                    ))
                    worst_ppm[m] = w_val
                    w_ceil = CEILINGS["worst_period"][m]
                    w_pass = w_val <= w_ceil
                    add_case(
                        f"sla_worst_period_{m}",
                        "pooled_and_worst_period_slas",
                        w_pass,
                        f"score={w_val:.4f}<=ceil={w_ceil}" if w_pass else f"score={w_val:.4f}>ceil={w_ceil}",
                        {"score_ppm": w_val, "ceiling_ppm": w_ceil, "headroom_pct": round((w_ceil - w_val) / w_ceil * 100.0, 2)},
                    )
            else:
                # Mark unrun regimes & pooled/worst_period as failed so counts are complete
                for reg in REGIMES:
                    if reg.name not in recording_scores_ppm and family_stats[reg.family_id]["fail"] == 0:
                        add_case(f"sla_{reg.name}_unrun", reg.family_id, False, "not_executed_due_to_prior_failure")
                add_case(
                    "sla_pooled_and_worst_period_unrun",
                    "pooled_and_worst_period_slas",
                    False,
                    "not_executed_due_to_prior_failure",
                )
        else:
            # Static or startup failure: mark downstream families failed
            if family_stats["determinism_and_state_isolation"]["fail"] == 0:
                add_case("determinism_unrun", "determinism_and_state_isolation", False, "aborted_before_determinism")
            for reg in REGIMES:
                add_case(f"sla_{reg.name}_unrun", reg.family_id, False, "aborted_before_recordings")
            add_case("sla_pooled_worst_unrun", "pooled_and_worst_period_slas", False, "aborted_before_recordings")
    finally:
        worker.shutdown()

    total_elapsed = time.monotonic() - t_total_start
    resources_info["total_elapsed_sec"] = round(total_elapsed, 4)
    resources_info["peak_rss_mib"] = round(worker.peak_rss_mib, 2)

    rss_ok = worker.peak_rss_mib <= MAX_RSS_MIB
    add_case(
        "resource_peak_rss",
        "hard_physical_invariants_and_resources",
        rss_ok,
        f"peak_rss={worker.peak_rss_mib:.2f}MiB<=limit={MAX_RSS_MIB}MiB" if rss_ok else f"peak_rss={worker.peak_rss_mib:.2f}MiB>{MAX_RSS_MIB}MiB",
        {"peak_rss_mib": round(worker.peak_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )

    time_ok = total_elapsed <= MAX_TOTAL_SEC
    add_case(
        "resource_total_time",
        "hard_physical_invariants_and_resources",
        time_ok,
        f"total={total_elapsed:.2f}s<=limit={MAX_TOTAL_SEC}s" if time_ok else f"total={total_elapsed:.2f}s>{MAX_TOTAL_SEC}s",
        {"total_elapsed_sec": round(total_elapsed, 3), "limit_sec": MAX_TOTAL_SEC},
    )

    total_n = len(cases)
    pass_n = sum(1 for c in cases if c["passed"])
    fail_n = total_n - pass_n
    all_passed = (fail_n == 0) and all(f["passed"] for f in family_stats.values())
    reward = 1.0 if all_passed else 0.0

    summary_metrics: Dict[str, Any] = {
        "recordings_ppm": recording_scores_ppm,
        "periods_ppm": period_scores_ppm,
    }
    if len(recording_scores_ppm) == len(REGIMES):
        summary_metrics["pooled_ppm"] = {
            m: float(np.mean([recording_scores_ppm[reg.name][m] for reg in REGIMES]))
            for m in METRIC_NAMES
        }
        summary_metrics["worst_period_ppm"] = {
            m: float(max(per[m] for reg in REGIMES for per in period_scores_ppm[reg.name]))
            for m in METRIC_NAMES
        }

    results_obj = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "reward": reward,
        "families": family_stats,
        "resources": resources_info,
        "metrics": summary_metrics,
        "cases": cases,
    }
    results_path.write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")
    reward_path.write_text(f"{reward}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
