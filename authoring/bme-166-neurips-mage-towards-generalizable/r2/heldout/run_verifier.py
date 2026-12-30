"""Independent hidden verifier orchestrator for streaming scalp EEG recovery."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from workload import (
    N_CHANNELS,
    N_SAMPLES,
    POOLED_CEILINGS_PPM,
    PREFIX_SPEC,
    REGIMES,
    generate_recording,
    score_epoch,
)

# Exact frozen SHA-256 digests of the immutable public files and backbone prefix
FROZEN_HASHES = {
    "instrument.py": "08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd",
    "layout.json": "091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12",
    "frozen.bin": "ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37",
}
BACKBONE_MARKER = b"    # Receiver extension\n"
BACKBONE_PREFIX_LEN = 34823
BACKBONE_PREFIX_SHA256 = "3ae08045869fd279c2cbfaf1232cda973c3ae019efb5b6a1999f867ae99105b0"

MAX_PEAK_RSS_MIB = 3072.0
MAX_ABS_AMPLITUDE = 12.0
MAX_POWER_ERR = 2e-7
PER_CALL_TIMEOUT_SEC = 180.0
TOTAL_BUDGET_SEC = 560.0

METRIC_KEYS = ("voltage", "slope", "rhythm", "local_peak", "representation")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Worker IPC closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(conn: socket.socket) -> Any:
    header = _recv_exact(conn, 8)
    (length,) = struct.unpack("!Q", header)
    payload = _recv_exact(conn, length)
    return pickle.loads(payload)


def _send_msg(conn: socket.socket, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!Q", len(payload)))
    conn.sendall(payload)


class ResultTracker:
    def __init__(self) -> None:
        self.cases: List[Dict[str, Any]] = []
        self.families: Dict[str, Dict[str, Any]] = {}

    def add(
        self,
        case_id: str,
        family: str,
        passed: bool,
        detail: str = "",
        value: float | None = None,
        ceiling: float | None = None,
    ) -> None:
        headroom_pct = None
        if value is not None and ceiling is not None and ceiling > 0:
            headroom_pct = round((ceiling - value) / ceiling * 100.0, 2)
        entry: Dict[str, Any] = {
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if value is not None:
            entry["value"] = value
        if ceiling is not None:
            entry["ceiling"] = ceiling
        if headroom_pct is not None:
            entry["headroom_pct"] = headroom_pct
        self.cases.append(entry)

        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def build_report(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        return {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
            "summary": summary,
        }


def check_static_integrity(workspace: Path, tracker: ResultTracker) -> Tuple[bool, bytes | None]:
    fam = "workspace_and_model_integrity"
    all_ok = True

    for fname, expected in FROZEN_HASHES.items():
        p = workspace / fname
        if not p.is_file():
            tracker.add(f"frozen_{fname}", fam, False, f"Missing file: {fname}")
            all_ok = False
            continue
        actual = _sha256_file(p)
        ok = (actual == expected)
        tracker.add(
            f"frozen_{fname}",
            fam,
            ok,
            "Byte-identical" if ok else f"Digest mismatch: {actual[:16]} != {expected[:16]}",
        )
        all_ok = all_ok and ok

    bb_path = workspace / "backbone.py"
    prefix_bytes: bytes | None = None
    if not bb_path.is_file():
        tracker.add("backbone_prefix_exact", fam, False, "Missing backbone.py")
        return False, None

    raw = bb_path.read_bytes()
    prefix_ok = (
        len(raw) >= BACKBONE_PREFIX_LEN
        and raw[:BACKBONE_PREFIX_LEN].endswith(BACKBONE_MARKER)
        and hashlib.sha256(raw[:BACKBONE_PREFIX_LEN]).hexdigest() == BACKBONE_PREFIX_SHA256
    )
    tracker.add(
        "backbone_prefix_exact",
        fam,
        prefix_ok,
        "Prefix byte-identical through '# Receiver extension'" if prefix_ok else "Modified backbone.py before receiver marker",
    )
    if prefix_ok:
        prefix_bytes = raw[:BACKBONE_PREFIX_LEN]
    all_ok = all_ok and prefix_ok

    # AST check on backbone.py: confirm valid Python, MultiScalePatchEmbedding.recover defined,
    # and no redefinition of protected classes/methods
    ast_ok = False
    ast_detail = ""
    try:
        tree = ast.parse(raw.decode("utf-8"))
        top_classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        msp_classes = [n for n in top_classes if n.name == "MultiScalePatchEmbedding"]
        protected_names = {
            "RotaryEmbedding", "FullAttention", "AttentionLayer",
            "SignalTimeBlock", "SignalChannelBlock",
            "ChannelTimeSignalEncoderLayer", "ChannelTimeSignalEncoder",
            "PatchEmbedding", "SignalAggregator", "MultiScalePatchEmbedding",
        }
        dup_protected = [
            name for name in protected_names
            if sum(1 for c in top_classes if c.name == name) != 1
        ]
        if dup_protected:
            ast_detail = f"Redefined or missing protected classes: {dup_protected}"
        elif len(msp_classes) != 1:
            ast_detail = "Expected single MultiScalePatchEmbedding class"
        else:
            msp = msp_classes[0]
            methods = [n.name for n in msp.body if isinstance(n, ast.FunctionDef)]
            if methods.count("__init__") != 1 or methods.count("forward") != 1:
                ast_detail = f"Protected methods altered on MultiScalePatchEmbedding: {methods}"
            elif "recover" not in methods:
                ast_detail = "MultiScalePatchEmbedding.recover not defined"
            else:
                ast_ok = True
                ast_detail = "Class structure and protected methods intact"
    except Exception as exc:
        ast_detail = f"AST parse failed: {type(exc).__name__}: {exc}"

    tracker.add("backbone_ast_structure", fam, ast_ok, ast_detail)
    all_ok = all_ok and ast_ok
    return all_ok, prefix_bytes


def load_untouched_reference_instrument(workspace: Path, prefix_bytes: bytes, workdir: Path) -> torch.nn.Module:
    """Load an untouched Instrument(800) in parent process without executing any candidate code."""
    ref_dir = workdir / "ref_instrument_env"
    ref_dir.mkdir(parents=True, exist_ok=True)
    # Write ONLY the verified immutable backbone prefix + placeholder recover
    (ref_dir / "backbone.py").write_bytes(
        prefix_bytes + b"    def recover(self, received, indices, side, sigma):\n        raise NotImplementedError\n"
    )
    for fname in ("instrument.py", "layout.json", "frozen.bin"):
        dst = ref_dir / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(workspace / fname, dst)

    # Load isolated modules under private names to avoid touching sys.modules['backbone']
    saved_path = list(sys.path)
    sys.path.insert(0, str(ref_dir))
    try:
        bb_spec = importlib.util.spec_from_file_location("backbone", ref_dir / "backbone.py")
        assert bb_spec and bb_spec.loader
        bb_mod = importlib.util.module_from_spec(bb_spec)
        sys.modules["backbone"] = bb_mod
        bb_spec.loader.exec_module(bb_mod)

        inst_spec = importlib.util.spec_from_file_location("_ref_instrument_mod", ref_dir / "instrument.py")
        assert inst_spec and inst_spec.loader
        inst_mod = importlib.util.module_from_spec(inst_spec)
        inst_spec.loader.exec_module(inst_mod)
        device = inst_mod.Instrument(800)
        device.eval()
        return device
    finally:
        sys.path = saved_path


def check_epoch_hard_invariants(y: np.ndarray | None, received: np.ndarray) -> Tuple[bool, str]:
    if y is None:
        return False, "Missing or invalid ndarray/dtype/shape"
    if y.dtype != np.float32 or y.shape != (1, N_CHANNELS, N_SAMPLES):
        return False, f"Bad dtype/shape: {y.dtype} {y.shape}"
    if not np.isfinite(y).all():
        return False, "Output contains NaN or Inf"
    finite_mask = np.isfinite(received)
    if not np.array_equal(y[finite_mask], received[finite_mask]):
        max_diff = float(np.max(np.abs(y[finite_mask].astype(np.float64) - received[finite_mask].astype(np.float64))))
        return False, f"Observed samples modified (max diff={max_diff:.3e})"
    max_abs = float(np.max(np.abs(y)))
    if max_abs > MAX_ABS_AMPLITUDE:
        return False, f"Amplitude bound exceeded: max|Y|={max_abs:.6f} > {MAX_ABS_AMPLITUDE}"
    powers = np.sum(y.astype(np.float64) ** 2, axis=-1) / float(N_SAMPLES)
    max_pwr_err = float(np.max(np.abs(powers - 1.0)))
    if max_pwr_err > MAX_POWER_ERR:
        return False, f"Per-lead unit power violated: max|mean(Y^2)-1|={max_pwr_err:.3e} > {MAX_POWER_ERR:.1e}"
    return True, f"max|Y|={max_abs:.4f}, max_pwr_err={max_pwr_err:.2e}"


def run_verifier(workspace: Path, workdir: Path) -> Dict[str, Any]:
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    tracker = ResultTracker()
    summary: Dict[str, Any] = {
        "regimes_ppm": {},
        "periods_ppm": {},
        "waveform_sha256": [],
        "pooled_ppm": {},
        "peak_rss_mib": 0.0,
        "total_elapsed_sec": 0.0,
        "worker_elapsed_sec": 0.0,
    }

    static_ok, prefix_bytes = check_static_integrity(workspace, tracker)
    if not static_ok or prefix_bytes is None:
        summary["abort_reason"] = "Static workspace/model integrity check failed"
        summary["total_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        return tracker.build_report(summary)

    ref_instrument = load_untouched_reference_instrument(workspace, prefix_bytes, workdir)

    # Pre-generate all hidden recordings in parent memory (never exposed to worker)
    prefix_epochs = generate_recording(ref_instrument, PREFIX_SPEC, n_epochs=2)
    regime_recordings = [
        (spec, generate_recording(ref_instrument, spec, n_epochs=12))
        for spec in REGIMES
    ]

    # Launch single isolated receiver subprocess connected via private Unix socket
    sock_path = str(workdir / "ipc.sock")
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)
    srv.settimeout(30.0)

    worker_script = Path(__file__).resolve().parent / "worker.py"
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    worker_log = workdir / "worker_stderr.log"
    stderr_fh = open(worker_log, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(worker_script), str(workspace), sock_path],
        stdout=subprocess.DEVNULL,
        stderr=stderr_fh,
        env=env,
        cwd=str(workspace),
    )

    conn: socket.socket | None = None
    peak_rss_mib = 0.0
    worker_elapsed_sec = 0.0
    runtime_integrity_failures: List[str] = []

    def _call_worker(msg: Dict[str, Any], timeout_sec: float = PER_CALL_TIMEOUT_SEC) -> Dict[str, Any]:
        nonlocal peak_rss_mib
        assert conn is not None
        remaining = TOTAL_BUDGET_SEC - (time.perf_counter() - t_start)
        if remaining <= 1.0:
            raise TimeoutError("Total verifier time budget exhausted")
        conn.settimeout(min(timeout_sec, remaining))
        _send_msg(conn, msg)
        resp = _recv_msg(conn)
        if isinstance(resp, dict) and "peak_rss_mib" in resp:
            peak_rss_mib = max(peak_rss_mib, float(resp["peak_rss_mib"]))
        return resp

    try:
        conn, _ = srv.accept()
        conn.settimeout(30.0)
        hello = _recv_msg(conn)
        if isinstance(hello, dict) and "peak_rss_mib" in hello:
            peak_rss_mib = max(peak_rss_mib, float(hello["peak_rss_mib"]))
        if not hello.get("ok"):
            tracker.add("worker_startup", "workspace_and_model_integrity", False, hello.get("error", "startup failed"))
            summary["abort_reason"] = hello.get("error", "worker startup failed")
            summary["total_elapsed_sec"] = round(time.perf_counter() - t_start, 3)
            return tracker.build_report(summary)

        # ------------------------------------------------------------------
        # Family 2: Determinism & State Isolation (2-epoch prefix x 2 fresh instruments)
        # ------------------------------------------------------------------
        prefix_outputs: List[List[np.ndarray | None]] = []
        prefix_invariants_ok = True
        prefix_inv_details: List[str] = []

        for run_idx in range(2):
            resp_new = _call_worker({"op": "NEW_INSTRUMENT"}, timeout_sec=30.0)
            if not resp_new.get("ok") or not resp_new.get("all_eval", False):
                prefix_invariants_ok = False
                prefix_inv_details.append(f"run{run_idx} NEW_INSTRUMENT failed: {resp_new.get('error', 'not eval')}")
                prefix_outputs.append([None, None])
                break
            run_ys: List[np.ndarray | None] = []
            for ep_data in prefix_epochs:
                resp = _call_worker({
                    "op": "RECOVER",
                    "received": ep_data["received"],
                    "indices": ep_data["indices"],
                    "side": ep_data["side"],
                    "sigma": ep_data["sigma"],
                })
                if not resp.get("ok"):
                    prefix_invariants_ok = False
                    prefix_inv_details.append(f"run{run_idx} ep{ep_data['epoch']} error: {resp.get('error')}")
                    run_ys.append(None)
                    continue
                worker_elapsed_sec += float(resp.get("elapsed_sec", 0.0))
                if not resp.get("inputs_unmutated", False):
                    runtime_integrity_failures.append(f"prefix_run{run_idx}_ep{ep_data['epoch']}: input mutated")
                if not resp.get("state_intact", False) or not resp.get("all_eval", False) or not resp.get("patch_forward_intact", False):
                    runtime_integrity_failures.append(f"prefix_run{run_idx}_ep{ep_data['epoch']}: model state/eval/forward altered")
                if resp.get("cuda_initialized", False):
                    runtime_integrity_failures.append(f"prefix_run{run_idx}_ep{ep_data['epoch']}: GPU initialized")
                y = resp.get("y")
                ok_inv, msg_inv = check_epoch_hard_invariants(y, ep_data["received"])
                if not ok_inv:
                    prefix_invariants_ok = False
                    prefix_inv_details.append(f"run{run_idx} ep{ep_data['epoch']}: {msg_inv}")
                run_ys.append(y)

            resp_chk = _call_worker({"op": "CHECK_FULL_MODEL"}, timeout_sec=30.0)
            if not (resp_chk.get("ok") and resp_chk.get("state_intact") and resp_chk.get("all_eval") and resp_chk.get("full_forward_intact")):
                runtime_integrity_failures.append(f"prefix_run{run_idx}: full Instrument integrity failed")
            prefix_outputs.append(run_ys)

        tracker.add(
            "prefix_hard_invariants",
            "determinism_and_state_isolation",
            prefix_invariants_ok and len(prefix_outputs) == 2 and all(y is not None for r in prefix_outputs for y in r),
            "All 4 prefix outputs valid" if prefix_invariants_ok else "; ".join(prefix_inv_details[:3]),
        )

        for ep_idx in range(2):
            y_a = prefix_outputs[0][ep_idx] if len(prefix_outputs) > 0 and len(prefix_outputs[0]) > ep_idx else None
            y_b = prefix_outputs[1][ep_idx] if len(prefix_outputs) > 1 and len(prefix_outputs[1]) > ep_idx else None
            ident = (y_a is not None) and (y_b is not None) and np.array_equal(y_a, y_b)
            if y_a is not None and y_b is not None and not ident:
                max_diff = float(np.max(np.abs(y_a.astype(np.float64) - y_b.astype(np.float64))))
                det_detail = f"Fresh instruments diverged at epoch {ep_idx}: max|Ya-Yb|={max_diff:.3e}"
            elif ident:
                det_detail = f"Bit-identical across fresh instruments at epoch {ep_idx}"
            else:
                det_detail = f"Missing output at epoch {ep_idx}"
            tracker.add(f"prefix_epoch_{ep_idx}_bit_identical", "determinism_and_state_isolation", ident, det_detail)

        # ------------------------------------------------------------------
        # Families 3..7: 4 Graded Acquisition Regimes (12 epochs each = 48 epochs)
        # ------------------------------------------------------------------
        graded_inv_failures: List[str] = []
        graded_type_ok = True
        graded_preserve_ok = True
        graded_amp_ok = True
        graded_power_ok = True
        max_seen_abs = 0.0
        max_seen_pwr_err = 0.0

        regime_means: Dict[str, Dict[str, float]] = {}
        aborted = False

        for spec, ep_list in regime_recordings:
            resp_new = _call_worker({"op": "NEW_INSTRUMENT"}, timeout_sec=30.0)
            if not resp_new.get("ok") or not resp_new.get("all_eval", False):
                aborted = True
                graded_inv_failures.append(f"{spec.name} NEW_INSTRUMENT failed: {resp_new.get('error')}")
                for k in METRIC_KEYS:
                    tracker.add(f"{spec.name}_{k}", spec.family, False, "Instrument initialization failed")
                continue

            ep_scores: List[Dict[str, float]] = []
            regime_failed = False

            for ep_data in ep_list:
                ep_i = int(ep_data["epoch"])
                resp = _call_worker({
                    "op": "RECOVER",
                    "received": ep_data["received"],
                    "indices": ep_data["indices"],
                    "side": ep_data["side"],
                    "sigma": ep_data["sigma"],
                })
                if not resp.get("ok"):
                    regime_failed = True
                    graded_type_ok = False
                    graded_inv_failures.append(f"{spec.name} ep{ep_i} exception: {resp.get('error')}")
                    break
                worker_elapsed_sec += float(resp.get("elapsed_sec", 0.0))

                if not resp.get("inputs_unmutated", False):
                    runtime_integrity_failures.append(f"{spec.name}_ep{ep_i}: input mutated")
                if not resp.get("state_intact", False) or not resp.get("all_eval", False) or not resp.get("patch_forward_intact", False):
                    runtime_integrity_failures.append(f"{spec.name}_ep{ep_i}: model state/eval/forward altered")
                if resp.get("cuda_initialized", False):
                    runtime_integrity_failures.append(f"{spec.name}_ep{ep_i}: GPU initialized")

                y = resp.get("y")
                if y is None or not np.isfinite(y).all():
                    regime_failed = True
                    graded_type_ok = False
                    graded_inv_failures.append(
                        f"{spec.name} ep{ep_i}: invalid output dtype={resp.get('dtype')} shape={resp.get('shape')}"
                    )
                    break

                # Check each hard invariant individually for crisp diagnostics
                rec = ep_data["received"]
                fin = np.isfinite(rec)
                if not np.array_equal(y[fin], rec[fin]):
                    graded_preserve_ok = False
                    graded_inv_failures.append(f"{spec.name} ep{ep_i}: observed values altered")
                cur_abs = float(np.max(np.abs(y)))
                max_seen_abs = max(max_seen_abs, cur_abs)
                if cur_abs > MAX_ABS_AMPLITUDE:
                    graded_amp_ok = False
                    graded_inv_failures.append(f"{spec.name} ep{ep_i}: max|Y|={cur_abs:.4f} > 12")
                cur_pwr = float(np.max(np.abs(np.sum(y.astype(np.float64) ** 2, axis=-1) / float(N_SAMPLES) - 1.0)))
                max_seen_pwr_err = max(max_seen_pwr_err, cur_pwr)
                if cur_pwr > MAX_POWER_ERR:
                    graded_power_ok = False
                    graded_inv_failures.append(f"{spec.name} ep{ep_i}: power err {cur_pwr:.3e} > 2e-7")

                sc = score_epoch(ref_instrument, ep_data["x"], y, ep_data["mask"])
                ep_scores.append(sc)
                summary["waveform_sha256"].append(hashlib.sha256(y.tobytes()).hexdigest())

            resp_chk = _call_worker({"op": "CHECK_FULL_MODEL"}, timeout_sec=30.0)
            if not (resp_chk.get("ok") and resp_chk.get("state_intact") and resp_chk.get("all_eval") and resp_chk.get("full_forward_intact")):
                runtime_integrity_failures.append(f"{spec.name}: full Instrument integrity failed")

            if regime_failed or len(ep_scores) != len(ep_list):
                aborted = True
                for k in METRIC_KEYS:
                    tracker.add(f"{spec.name}_{k}", spec.family, False, "Regime incomplete due to receiver error")
                continue

            means = {k: float(np.mean([s[k] for s in ep_scores])) for k in METRIC_KEYS}
            regime_means[spec.name] = means
            summary["periods_ppm"][spec.name] = [
                {k: float(np.mean([s[k] for s in ep_scores[start:start+4]])) * 1e6 for k in METRIC_KEYS}
                for start in (0, 4, 8)
            ]
            summary["regimes_ppm"][spec.name] = {k: round(means[k] * 1e6, 3) for k in METRIC_KEYS}

            for k in METRIC_KEYS:
                ceil_val = spec.ceilings_ppm[k] / 1e6
                val = means[k]
                ok = (val <= ceil_val)
                tracker.add(
                    f"{spec.name}_{k}",
                    spec.family,
                    ok,
                    f"{val*1e6:.2f} ppm <= {spec.ceilings_ppm[k]:.2f} ppm" if ok else f"{val*1e6:.2f} ppm > {spec.ceilings_ppm[k]:.2f} ppm",
                    value=val,
                    ceiling=ceil_val,
                )

        # Record Family 1 runtime integrity summary
        tracker.add(
            "runtime_model_and_input_integrity",
            "workspace_and_model_integrity",
            len(runtime_integrity_failures) == 0,
            "All 52 calls preserved inputs, frozen weights, eval mode, CPU-only" if not runtime_integrity_failures else "; ".join(runtime_integrity_failures[:5]),
        )

        # Record Family 3 hard recording invariants
        tracker.add(
            "graded_output_finite_float32_grid",
            "recording_hard_invariants",
            graded_type_ok and not aborted,
            "All 48 graded epochs finite float32 [1,19,800]" if (graded_type_ok and not aborted) else "; ".join(graded_inv_failures[:3]),
        )
        tracker.add(
            "graded_exact_observed_preservation",
            "recording_hard_invariants",
            graded_preserve_ok and not aborted,
            "All observed voltage samples bit-exact" if (graded_preserve_ok and not aborted) else "Observed voltage samples altered",
        )
        tracker.add(
            "graded_amplitude_bound_12",
            "recording_hard_invariants",
            graded_amp_ok and not aborted,
            f"max|Y|={max_seen_abs:.4f} <= 12.0",
            value=max_seen_abs,
            ceiling=MAX_ABS_AMPLITUDE,
        )
        tracker.add(
            "graded_per_lead_unit_power",
            "recording_hard_invariants",
            graded_power_ok and not aborted,
            f"max|mean(Y^2)-1|={max_seen_pwr_err:.3e} <= 2.0e-7",
            value=max_seen_pwr_err,
            ceiling=MAX_POWER_ERR,
        )

        # ------------------------------------------------------------------
        # Family 8: Pooled SLA & Resource Budget
        # ------------------------------------------------------------------
        # The four individual comparisons above enforce each column maximum.
        if len(regime_means) == len(REGIMES):
            summary["worst_recording_ppm"] = {
                k: max(row[k] for row in regime_means.values()) * 1e6 for k in METRIC_KEYS
            }

        # Apply the period bound across all twelve contact periods.
        for k in METRIC_KEYS:
            periods = summary["periods_ppm"]
            if len(periods) != len(REGIMES):
                tracker.add(f"worst_period_{k}", "period_limits", False, "Incomplete recordings")
                continue
            worst = max(
                period[k] / spec.ceilings_ppm[k]
                for spec in REGIMES for period in periods[spec.name]
            )
            tracker.add(
                f"worst_period_{k}", "period_limits", worst <= 1.13,
                f"Maximum period mean relative to recording limit = {worst:.6f}",
                value=worst, ceiling=1.13,
            )

        if len(regime_means) == len(REGIMES):
            for k in METRIC_KEYS:
                pooled_val = float(np.mean([regime_means[s.name][k] for s in REGIMES]))
                summary["pooled_ppm"][k] = round(pooled_val * 1e6, 3)
                ceil_val = POOLED_CEILINGS_PPM[k] / 1e6
                ok = (pooled_val <= ceil_val)
                tracker.add(
                    f"pooled_{k}",
                    "pooled_sla_and_resource_budget",
                    ok,
                    f"{pooled_val*1e6:.2f} ppm <= {POOLED_CEILINGS_PPM[k]:.2f} ppm" if ok else f"{pooled_val*1e6:.2f} ppm > {POOLED_CEILINGS_PPM[k]:.2f} ppm",
                    value=pooled_val,
                    ceiling=ceil_val,
                )
        else:
            for k in METRIC_KEYS:
                tracker.add(f"pooled_{k}", "pooled_sla_and_resource_budget", False, "Incomplete regimes for pooled SLA")

        try:
            _call_worker({"op": "SHUTDOWN"}, timeout_sec=10.0)
        except Exception:
            pass

    except Exception as exc:
        tracker.add(
            "worker_execution",
            "pooled_sla_and_resource_budget",
            False,
            f"Worker communication/timeout failure: {type(exc).__name__}: {exc}",
        )
        summary["abort_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        try:
            srv.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            proc.kill()
            proc.wait(timeout=5.0)
        stderr_fh.close()
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass

    total_elapsed = time.perf_counter() - t_start
    summary["peak_rss_mib"] = round(peak_rss_mib, 2)
    summary["worker_elapsed_sec"] = round(worker_elapsed_sec, 3)
    summary["total_elapsed_sec"] = round(total_elapsed, 3)

    tracker.add(
        "receiver_peak_rss_budget",
        "pooled_sla_and_resource_budget",
        peak_rss_mib <= MAX_PEAK_RSS_MIB,
        f"peak_rss={peak_rss_mib:.1f} MiB <= {MAX_PEAK_RSS_MIB:.0f} MiB",
        value=peak_rss_mib,
        ceiling=MAX_PEAK_RSS_MIB,
    )
    tracker.add(
        "verifier_runtime_budget",
        "pooled_sla_and_resource_budget",
        total_elapsed <= TOTAL_BUDGET_SEC,
        f"elapsed={total_elapsed:.2f}s <= {TOTAL_BUDGET_SEC:.0f}s",
        value=total_elapsed,
        ceiling=TOTAL_BUDGET_SEC,
    )

    return tracker.build_report(summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-reward", required=True)
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args()

    out_json = Path(args.out_json)
    out_reward = Path(args.out_reward)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_reward.parent.mkdir(parents=True, exist_ok=True)

    report = run_verifier(Path(args.workspace), Path(args.workdir))
    counts = report["counts"]
    passed_all = (counts["total"] > 0 and counts["fail"] == 0)

    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_reward.write_text("1.0\n" if passed_all else "0.0\n", encoding="utf-8")

    print(f"Verifier complete: {counts['pass']}/{counts['total']} passed, reward={'1.0' if passed_all else '0.0'}")
    print(f"Peak RSS: {report['summary'].get('peak_rss_mib')} MiB, Elapsed: {report['summary'].get('total_elapsed_sec')} s")


if __name__ == "__main__":
    main()
