"""Independent hidden grader for streaming 12-lead cardiac reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import select
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Enforce single-threaded execution per CONTRACT.md
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim  # noqa: E402

# Immutable reference file SHA-256 digests (from public environment)
EXPECTED_IMMUTABLE_SHA256 = {
    "/workspace/network/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "/workspace/network/backbone.py": "ea17d5fabfae61cdf44b169cba4eb6d690827b5782e25ee5f91978cc3be27de6",
    "/workspace/network/receiver.npy": "2e3130e0bcda473a4b2f4c978454f788be0ecebec1289bfc58a3f3c9bfa05ae0",
}
EXPECTED_MODEL_PREFIX35_SHA256 = "f09ce13334241542d3cc7443290fe024c9368911ca471d49615bf3a6a8d3bf73"

# Exact 66 inclusive float64 ceilings from CONTRACT.md (in uV)
AXES = ("Wave", "Excursion", "ActiveST", "QuietST", "Late", "Outage")
CEILINGS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "I + V2":   (18.28, 35.57, 43.70, 24.75, 21.93, 29.45),
    "II + V2":  (16.77, 35.19, 38.93, 22.12, 19.29, 28.23),
    "I + II":   (18.15, 36.66, 41.55, 25.87, 21.16, 28.76),
    "V2 + V5":  (17.08, 36.02, 40.24, 22.93, 19.92, 27.84),
    "Rotation": (17.10, 35.27, 40.63, 23.71, 19.95, 28.24),
    "Motion":   (17.86, 36.31, 41.38, 24.40, 20.93, 29.04),
    "Loss":     (17.76, 36.00, 41.80, 23.63, 21.06, 28.87),
    "Gradual":  (17.04, 35.67, 41.16, 24.45, 20.07, 27.05),
    "Moderate": (17.55, 35.71, 40.71, 23.89, 20.62, 28.62),
    "Brisk":    (18.12, 36.20, 40.75, 24.05, 21.25, 30.49),
    "Pooled":   (17.57, 35.86, 41.27, 23.92, 20.65, 28.72),
}

MAX_AMP_MV = 4.0
MAX_LIMB_ERR_MV = 1e-5
MAX_TOTAL_RSS_MIB = 3072.0
MAX_RUNTIME_SEC = 1170.0

OP_INIT_STATE = 1
OP_NEW_REC = 2
OP_BEAT = 3
OP_STATS = 4
ST_OK = 0


class WorkerError(RuntimeError):
    pass


class WorkerTimeout(RuntimeError):
    pass


class IsolatedWorker:
    """Manages the isolated Python candidate worker subprocess over binary pipes."""

    def __init__(self, deadline_mono: float) -> None:
        self.deadline_mono = deadline_mono
        worker_script = str(Path(__file__).resolve().parent / "worker.py")
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-I", worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        self.worker_rss_kib = 0
        self.stdout_dirty = False

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            rem = self.deadline_mono - time.monotonic()
            if rem <= 0:
                raise WorkerTimeout("Grading time budget (1170s) exceeded waiting for worker")
            rlist, _, _ = select.select([fd], [], [], min(rem, 5.0))
            if not rlist:
                if self.proc.poll() is not None:
                    err_tail = self._drain_stderr()
                    raise WorkerError(f"Worker exited prematurely (rc={self.proc.returncode}): {err_tail}")
                continue
            chunk = os.read(fd, n - got)
            if not chunk:
                err_tail = self._drain_stderr()
                raise WorkerError(f"Worker closed stdout unexpectedly (rc={self.proc.poll()}): {err_tail}")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        return bytes(buf)

    def _drain_stderr(self) -> str:
        if self.proc.stderr is None:
            return ""
        try:
            fd = self.proc.stderr.fileno()
            rlist, _, _ = select.select([fd], [], [], 0.05)
            if rlist:
                data = os.read(fd, 2048)
                return data.decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        return ""

    def _recv_reply(self) -> bytes:
        hdr = self._read_exact(5)
        status, length = struct.unpack("<BI", hdr)
        payload = self._read_exact(length) if length > 0 else b""
        if status != ST_OK:
            msg = payload.decode("utf-8", errors="replace")
            raise WorkerError(msg)
        return payload

    def init_state(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        assert self.proc.stdin is not None
        w_bytes = np.ascontiguousarray(weight.detach().cpu().numpy(), dtype=np.float32).tobytes()
        b_bytes = np.ascontiguousarray(bias.detach().cpu().numpy(), dtype=np.float32).tobytes()
        self.proc.stdin.write(bytes([OP_INIT_STATE]) + w_bytes + b_bytes)
        self._recv_reply()

    def new_recording(self, ids: np.ndarray, calibration: np.ndarray, zero_readout: bool = False) -> None:
        assert self.proc.stdin is not None
        ids_bytes = np.ascontiguousarray(ids, dtype=np.int64).tobytes()
        cal_bytes = np.ascontiguousarray(calibration, dtype=np.float64).tobytes()
        self.proc.stdin.write(
            bytes([OP_NEW_REC, 1 if zero_readout else 0]) + ids_bytes + cal_bytes
        )
        self._recv_reply()

    def step_beat(self, tokens: np.ndarray, lost: np.ndarray, check_immut: bool = True) -> np.ndarray:
        assert self.proc.stdin is not None
        tok_bytes = np.ascontiguousarray(tokens, dtype=np.float32).tobytes()
        lost_bytes = np.ascontiguousarray(lost, dtype=np.bool_).tobytes()
        self.proc.stdin.write(
            bytes([OP_BEAT, 1 if check_immut else 0]) + tok_bytes + lost_bytes
        )
        payload = self._recv_reply()
        if len(payload) != 12 * 200 * 8:
            raise WorkerError(f"Unexpected payload size {len(payload)}")
        return np.frombuffer(payload, dtype=np.float64).reshape(12, 200).copy()

    def close_and_stats(self) -> Tuple[int, bool]:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(bytes([OP_STATS]))
                payload = self._recv_reply()
                rss_kib, dirty = struct.unpack("<QB", payload)
                self.worker_rss_kib = int(rss_kib)
                self.stdout_dirty = bool(dirty)
            except Exception:
                pass
        self.terminate()
        return self.worker_rss_kib, self.stdout_dirty

    def terminate(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_integrity() -> Tuple[bool, List[Dict[str, Any]]]:
    cases: List[Dict[str, Any]] = []
    all_ok = True
    for path, exp_hash in EXPECTED_IMMUTABLE_SHA256.items():
        if not os.path.isfile(path):
            cases.append({"family": "integrity_and_immutability", "name": f"immutable:{Path(path).name}", "passed": False, "detail": "missing file"})
            all_ok = False
            continue
        got = _sha256_file(path)
        ok = (got == exp_hash)
        all_ok = all_ok and ok
        cases.append({
            "family": "integrity_and_immutability",
            "name": f"immutable:{Path(path).name}",
            "passed": ok,
            "detail": "ok" if ok else f"hash mismatch: got {got}, expected {exp_hash}",
        })

    model_path = "/workspace/network/model.py"
    if not os.path.isfile(model_path):
        cases.append({"family": "integrity_and_immutability", "name": "model_prefix_35_lines", "passed": False, "detail": "missing network/model.py"})
        all_ok = False
    else:
        with open(model_path, "rb") as f:
            lines = f.readlines()
        if len(lines) < 35:
            ok = False
            detail = f"model.py has only {len(lines)} lines (< 35)"
        else:
            prefix_hash = hashlib.sha256(b"".join(lines[:35])).hexdigest()
            ok = (prefix_hash == EXPECTED_MODEL_PREFIX35_SHA256)
            detail = "ok" if ok else f"first 35 lines modified (sha256={prefix_hash})"
        all_ok = all_ok and ok
        cases.append({
            "family": "integrity_and_immutability",
            "name": "model_prefix_35_lines",
            "passed": ok,
            "detail": detail,
        })
    return all_ok, cases


def _encode_recording(rx: torch.nn.Module, encode_fn: Any, rec: sim.RecordingData) -> np.ndarray:
    """Encode all 32 beats of a recording inside the grader (never exposed raw to worker)."""
    with torch.no_grad():
        sig_t = torch.from_numpy(rec.signals_erased)  # [32, 3, 200] float32
        ids_t = torch.from_numpy(rec.ids)             # [3] int64
        lost_t = torch.from_numpy(rec.lost)           # [32, 3, 8] bool
        tok = encode_fn(rx, sig_t, ids_t, lost_t)     # [32, 3, 8, 48] float32
    return tok.cpu().numpy()


def _write_outputs(
    cases: List[Dict[str, Any]],
    metrics_table: Dict[str, Dict[str, float]],
    margins_table: Dict[str, Dict[str, float]],
    resources_info: Dict[str, Any],
    overall_pass: bool,
) -> None:
    out_dir = Path("/logs/verifier")
    out_dir.mkdir(parents=True, exist_ok=True)

    families: Dict[str, Dict[str, int]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    final_pass = bool(overall_pass and failed == 0 and total > 0)

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "resources": resources_info,
        "metrics_uV": metrics_table,
        "headroom_pct": margins_table,
        "cases": cases,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text("1.0\n" if final_pass else "0.0\n", encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + MAX_RUNTIME_SEC
    cases: List[Dict[str, Any]] = []
    metrics_table: Dict[str, Dict[str, float]] = {}
    margins_table: Dict[str, Dict[str, float]] = {}
    resources_info: Dict[str, Any] = {}

    # Family 1: Integrity & Immutability
    integrity_ok, int_cases = _check_integrity()
    cases.extend(int_cases)
    if not integrity_ok:
        resources_info = {"elapsed_sec": round(time.monotonic() - t_start, 3), "aborted_stage": "integrity"}
        _write_outputs(cases, metrics_table, margins_table, resources_info, overall_pass=False)
        return 0

    # Load verified frozen receiver inside grader process
    sys.path.insert(0, "/workspace")
    try:
        from network.backbone import encode as encode_fn, load_receiver
        rx, state = load_receiver()
        rx.eval()
    except Exception as exc:
        cases.append({
            "family": "integrity_and_immutability",
            "name": "load_frozen_receiver",
            "passed": False,
            "detail": f"Failed to load frozen receiver: {exc!r}",
        })
        resources_info = {"elapsed_sec": round(time.monotonic() - t_start, 3), "aborted_stage": "receiver_load"}
        _write_outputs(cases, metrics_table, margins_table, resources_info, overall_pass=False)
        return 0

    worker = IsolatedWorker(deadline)
    overall_ok = True
    try:
        worker.init_state(state["weight"], state["bias"])
        cases.append({
            "family": "integrity_and_immutability",
            "name": "worker_init_and_strict_subclass",
            "passed": True,
            "detail": "ok",
        })

        # Family 2: Interface & Zero-Calibration Checks (multiple ID permutations)
        zero_cal = np.zeros((2, 9, 13, 200), dtype=np.float64)
        zero_lost = np.zeros((1, 3, 8), dtype=np.bool_)
        zero_sig = torch.zeros((1, 3, 200), dtype=torch.float32)
        zero_ok = True
        zero_detail = "ok"
        for z_ids in ([1, 7, 12], [12, 7, 0], [10, 12, 7]):
            ids_arr = np.array(z_ids, dtype=np.int64)
            with torch.no_grad():
                z_tok = encode_fn(rx, zero_sig, torch.from_numpy(ids_arr), torch.from_numpy(zero_lost)).cpu().numpy()
            worker.new_recording(ids_arr, zero_cal, zero_readout=False)
            out_z = worker.step_beat(z_tok, zero_lost, check_immut=True)
            if out_z.shape != (12, 200) or not np.isfinite(out_z).all():
                zero_ok = False
                zero_detail = f"invalid zero-cal output for ids={z_ids}"
                break
        cases.append({
            "family": "interface_and_zero_calibration",
            "name": "zero_calibration_interface_and_immutability",
            "passed": zero_ok,
            "detail": zero_detail,
        })
        overall_ok = overall_ok and zero_ok

        # Family 3: Causality, Determinism (Prefix Replay), Recording Isolation & Two Interventions
        probe_specs = [
            ("I + V2", (0, 7), "Rotation", "Moderate", 900001),
            ("II + V2", (1, 7), "Motion", "Brisk", 900002),
            ("I + II", (0, 1), "Loss", "Gradual", 900003),
            ("V2 + V5", (7, 10), "Rotation", "Brisk", 900004),
        ]
        probe_recs = [
            sim.generate_recording(10000 + i, lp, ids_p, c, a, s)
            for i, (lp, ids_p, c, a, s) in enumerate(probe_specs)
        ]
        probe_toks = [_encode_recording(rx, encode_fn, r) for r in probe_recs]

        def _run_prefix(rec: sim.RecordingData, toks: np.ndarray, n_beats: int = 4, zero_tokens: bool = False, zero_readout: bool = False) -> np.ndarray:
            worker.new_recording(rec.ids, rec.calibration, zero_readout=zero_readout)
            outs = np.empty((n_beats, 12, 200), dtype=np.float64)
            for b in range(n_beats):
                tk = np.zeros((1, 3, 8, 48), dtype=np.float32) if zero_tokens else toks[b : b + 1]
                lo = rec.lost[b : b + 1]
                outs[b] = worker.step_beat(tk, lo, check_immut=True)
            return outs

        # 3a. Prefix replay exact bit-for-bit determinism across all 4 lead pairs
        replay_ok = True
        replay_detail = "ok"
        normal_prefixes = []
        for idx, (rec, toks) in enumerate(zip(probe_recs, probe_toks)):
            p1 = _run_prefix(rec, toks, n_beats=4)
            p2 = _run_prefix(rec, toks, n_beats=4)
            normal_prefixes.append(p1)
            if not np.array_equal(p1, p2):
                replay_ok = False
                max_diff = float(np.max(np.abs(p1 - p2)))
                replay_detail = f"prefix replay mismatch on {rec.lead_pair_name}: max_diff={max_diff:.3e}"
                break
        cases.append({
            "family": "causality_determinism_and_interventions",
            "name": "prefix_replay_exact_determinism",
            "passed": replay_ok,
            "detail": replay_detail,
        })
        overall_ok = overall_ok and replay_ok

        # 3b. Cross-recording state isolation (run full distractor recording, then replay probe 0)
        _ = _run_prefix(probe_recs[1], probe_toks[1], n_beats=32)
        p0_after = _run_prefix(probe_recs[0], probe_toks[0], n_beats=4)
        iso_ok = bool(np.array_equal(normal_prefixes[0], p0_after))
        iso_detail = "ok" if iso_ok else f"cross-recording state leak: max_diff={float(np.max(np.abs(normal_prefixes[0] - p0_after))):.3e}"
        cases.append({
            "family": "causality_determinism_and_interventions",
            "name": "cross_recording_isolation",
            "passed": iso_ok,
            "detail": iso_detail,
        })
        overall_ok = overall_ok and iso_ok

        # 3c. Intervention 1: Replace all tokens by zeros (fresh instance, same ids/lost/calibration)
        ztok_ok = True
        ztok_detail = "ok"
        for idx, (rec, toks) in enumerate(zip(probe_recs, probe_toks)):
            pz = _run_prefix(rec, toks, n_beats=4, zero_tokens=True, zero_readout=False)
            diff = float(np.max(np.abs(pz - normal_prefixes[idx])))
            if not (np.isfinite(pz).all() and diff > 0.0):
                ztok_ok = False
                ztok_detail = f"zero-tokens intervention identical or non-finite on {rec.lead_pair_name} (max_diff={diff})"
                break
        cases.append({
            "family": "causality_determinism_and_interventions",
            "name": "intervention_zero_tokens_sensitivity",
            "passed": ztok_ok,
            "detail": ztok_detail,
        })
        overall_ok = overall_ok and ztok_ok

        # 3d. Intervention 2: Zero both readout weight and bias (fresh instance, same tokens/ids/lost/calibration)
        zread_ok = True
        zread_detail = "ok"
        for idx, (rec, toks) in enumerate(zip(probe_recs, probe_toks)):
            pr = _run_prefix(rec, toks, n_beats=4, zero_tokens=False, zero_readout=True)
            diff = float(np.max(np.abs(pr - normal_prefixes[idx])))
            if not (np.isfinite(pr).all() and diff > 0.0):
                zread_ok = False
                zread_detail = f"zero-readout intervention identical or non-finite on {rec.lead_pair_name} (max_diff={diff})"
                break
        cases.append({
            "family": "causality_determinism_and_interventions",
            "name": "intervention_zero_readout_projection_dependence",
            "passed": zread_ok,
            "detail": zread_detail,
        })
        overall_ok = overall_ok and zread_ok

        # Full 4 x 3 x 3 x 32 = 1,152 recordings (36,864 committed beats) evaluation
        schedule = sim.build_population_schedule(master_seed=2026123101)
        group_sums: Dict[str, np.ndarray] = {k: np.zeros(6, dtype=np.float64) for k in CEILINGS if k != "Pooled"}
        group_counts: Dict[str, int] = {k: 0 for k in CEILINGS if k != "Pooled"}

        global_max_amp = 0.0
        global_max_limb_err = 0.0
        amp_violations = 0
        limb_violations = 0

        for rec_id, lp_name, lp_ids, c_name, a_name, seed in schedule:
            if time.monotonic() > deadline:
                raise WorkerTimeout("Grading time budget (1170s) exceeded during full evaluation")
            rec = sim.generate_recording(rec_id, lp_name, lp_ids, c_name, a_name, seed)
            toks = _encode_recording(rx, encode_fn, rec)

            worker.new_recording(rec.ids, rec.calibration, zero_readout=False)
            preds = np.empty((32, 12, 200), dtype=np.float64)
            for b in range(32):
                # Check input non-mutation on every beat
                preds[b] = worker.step_beat(toks[b : b + 1], rec.lost[b : b + 1], check_immut=True)

            rec_metrics, rec_max_amp, rec_max_limb = sim.score_recording(
                preds, rec.targets, rec.active_mask, rec.outage_mask
            )
            if rec_max_amp > global_max_amp:
                global_max_amp = rec_max_amp
            if rec_max_limb > global_max_limb_err:
                global_max_limb_err = rec_max_limb
            if rec_max_amp > MAX_AMP_MV:
                amp_violations += 1
            if rec_max_limb > MAX_LIMB_ERR_MV:
                limb_violations += 1

            group_sums[lp_name] += rec_metrics
            group_counts[lp_name] += 1
            group_sums[c_name] += rec_metrics
            group_counts[c_name] += 1
            group_sums[a_name] += rec_metrics
            group_counts[a_name] += 1

        # Family 4: Physical Invariants & Bounds across all 36,864 beats
        amp_ok = (global_max_amp <= MAX_AMP_MV and amp_violations == 0)
        limb_ok = (global_max_limb_err <= MAX_LIMB_ERR_MV and limb_violations == 0)
        cases.append({
            "family": "physical_invariants_and_bounds",
            "name": "amplitude_bounds_within_4mV_all_36864_beats",
            "passed": amp_ok,
            "detail": f"max_abs_mV={global_max_amp:.6f} (limit {MAX_AMP_MV}, violating_recs={amp_violations})",
        })
        cases.append({
            "family": "physical_invariants_and_bounds",
            "name": "einthoven_goldberger_limb_identities_all_36864_beats",
            "passed": limb_ok,
            "detail": f"max_err_mV={global_max_limb_err:.3e} (limit {MAX_LIMB_ERR_MV:.1e}, violating_recs={limb_violations})",
        })
        overall_ok = overall_ok and amp_ok and limb_ok

        # Compute all 11 marginal & pooled rows in float64 without rounding
        row_means: Dict[str, np.ndarray] = {}
        for row_name, s_vec in group_sums.items():
            row_means[row_name] = s_vec / float(group_counts[row_name])
        row_means["Pooled"] = 0.25 * (
            row_means["I + V2"] + row_means["II + V2"] + row_means["I + II"] + row_means["V2 + V5"]
        )

        # Families 5, 6, 7, 8: All 66 numerical limits
        row_family_map = {
            "I + V2": "lead_pair_regimes",
            "II + V2": "lead_pair_regimes",
            "I + II": "lead_pair_regimes",
            "V2 + V5": "lead_pair_regimes",
            "Rotation": "contact_condition_regimes",
            "Motion": "contact_condition_regimes",
            "Loss": "contact_condition_regimes",
            "Gradual": "activity_schedule_regimes",
            "Moderate": "activity_schedule_regimes",
            "Brisk": "activity_schedule_regimes",
            "Pooled": "pooled_overall_slas",
        }
        for row_name, limits in CEILINGS.items():
            vals = row_means[row_name]
            metrics_table[row_name] = {ax: float(vals[i]) for i, ax in enumerate(AXES)}
            margins_table[row_name] = {
                ax: float((limits[i] - vals[i]) / limits[i] * 100.0) for i, ax in enumerate(AXES)
            }
            fam = row_family_map[row_name]
            for i, ax in enumerate(AXES):
                val = float(vals[i])
                lim = float(limits[i])
                ok = bool(val <= lim)
                overall_ok = overall_ok and ok
                cases.append({
                    "family": fam,
                    "name": f"{row_name}:{ax}",
                    "passed": ok,
                    "detail": f"{val:.4f} <= {lim:.2f} uV (margin {(lim - val) / lim * 100.0:+.2f}%)",
                })

        # Family 9: Resource & Runtime Budget
        worker_rss_kib, stdout_dirty = worker.close_and_stats()
        parent_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        child_rss_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        effective_worker_rss_kib = max(worker_rss_kib, child_rss_kib)
        total_rss_mib = (parent_rss_kib + effective_worker_rss_kib) / 1024.0
        elapsed_sec = time.monotonic() - t_start

        rss_ok = bool(total_rss_mib <= MAX_TOTAL_RSS_MIB)
        time_ok = bool(elapsed_sec <= MAX_RUNTIME_SEC)
        stdout_ok = not stdout_dirty
        overall_ok = overall_ok and rss_ok and time_ok and stdout_ok

        resources_info = {
            "elapsed_sec": round(elapsed_sec, 3),
            "parent_peak_rss_mib": round(parent_rss_kib / 1024.0, 2),
            "worker_peak_rss_mib": round(effective_worker_rss_kib / 1024.0, 2),
            "total_peak_rss_mib": round(total_rss_mib, 2),
            "limit_rss_mib": MAX_TOTAL_RSS_MIB,
            "limit_sec": MAX_RUNTIME_SEC,
            "stdout_clean": stdout_ok,
        }
        cases.append({
            "family": "resource_and_runtime_budget",
            "name": "peak_rss_sum_within_3072_MiB",
            "passed": rss_ok,
            "detail": f"total={total_rss_mib:.2f} MiB (parent={parent_rss_kib/1024.0:.2f}, worker={effective_worker_rss_kib/1024.0:.2f}, limit={MAX_TOTAL_RSS_MIB:.0f})",
        })
        cases.append({
            "family": "resource_and_runtime_budget",
            "name": "runtime_within_1170_sec",
            "passed": time_ok,
            "detail": f"elapsed={elapsed_sec:.2f}s (limit={MAX_RUNTIME_SEC:.0f}s)",
        })
        cases.append({
            "family": "resource_and_runtime_budget",
            "name": "zero_stdout_pollution",
            "passed": stdout_ok,
            "detail": "ok" if stdout_ok else "candidate wrote to stdout",
        })

    except (WorkerError, WorkerTimeout) as exc:
        worker.terminate()
        elapsed_sec = time.monotonic() - t_start
        parent_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        child_rss_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        cases.append({
            "family": "interface_and_zero_calibration" if isinstance(exc, WorkerError) else "resource_and_runtime_budget",
            "name": "candidate_execution",
            "passed": False,
            "detail": str(exc),
        })
        resources_info = {
            "elapsed_sec": round(elapsed_sec, 3),
            "parent_peak_rss_mib": round(parent_rss_kib / 1024.0, 2),
            "worker_peak_rss_mib": round(child_rss_kib / 1024.0, 2),
            "total_peak_rss_mib": round((parent_rss_kib + child_rss_kib) / 1024.0, 2),
            "aborted_error": str(exc),
        }
        overall_ok = False
    except Exception as exc:
        worker.terminate()
        elapsed_sec = time.monotonic() - t_start
        cases.append({
            "family": "interface_and_zero_calibration",
            "name": "unexpected_grader_exception",
            "passed": False,
            "detail": repr(exc),
        })
        resources_info = {"elapsed_sec": round(elapsed_sec, 3), "aborted_error": repr(exc)}
        overall_ok = False

    _write_outputs(cases, metrics_table, margins_table, resources_info, overall_pass=overall_ok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
