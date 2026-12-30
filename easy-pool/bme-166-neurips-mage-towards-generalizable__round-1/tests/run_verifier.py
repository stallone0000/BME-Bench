"""Independent blind hidden verifier for streaming scalp EEG recovery."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import select
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from workload import (
    CHECK_PROFILE,
    MAX_PERIOD_RATIO,
    METRICS,
    PERIOD_PROFILES,
    POOLED_CEILINGS_PPM,
    REGIMES,
    RecordingStream,
    WORST_RECORDING_CEILINGS_PPM,
    score_epoch,
    validate_output_hard,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
WORKER_PATH = Path(__file__).resolve().parent / "worker.py"

# Pristine SHA-256 hashes of frozen environment artifacts & backbone prefix
EXPECTED_HASHES = {
    "instrument.py": "08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd",
    "layout.json": "091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12",
    "frozen.bin": "ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37",
}
BACKBONE_MARKER = b"    # Receiver extension\n"
BACKBONE_PREFIX_LEN = 34823
BACKBONE_PREFIX_SHA256 = "3ae08045869fd279c2cbfaf1232cda973c3ae019efb5b6a1999f867ae99105b0"

# Resource limits from contract
PER_CALL_TIMEOUT_SEC = 180.0
TOTAL_BUDGET_SEC = 560.0
PEAK_RSS_LIMIT_MIB = 3072.0

# Independent hidden seeds (distinct per check and per recording)
CHECK_SEED = 2026123001
RECORDING_SEEDS = (
    2026123011,
    2026123029,
    2026123047,
    2026123073,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_untouched_reference_instrument():
    """Instantiate an untouched Instrument(800) strictly from the verified pristine prefix only."""
    bb_bytes = (WORKSPACE / "backbone.py").read_bytes()
    prefix_src = bb_bytes[:BACKBONE_PREFIX_LEN].decode("utf-8")
    # Build isolated clean backbone module without executing anything below the marker
    clean_bb = types.ModuleType("_ref_clean_backbone")
    exec(compile(prefix_src, "<pristine_backbone_prefix>", "exec"), clean_bb.__dict__)

    # Load verified instrument.py against our clean_bb module
    orig_bb = sys.modules.get("backbone")
    sys.modules["backbone"] = clean_bb
    try:
        spec = importlib.util.spec_from_file_location("_ref_clean_instrument", str(WORKSPACE / "instrument.py"))
        clean_inst = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(clean_inst)
        ref_dev = clean_inst.Instrument(800)
    finally:
        if orig_bb is None:
            sys.modules.pop("backbone", None)
        else:
            sys.modules["backbone"] = orig_bb
    ref_dev.requires_grad_(False)
    ref_dev.eval()
    return ref_dev


class WorkerClient:
    """Persistent single receiver worker subprocess with strict per-call and total timeout enforcement."""

    def __init__(self, start_time: float):
        self.start_time = start_time
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        os.set_inheritable(self.p2c_r, True)
        os.set_inheritable(self.c2p_w, True)
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "VERIFIER_CMD_FD": str(self.p2c_r),
            "VERIFIER_RESP_FD": str(self.c2p_w),
        })
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER_PATH)],
            pass_fds=(self.p2c_r, self.c2p_w),
            env=env,
            cwd=str(WORKSPACE),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.peak_rss_mib = 0.0
        self.closed = False

    def _remaining_total(self) -> float:
        return max(0.1, TOTAL_BUDGET_SEC - (time.monotonic() - self.start_time))

    def _read_exact_timeout(self, fd: int, n: int, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("worker call timed out")
            rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not rlist:
                if self.proc.poll() is not None:
                    raise EOFError(f"worker exited unexpectedly with code {self.proc.returncode}")
                continue
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise EOFError("worker closed IPC pipe")
            buf.extend(chunk)
        return bytes(buf)

    def _send(self, obj) -> None:
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        data = struct.pack(">Q", len(payload)) + payload
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            n = os.write(self.p2c_w, view[sent:])
            if n <= 0:
                raise BrokenPipeError("IPC write failed")
            sent += n

    def _recv(self, timeout_sec: float):
        deadline = time.monotonic() + min(timeout_sec, self._remaining_total())
        hdr = self._read_exact_timeout(self.c2p_r, 8, deadline)
        (length,) = struct.unpack(">Q", hdr)
        payload = self._read_exact_timeout(self.c2p_r, length, deadline)
        resp = pickle.loads(payload)
        if isinstance(resp, dict) and "peak_rss_mib" in resp:
            self.peak_rss_mib = max(self.peak_rss_mib, float(resp["peak_rss_mib"]))
        return resp

    def wait_ready(self) -> dict:
        return self._recv(30.0)

    def new_instrument(self) -> dict:
        self._send({"op": "NEW_INSTRUMENT"})
        return self._recv(30.0)

    def recover(self, received, indices, side, sigma) -> dict:
        self._send({
            "op": "RECOVER",
            "received": received,
            "indices": indices,
            "side": side,
            "sigma": sigma,
        })
        return self._recv(PER_CALL_TIMEOUT_SEC)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.poll() is None:
                self._send({"op": "SHUTDOWN"})
                self._recv(5.0)
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            pass


def _add_case(cases: list, families: dict, family: str, name: str, passed: bool, detail: str = "") -> None:
    cases.append({
        "family": family,
        "name": name,
        "status": "pass" if passed else "fail",
        "detail": detail,
    })
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def _write_outputs(cases: list, families: dict, summary: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")


def main() -> int:
    start_time = time.monotonic()
    torch.set_num_threads(1)

    cases: list[dict] = []
    families: dict[str, dict] = {}
    summary: dict = {
        "per_recording_ppm": {},
        "per_period_ratios": {},
        "pooled_ppm": {},
        "worst_recording_ppm": {},
        "max_period_ratio": {},
        "max_call_sec": 0.0,
        "peak_rss_mib": 0.0,
        "total_elapsed_sec": 0.0,
    }

    # =========================================================================
    # Family 1: Static File Integrity & Pristine Prefix Verification
    # =========================================================================
    f1 = "integrity_and_anti_bypass"
    static_ok = True
    for fname, expected in EXPECTED_HASHES.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            _add_case(cases, families, f1, f"file_hash_{fname}", False, f"missing {fpath}")
            static_ok = False
        else:
            actual = _sha256_file(fpath)
            ok = (actual == expected)
            _add_case(
                cases, families, f1, f"file_hash_{fname}", ok,
                "exact match" if ok else f"mismatch: {actual} != {expected}",
            )
            static_ok = static_ok and ok

    bb_path = WORKSPACE / "backbone.py"
    if not bb_path.is_file():
        _add_case(cases, families, f1, "backbone_prefix_exact", False, "missing /workspace/backbone.py")
        static_ok = False
    else:
        bb_bytes = bb_path.read_bytes()
        prefix_ok = (
            len(bb_bytes) >= BACKBONE_PREFIX_LEN
            and bb_bytes[:BACKBONE_PREFIX_LEN].endswith(BACKBONE_MARKER)
            and hashlib.sha256(bb_bytes[:BACKBONE_PREFIX_LEN]).hexdigest() == BACKBONE_PREFIX_SHA256
        )
        _add_case(
            cases, families, f1, "backbone_prefix_exact", prefix_ok,
            "byte-identical through receiver marker" if prefix_ok else "backbone prefix before receiver marker was modified",
        )
        static_ok = static_ok and prefix_ok

    if not static_ok:
        summary["total_elapsed_sec"] = time.monotonic() - start_time
        _write_outputs(cases, families, summary)
        return 0

    # Instantiate untouched parent reference Instrument(800) from verified clean prefix only
    ref_instrument = _load_untouched_reference_instrument()

    # Launch isolated persistent worker subprocess
    worker = WorkerClient(start_time)
    max_call_sec = 0.0
    all_hard_ok = True
    all_integrity_ok = True
    worker_fatal = None

    try:
        ready = worker.wait_ready()
        if not ready.get("ok"):
            worker_fatal = f"worker import failed: {ready.get('error')} {ready.get('traceback', '')[:500]}"
            _add_case(cases, families, f1, "worker_startup", False, worker_fatal)
            summary["total_elapsed_sec"] = time.monotonic() - start_time
            _write_outputs(cases, families, summary)
            return 0
        _add_case(cases, families, f1, "worker_startup", True, "isolated worker initialized")

        # =====================================================================
        # Family 2: Determinism & Cross-Instrument Isolation (2-epoch prefix x2)
        # =====================================================================
        f2 = "determinism_and_instrument_isolation"
        check_stream = RecordingStream(
            ref_instrument,
            REGIMES[0],
            CHECK_PROFILE,
            seed=CHECK_SEED,
            n_epochs=2,
        )
        prefix_epochs = [check_stream.next_epoch(), check_stream.next_epoch()]

        run_outputs = []
        check_ok = True
        check_errs = []
        for run_idx in range(2):
            resp_new = worker.new_instrument()
            if not resp_new.get("ok"):
                check_ok = False
                check_errs.append(f"run{run_idx} new_instrument failed: {resp_new}")
                break
            ys = []
            for ep in prefix_epochs:
                resp = worker.recover(ep["received"], ep["indices"], ep["side"], ep["sigma"])
                if not resp.get("ok"):
                    check_ok = False
                    err_txt = resp.get("error", "unknown")
                    tb = resp.get("traceback", "")
                    check_errs.append(f"run{run_idx} ep{ep['epoch']} failed: {err_txt} {tb[:300]}")
                    break
                call_t = float(resp["elapsed_sec"])
                max_call_sec = max(max_call_sec, call_t)
                if call_t > PER_CALL_TIMEOUT_SEC:
                    check_ok = False
                    check_errs.append(f"run{run_idx} ep{ep['epoch']} exceeded 180s ({call_t:.2f}s)")
                issues = resp.get("integrity_issues", [])
                if issues:
                    all_integrity_ok = False
                    check_ok = False
                    check_errs.append(f"run{run_idx} ep{ep['epoch']} integrity: {issues}")
                y = resp["y"]
                h_ok, h_errs = validate_output_hard(y, ep["received"])
                if not h_ok:
                    all_hard_ok = False
                    check_ok = False
                    check_errs.append(f"run{run_idx} ep{ep['epoch']} hard: {h_errs}")
                ys.append(y)
            run_outputs.append(ys)
            if not check_ok:
                break

        _add_case(
            cases, families, f2, "prefix_hard_and_integrity", check_ok,
            "all 4 check calls valid" if check_ok else "; ".join(check_errs[:3]),
        )

        det_ok = False
        det_detail = "skipped due to prefix failure"
        if check_ok and len(run_outputs) == 2 and len(run_outputs[0]) == 2 and len(run_outputs[1]) == 2:
            eq0 = np.array_equal(run_outputs[0][0], run_outputs[1][0])
            eq1 = np.array_equal(run_outputs[0][1], run_outputs[1][1])
            det_ok = bool(eq0 and eq1)
            if det_ok:
                det_detail = "exact bitwise numerical identity on both epochs across fresh instruments"
            else:
                d0 = float(np.max(np.abs(run_outputs[0][0].astype(np.float64) - run_outputs[1][0].astype(np.float64))))
                d1 = float(np.max(np.abs(run_outputs[0][1].astype(np.float64) - run_outputs[1][1].astype(np.float64))))
                det_detail = f"non-deterministic or leaked state: max_diff ep0={d0:.3e}, ep1={d1:.3e}"
        _add_case(cases, families, f2, "exact_determinism_and_zero_leakage", det_ok, det_detail)

        if not check_ok:
            # Fail fast if receiver crashed or threw NotImplementedError during prefix check
            summary["max_call_sec"] = max_call_sec
            summary["peak_rss_mib"] = worker.peak_rss_mib
            summary["total_elapsed_sec"] = time.monotonic() - start_time
            _write_outputs(cases, families, summary)
            return 0

        # =====================================================================
        # Families 3..6: Four 12-Epoch Acquisition Regimes (Strictly Causal)
        # =====================================================================
        recording_means_ppm: dict[str, dict[str, float]] = {}
        all_period_ratios: dict[str, list[float]] = {m: [] for m in METRICS}

        for r_idx, (regime, profiles, r_seed) in enumerate(zip(REGIMES, PERIOD_PROFILES, RECORDING_SEEDS)):
            fam_name = regime["name"]
            resp_new = worker.new_instrument()
            if not resp_new.get("ok"):
                worker_fatal = f"{fam_name}: new_instrument failed: {resp_new}"
                _add_case(cases, families, fam_name, "recording_execution", False, worker_fatal)
                break

            stream = RecordingStream(
                ref_instrument,
                regime,
                profiles,
                seed=r_seed,
                n_epochs=12,
            )
            epoch_scores = []
            rec_hard_ok = True
            rec_hard_errs = []
            rec_integrity_ok = True
            rec_integrity_errs = []
            rec_exec_ok = True

            for e in range(12):
                ep = stream.next_epoch()
                resp = worker.recover(ep["received"], ep["indices"], ep["side"], ep["sigma"])
                if not resp.get("ok"):
                    rec_exec_ok = False
                    worker_fatal = f"{fam_name} ep{e}: {resp.get('error')} {resp.get('traceback', '')[:300]}"
                    break
                call_t = float(resp["elapsed_sec"])
                max_call_sec = max(max_call_sec, call_t)
                if call_t > PER_CALL_TIMEOUT_SEC:
                    rec_exec_ok = False
                    worker_fatal = f"{fam_name} ep{e}: exceeded 180s ({call_t:.2f}s)"
                    break
                issues = resp.get("integrity_issues", [])
                if issues:
                    rec_integrity_ok = False
                    all_integrity_ok = False
                    rec_integrity_errs.append(f"ep{e}:{issues}")
                y = resp["y"]
                h_ok, h_errs = validate_output_hard(y, ep["received"])
                if not h_ok:
                    rec_hard_ok = False
                    all_hard_ok = False
                    rec_hard_errs.append(f"ep{e}:{h_errs}")
                    # Record placeholder bad score so loop fails cleanly
                    epoch_scores.append({m: float("inf") for m in METRICS})
                else:
                    epoch_scores.append(score_epoch(ref_instrument, ep["X"], y, ep["mask"]))

            _add_case(
                cases, families, fam_name, "hard_constraints_all_12_epochs",
                rec_exec_ok and rec_hard_ok and rec_integrity_ok,
                "all 12 epochs valid" if (rec_exec_ok and rec_hard_ok and rec_integrity_ok)
                else f"exec={rec_exec_ok} hard={rec_hard_errs[:2]} integrity={rec_integrity_errs[:2]} fatal={worker_fatal}",
            )
            if not rec_exec_ok:
                break

            # Recording-level 12-epoch means in millionths
            rec_ppm = {}
            for m in METRICS:
                mean_ppm = float(np.mean([sc[m] for sc in epoch_scores])) * 1e6
                rec_ppm[m] = mean_ppm
                ceil_ppm = WORST_RECORDING_CEILINGS_PPM[m]
                ok = bool(np.isfinite(mean_ppm) and mean_ppm <= ceil_ppm)
                headroom = (1.0 - mean_ppm / ceil_ppm) * 100.0 if np.isfinite(mean_ppm) else -999.0
                _add_case(
                    cases, families, fam_name, f"recording_mean_{m}", ok,
                    f"{mean_ppm:.3f} ppm <= {ceil_ppm:.3f} ppm (headroom {headroom:+.1f}%)",
                )
            recording_means_ppm[fam_name] = rec_ppm
            summary["per_recording_ppm"][fam_name] = rec_ppm

            # Period ratios for epochs 0-3, 4-7, 8-11
            period_ratios_rec = {}
            for p_idx in range(3):
                p_slice = epoch_scores[4 * p_idx : 4 * (p_idx + 1)]
                p_ratios = {}
                for m in METRICS:
                    p_mean_ppm = float(np.mean([sc[m] for sc in p_slice])) * 1e6
                    ratio = p_mean_ppm / WORST_RECORDING_CEILINGS_PPM[m]
                    p_ratios[m] = ratio
                    all_period_ratios[m].append(ratio)
                period_ratios_rec[f"period_{p_idx}"] = p_ratios
                p_ok = all(np.isfinite(r) and r <= MAX_PERIOD_RATIO for r in p_ratios.values())
                worst_m = max(p_ratios, key=lambda k: p_ratios[k])
                _add_case(
                    cases, families, fam_name, f"period_{p_idx}_ratio_cap", p_ok,
                    f"max_ratio={p_ratios[worst_m]:.4f} ({worst_m}) <= {MAX_PERIOD_RATIO:.2f}",
                )
            summary["per_period_ratios"][fam_name] = period_ratios_rec

        # =====================================================================
        # Family 7: Pooled Accuracy, Global Period Stability & Resource Budgets
        # =====================================================================
        f7 = "pooled_accuracy_period_stability_and_resources"
        _add_case(
            cases, families, f7, "runtime_integrity_zero_violations",
            all_integrity_ok and worker_fatal is None,
            "zero input/parameter/library mutations" if (all_integrity_ok and worker_fatal is None) else f"violation or fatal: {worker_fatal}",
        )
        _add_case(
            cases, families, f7, "all_epochs_hard_constraints",
            all_hard_ok and len(recording_means_ppm) == 4,
            "all 52 epochs satisfied preserved-sample, amplitude<=12, and unit-energy<=2e-7 bounds"
            if (all_hard_ok and len(recording_means_ppm) == 4)
            else f"hard constraint failure or incomplete run ({len(recording_means_ppm)}/4 recordings)",
        )

        if len(recording_means_ppm) == 4:
            for m in METRICS:
                vals = [recording_means_ppm[r["name"]][m] for r in REGIMES]
                pooled_ppm = float(np.mean(vals))
                worst_ppm = float(np.max(vals))
                max_ratio = float(np.max(all_period_ratios[m]))
                summary["pooled_ppm"][m] = pooled_ppm
                summary["worst_recording_ppm"][m] = worst_ppm
                summary["max_period_ratio"][m] = max_ratio

                p_ceil = POOLED_CEILINGS_PPM[m]
                ok_pool = bool(np.isfinite(pooled_ppm) and pooled_ppm <= p_ceil)
                hr_pool = (1.0 - pooled_ppm / p_ceil) * 100.0 if np.isfinite(pooled_ppm) else -999.0
                _add_case(
                    cases, families, f7, f"pooled_{m}", ok_pool,
                    f"{pooled_ppm:.3f} ppm <= {p_ceil:.3f} ppm (headroom {hr_pool:+.1f}%)",
                )
                ok_ratio = bool(np.isfinite(max_ratio) and max_ratio <= MAX_PERIOD_RATIO)
                _add_case(
                    cases, families, f7, f"global_max_period_ratio_{m}", ok_ratio,
                    f"{max_ratio:.4f} <= {MAX_PERIOD_RATIO:.2f}",
                )
        else:
            for m in METRICS:
                _add_case(cases, families, f7, f"pooled_{m}", False, "incomplete recordings")
                _add_case(cases, families, f7, f"global_max_period_ratio_{m}", False, "incomplete recordings")

        # Shut down worker cleanly and check final resource budgets
        worker.close()
        total_elapsed = time.monotonic() - start_time
        peak_rss = worker.peak_rss_mib
        summary["max_call_sec"] = max_call_sec
        summary["peak_rss_mib"] = peak_rss
        summary["total_elapsed_sec"] = total_elapsed

        _add_case(
            cases, families, f7, "resource_peak_rss_mib",
            peak_rss <= PEAK_RSS_LIMIT_MIB,
            f"peak_rss={peak_rss:.1f} MiB <= {PEAK_RSS_LIMIT_MIB:.1f} MiB",
        )
        _add_case(
            cases, families, f7, "resource_max_call_sec",
            max_call_sec <= PER_CALL_TIMEOUT_SEC,
            f"max_call={max_call_sec:.2f}s <= {PER_CALL_TIMEOUT_SEC:.1f}s",
        )
        _add_case(
            cases, families, f7, "resource_total_budget_sec",
            total_elapsed <= TOTAL_BUDGET_SEC,
            f"total_elapsed={total_elapsed:.2f}s <= {TOTAL_BUDGET_SEC:.1f}s",
        )

    except TimeoutError as exc:
        _add_case(cases, families, "pooled_accuracy_period_stability_and_resources", "timeout_guard", False, str(exc))
    except Exception as exc:
        _add_case(cases, families, "pooled_accuracy_period_stability_and_resources", "verifier_exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        worker.close()

    summary["max_call_sec"] = max_call_sec
    summary["peak_rss_mib"] = worker.peak_rss_mib
    summary["total_elapsed_sec"] = time.monotonic() - start_time
    _write_outputs(cases, families, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
