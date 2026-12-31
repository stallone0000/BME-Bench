"""Round 1 verifier & Process B deployment scorer for the EEG observation adapter.

Strictly enforces CONTRACT.md:
- Byte-exact prefix of /workspace/model.py up to and including '    # BEGIN EDITABLE\\n'
- Process A (worker_b.py): single import of GaussianBranchDisentangler, torch.no_grad() on CPU,
  read-only C-order float32 inputs, zero stdout, zero workspace writes, strict output checks
- Process B (this process): fresh pristine frozen_model.GaussianBranchDisentangler decode per cohort,
  hard output bounds |C_hat|<=4, |S_hat|<=2, |Z_hat|<=4, exact float64 metric scoring
- 12 hidden cohorts spanning 4 distinct biomedical/physical acquisition regimes
- Determinism & zero cross-cohort state retention check
- Resource budget check (<= 240s total, <= 3072 MiB combined peak RSS)
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from frozen_model import GaussianBranchDisentangler as FrozenDisentangler
from phantom_b import CAL_TRIALS, COHORT_SPECS, QUERY_TRIALS, generate_cohort

PREFIX_LEN = 11656
PREFIX_SHA256 = "1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1"

METRIC_KEYS = ("suppression", "subject", "change", "lateralization", "reconstruction", "quiet")
LIMITS = {
    "pooled": [0.1123, 0.0319, 0.0635, 0.0901, 0.0587, 0.0485],
    "wet": [0.1115, 0.0334, 0.0609, 0.0914, 0.0591, 0.049],
    "motion": [0.1085, 0.0316, 0.0587, 0.0848, 0.0568, 0.0472],
    "overlap": [0.1027, 0.0317, 0.0582, 0.0843, 0.0559, 0.0473],
    "rapid": [0.1361, 0.036, 0.0779, 0.1065, 0.0663, 0.0537],
}
MAX_RUNTIME_SEC = 240.0
MAX_MEMORY_MIB = 3072.0
PER_COHORT_TIMEOUT_SEC = 70.0


def _snapshot_workspace(root: Path) -> Dict[str, Tuple[int, int]]:
    snap: Dict[str, Tuple[int, int]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        # Ignore __pycache__ created naturally by Python importing /workspace/model.py
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith(".pyc"):
                continue
            p = Path(dirpath) / fn
            try:
                st = p.stat()
                snap[str(p.relative_to(root))] = (int(st.st_size), int(st.st_mtime_ns))
            except OSError:
                pass
    return snap


def _check_model_prefix(model_path: Path) -> Tuple[bool, str]:
    if not model_path.exists():
        return False, f"{model_path} does not exist"
    raw = model_path.read_bytes()
    if len(raw) < PREFIX_LEN:
        return False, f"{model_path} shorter than frozen prefix ({len(raw)} < {PREFIX_LEN})"
    prefix = raw[:PREFIX_LEN]
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != PREFIX_SHA256:
        return False, f"Frozen prefix mismatch: sha256={digest} != expected {PREFIX_SHA256}"
    if not prefix.endswith(b"    # BEGIN EDITABLE\n"):
        return False, "Prefix does not end with exact editable marker + LF"
    return True, "Prefix byte-exact match verified"


def _save_cohort_inputs(in_dir: Path, cohort: Dict[str, Any]) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    cal_eeg, cal_maps, cal_C, cal_S = cohort["cal"]
    np.save(in_dir / "eeg.npy", cohort["query_eeg"])
    np.save(in_dir / "maps.npy", cohort["query_maps"])
    np.save(in_dir / "cal_eeg.npy", cal_eeg)
    np.save(in_dir / "cal_maps.npy", cal_maps)
    np.save(in_dir / "cal_C.npy", cal_C)
    np.save(in_dir / "cal_S.npy", cal_S)


class WorkerClient:
    """Manages an isolated Process A worker subprocess with a dedicated IPC response pipe."""

    def __init__(self, worker_script: Path, tmp_dir: Path) -> None:
        self.worker_script = worker_script
        self.tmp_dir = tmp_dir
        self.proc: Optional[subprocess.Popen] = None
        self.resp_file = None
        self.stdout_path = tmp_dir / "worker_stdout.log"
        self.stderr_path = tmp_dir / "worker_stderr.log"
        self._out_f = None
        self._err_f = None

    def _readline_timeout(self, timeout_sec: float) -> Optional[str]:
        assert self.resp_file is not None
        ready, _, _ = select.select([self.resp_file], [], [], max(timeout_sec, 0.1))
        if not ready:
            return None
        return self.resp_file.readline()

    def start(self, timeout_sec: float = 30.0) -> Dict[str, Any]:
        r_fd, w_fd = os.pipe()
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self._out_f = open(self.stdout_path, "wb")
        self._err_f = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(
            [sys.executable, str(self.worker_script), str(w_fd)],
            stdin=subprocess.PIPE,
            stdout=self._out_f,
            stderr=self._err_f,
            pass_fds=(w_fd,),
            cwd="/workspace",
            env=env,
        )
        os.close(w_fd)
        self.resp_file = os.fdopen(r_fd, "r", encoding="utf-8")
        line = self._readline_timeout(timeout_sec)
        if not line:
            _, err = self.close(force_kill=True)
            return {"ok": False, "error": f"Worker exited or timed out during import (stderr={err[:400]})"}
        return json.loads(line)

    def run_cohort(self, in_dir: Path, out_dir: Path, timeout_sec: float = PER_COHORT_TIMEOUT_SEC) -> Dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.resp_file is not None
        req = {"cmd": "run", "in_dir": str(in_dir), "out_dir": str(out_dir)}
        try:
            self.proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError:
            return {"ok": False, "error": "Worker crashed before receiving cohort"}
        line = self._readline_timeout(timeout_sec)
        if line is None:
            self.close(force_kill=True)
            return {"ok": False, "error": f"Worker timed out after {timeout_sec:.1f}s"}
        if not line:
            return {"ok": False, "error": "Worker crashed or closed IPC pipe unexpectedly"}
        return json.loads(line)

    def close(self, force_kill: bool = False) -> Tuple[str, str]:
        if self.proc is not None:
            if force_kill:
                try:
                    self.proc.kill()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            else:
                try:
                    if self.proc.stdin is not None and not self.proc.stdin.closed:
                        self.proc.stdin.write((json.dumps({"cmd": "quit"}) + "\n").encode("utf-8"))
                        self.proc.stdin.flush()
                        self.proc.stdin.close()
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        if self.resp_file is not None:
            try:
                self.resp_file.close()
            except Exception:
                pass
            self.resp_file = None
        for fh in (self._out_f, self._err_f):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
        self._out_f = None
        self._err_f = None
        out_txt = self.stdout_path.read_text(encoding="utf-8", errors="replace") if self.stdout_path.exists() else ""
        err_txt = self.stderr_path.read_text(encoding="utf-8", errors="replace") if self.stderr_path.exists() else ""
        return out_txt, err_txt


def _decode_and_score(
    grid: np.ndarray,
    prior: np.ndarray,
    logp: np.ndarray,
    C_true: np.ndarray,
    S_true: np.ndarray,
) -> Tuple[bool, str, Dict[str, float]]:
    """Process B: Execute pristine frozen GaussianBranchDisentangler.decode and score in float64."""
    model = FrozenDisentangler(6, num_transition_components=2, remove_gate_init=6).eval()
    with torch.no_grad():
        c_hat_t, s_hat_t = model.decode(
            torch.from_numpy(np.ascontiguousarray(grid, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(prior, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(logp, dtype=np.float32)),
        )
    c_hat = c_hat_t.cpu().numpy().astype(np.float32)
    s_hat = s_hat_t.cpu().numpy().astype(np.float32)

    if not (np.isfinite(c_hat).all() and np.isfinite(s_hat).all()):
        return False, "Non-finite decoded posterior outputs (C_hat or S_hat)", {}

    # Promote to float64 per CONTRACT.md before bounds & scoring
    c64 = c_hat.astype(np.float64)
    s64 = s_hat.astype(np.float64)
    zh64 = s64[:, None, :] + np.exp(0.5 * s64[:, None, :]) * c64

    if not np.isfinite(zh64).all():
        return False, "Non-finite reconstructed Z_hat", {}

    max_c = float(np.max(np.abs(c64)))
    max_s = float(np.max(np.abs(s64)))
    max_z = float(np.max(np.abs(zh64)))
    if max_c > 4.0 or max_s > 2.0 or max_z > 4.0:
        return (
            False,
            f"Hard bound violated: max|C_hat|={max_c:.4f} (<=4), max|S_hat|={max_s:.4f} (<=2), max|Z_hat|={max_z:.4f} (<=4)",
            {},
        )

    C64 = C_true.astype(np.float64)
    S64 = S_true.astype(np.float64)
    Z64 = S64[:, None, :] + np.exp(0.5 * S64[:, None, :]) * C64
    D = c64 - C64

    sup_mask = C64 < -0.35
    if not np.any(sup_mask):
        return False, "Internal verifier error: empty suppression mask", {}

    quiet = np.abs(C64[:,3:14]) < .05
    metrics = {
        "quiet": float(np.sqrt(np.mean(D[:,3:14][quiet]**2))),
        "quiet_n": int(quiet.sum()),
        "suppression_n": int(sup_mask.sum()),
        "suppression": float(np.sqrt(np.mean(D[sup_mask] ** 2))),
        "subject": float(np.sqrt(np.mean((s64 - S64) ** 2))),
        "change": float(np.sqrt(np.mean((D[:, 1:, :] - D[:, :-1, :]) ** 2))),
        "lateralization": float(np.sqrt(np.mean((D[:, 3:14, [0, 3]] - D[:, 3:14, [2, 5]]) ** 2))),
        "reconstruction": float(np.sqrt(np.mean((zh64 - Z64) ** 2))),
        "max_abs_c": max_c,
        "max_abs_s": max_s,
        "max_abs_z": max_z,
    }
    return True, "OK", metrics


def run_verification() -> Dict[str, Any]:
    tests_dir = Path(__file__).resolve().parent
    worker_script = tests_dir / "worker_b.py"
    workspace = Path("/workspace")

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}
    cohort_metrics: Dict[str, Dict[str, float]] = {}

    def record_case(name: str, family: str, passed: bool, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {
            "name": name,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Prefix integrity check
    ok_prefix, prefix_msg = _check_model_prefix(workspace / "model.py")
    record_case("model_prefix_integrity", "contract_and_integrity", ok_prefix, prefix_msg)

    ws_before = _snapshot_workspace(workspace)
    tmp_root = Path(tempfile.mkdtemp(prefix="bmebench_b_"))
    cohort_last_outputs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    total_prepare_sec = 0.0
    max_worker_rss_mib = 0.0
    worker_stdout = ""
    worker_stderr = ""
    all_12_ran = True

    try:
        worker = WorkerClient(worker_script, tmp_root / "w1_logs")
        (tmp_root / "w1_logs").mkdir(parents=True, exist_ok=True)
        init_res = worker.start()
        if not init_res.get("ok"):
            record_case("candidate_import", "contract_and_integrity", False, init_res.get("error", "Import failed"))
            all_12_ran = False
        else:
            record_case("candidate_import", "contract_and_integrity", True, "Imported GaussianBranchDisentangler cleanly")

            for spec in COHORT_SPECS:
                cohort = generate_cohort(spec, k_cal=CAL_TRIALS, b_query=QUERY_TRIALS)
                in_dir = tmp_root / f"in_{spec.cohort_id}"
                out_dir = tmp_root / f"out_{spec.cohort_id}"
                _save_cohort_inputs(in_dir, cohort)

                rem_budget = max(5.0, MAX_RUNTIME_SEC - total_prepare_sec)
                res = worker.run_cohort(in_dir, out_dir, timeout_sec=min(PER_COHORT_TIMEOUT_SEC, rem_budget))
                shutil.rmtree(in_dir, ignore_errors=True)

                if not res.get("ok"):
                    all_12_ran = False
                    record_case(
                        f"cohort_{spec.cohort_id:02d}_{spec.name}",
                        spec.family,
                        False,
                        f"prepare() failed: {res.get('error', 'unknown error')}",
                        {"elapsed_sec": res.get("elapsed_sec", 0.0)},
                    )
                    shutil.rmtree(out_dir, ignore_errors=True)
                    break

                elapsed = float(res.get("elapsed_sec", 0.0))
                total_prepare_sec += elapsed
                max_worker_rss_mib = max(max_worker_rss_mib, float(res.get("peak_rss_mib", 0.0)))

                grid = np.load(out_dir / "grid.npy", allow_pickle=False)
                prior = np.load(out_dir / "prior.npy", allow_pickle=False)
                logp = np.load(out_dir / "logp.npy", allow_pickle=False)
                shutil.rmtree(out_dir, ignore_errors=True)

                if spec.cohort_id == COHORT_SPECS[-1].cohort_id:
                    cohort_last_outputs = (grid.copy(), prior.copy(), logp.copy())

                ok_dec, dec_msg, metrics = _decode_and_score(
                    grid, prior, logp, cohort["query_C"], cohort["query_S"]
                )
                if not ok_dec:
                    record_case(
                        f"cohort_{spec.cohort_id:02d}_{spec.name}",
                        spec.family,
                        False,
                        dec_msg,
                        {"elapsed_sec": elapsed},
                    )
                    continue

                cohort_metrics[spec.name] = metrics
                limits = dict(zip(METRIC_KEYS, LIMITS[spec.family]))
                viol = [
                    f"{k}={metrics[k]:.5f}>{limits[k]:.5f}"
                    for k in METRIC_KEYS
                    if metrics[k] > limits[k]
                ]
                passed_cohort = len(viol) == 0
                detail = "All single-cohort ceilings passed" if passed_cohort else "Exceeded: " + ", ".join(viol)
                record_case(
                    f"cohort_{spec.cohort_id:02d}_{spec.name}",
                    spec.family,
                    passed_cohort,
                    detail,
                    {"elapsed_sec": elapsed, "metrics": {k: metrics[k] for k in METRIC_KEYS}},
                )

            worker_stdout, worker_stderr = worker.close()

        # 2. Zero stdout check
        ok_stdout = len(worker_stdout) == 0
        record_case(
            "zero_candidate_stdout",
            "contract_and_integrity",
            ok_stdout,
            "Zero stdout produced" if ok_stdout else f"Candidate printed {len(worker_stdout)} bytes to stdout: {worker_stdout[:160]!r}",
        )

        # 3. Zero workspace side-effects check
        ws_after = _snapshot_workspace(workspace)
        ok_ws = ws_before == ws_after
        if not ok_ws:
            added = sorted(set(ws_after) - set(ws_before))
            removed = sorted(set(ws_before) - set(ws_after))
            changed = sorted(k for k in set(ws_before) & set(ws_after) if ws_before[k] != ws_after[k])
            ws_msg = f"Workspace mutated during prepare(): added={added}, removed={removed}, changed={changed}"
        else:
            ws_msg = "Workspace unchanged during prepare()"
        record_case("zero_workspace_file_exchange", "contract_and_integrity", ok_ws, ws_msg)

        # 4. Determinism & zero cross-cohort state retention check (re-run last cohort in fresh worker)
        if all_12_ran and cohort_last_outputs is not None:
            (tmp_root / "w2_logs").mkdir(parents=True, exist_ok=True)
            w2 = WorkerClient(worker_script, tmp_root / "w2_logs")
            init2 = w2.start()
            if not init2.get("ok"):
                record_case("determinism_and_statelessness", "contract_and_integrity", False, "Second worker import failed")
            else:
                spec_last = COHORT_SPECS[-1]
                c_last = generate_cohort(spec_last, k_cal=CAL_TRIALS, b_query=QUERY_TRIALS)
                in_last = tmp_root / "det_in"
                out_last = tmp_root / "det_out"
                _save_cohort_inputs(in_last, c_last)
                r2 = w2.run_cohort(in_last, out_last)
                max_worker_rss_mib = max(max_worker_rss_mib,float(r2.get("peak_rss_mib",0)))
                shutil.rmtree(in_last, ignore_errors=True)
                w2_out, _ = w2.close()
                if not r2.get("ok"):
                    record_case("determinism_and_statelessness", "contract_and_integrity", False, f"Replay failed: {r2.get('error')}")
                else:
                    g2 = np.load(out_last / "grid.npy", allow_pickle=False)
                    p2 = np.load(out_last / "prior.npy", allow_pickle=False)
                    l2 = np.load(out_last / "logp.npy", allow_pickle=False)
                    shutil.rmtree(out_last, ignore_errors=True)
                    dg = float(np.max(np.abs(g2 - cohort_last_outputs[0])))
                    dp = float(np.max(np.abs(p2 - cohort_last_outputs[1])))
                    dl = float(np.max(np.abs(l2 - cohort_last_outputs[2])))
                    max_diff = max(dg, dp, dl)
                    ok_det = max_diff <= 1e-5 and len(w2_out) == 0
                    record_case(
                        "determinism_and_statelessness",
                        "contract_and_integrity",
                        ok_det,
                        f"Fresh-process replay of cohort {spec_last.cohort_id} max_abs_diff={max_diff:.2e} (grid={dg:.2e}, prior={dp:.2e}, logp={dl:.2e})",
                    )
        else:
            record_case("determinism_and_statelessness", "contract_and_integrity", False, "Skipped because 12-cohort run did not complete")

        record_case("workspace_after_replay","contract_and_integrity",
                    _snapshot_workspace(workspace)==ws_before,"Compared workspace after replay")
        # Micro-average over selected scalars. Within each stratum the
        # binding session is allowed to differ from one axis to the next.
        summary_metrics = {}
        if len(cohort_metrics) == len(COHORT_SPECS):
            for group, ceilings in LIMITS.items():
                summary_metrics[group] = {}
                members = [spec.name for spec in COHORT_SPECS if group in ("pooled",spec.family)]
                for k,cap in zip(METRIC_KEYS,ceilings):
                    values = [cohort_metrics[name][k] for name in members]
                    counts = [cohort_metrics[name].get(k+"_n",1) for name in members]
                    if group == "pooled":
                        score = float(np.sqrt(np.average(np.square(values),weights=counts)))
                    else:
                        score = max(values)
                    passed = score <= cap
                    summary_metrics[group][k] = dict(value=score, ceiling=cap,
                        headroom_pct=100*(1-score/cap),passed=passed)
                    if group == "pooled":
                        record_case("pooled_"+k,"pooled",passed,f"{score:.7f} vs {cap}")
        else:
            record_case("pooled_all","pooled",False,"Incomplete cohort scores")

        # 6. Resource budgets (runtime & combined peak RSS)
        verifier_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        combined_rss_mib = verifier_rss_mib + max_worker_rss_mib
        ok_mem = combined_rss_mib <= MAX_MEMORY_MIB
        ok_time = total_prepare_sec <= MAX_RUNTIME_SEC
        record_case(
            "resource_memory_budget",
            "resource_budgets",
            ok_mem,
            f"combined_peak_rss={combined_rss_mib:.1f} MiB (worker={max_worker_rss_mib:.1f}, verifier={verifier_rss_mib:.1f}) <= {MAX_MEMORY_MIB:.0f} MiB",
        )
        record_case(
            "resource_runtime_budget",
            "resource_budgets",
            ok_time,
            f"total_12_cohort_prepare_sec={total_prepare_sec:.2f}s <= {MAX_RUNTIME_SEC:.0f}s",
        )

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    return {
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "metrics": summary_metrics if "summary_metrics" in locals() else {},
        "runtime": {
            "total_prepare_sec": round(total_prepare_sec, 3),
            "worker_peak_rss_mib": round(max_worker_rss_mib, 2),
        },
        "cases": cases,
    }


def main() -> int:
    log_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        report = run_verification()
    except Exception as exc:
        report = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_internal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"name": "verifier_exception", "family": "verifier_internal", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}],
        }

    (log_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{report['reward']:.1f}\n", encoding="utf-8")
    print(f"VERIFIER_REWARD={report['reward']:.1f} pass={report['counts']['pass']}/{report['counts']['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
