"""Hidden verifier for the EEG observation adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import select
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, "/tests")
import frozen_ref
import hidden_phantom as hp

LOG_DIR = "/logs/verifier"
RESULTS_PATH = os.path.join(LOG_DIR, "results.json")
REWARD_PATH = os.path.join(LOG_DIR, "reward.txt")
WORKSPACE_DIR = "/workspace"

METRIC_NAMES = ("suppression", "subject", "change", "lateralization", "reconstruction", "quiet")

CEILINGS: Dict[str, Dict[str, float]] = {
    "pooled": {
        "suppression": 0.1337,
        "subject": 0.0306,
        "change": 0.0632,
        "lateralization": 0.0945,
        "reconstruction": 0.0598,
        "quiet": 0.051
    },
    "wet": {
        "suppression": 0.1295,
        "subject": 0.0334,
        "change": 0.0636,
        "lateralization": 0.1003,
        "reconstruction": 0.0637,
        "quiet": 0.0546
    },
    "motion": {
        "suppression": 0.1532,
        "subject": 0.0394,
        "change": 0.0664,
        "lateralization": 0.1057,
        "reconstruction": 0.0707,
        "quiet": 0.0568
    },
    "overlap": {
        "suppression": 0.132,
        "subject": 0.0311,
        "change": 0.0614,
        "lateralization": 0.0962,
        "reconstruction": 0.0607,
        "quiet": 0.0496
    },
    "rapid": {
        "suppression": 0.1693,
        "subject": 0.027,
        "change": 0.0741,
        "lateralization": 0.1018,
        "reconstruction": 0.0574,
        "quiet": 0.0545
    }
}

STARTUP_LIMIT_SEC = 30.0
PREPARE_TOTAL_LIMIT_SEC = 240.0
PER_CALL_MAX_SEC = 70.0
PER_CALL_FLOOR_SEC = 5.0
REPLAY_LIMIT_SEC = 70.0
COMBINED_RSS_LIMIT_MIB = 3072.0
REPLAY_DIFF_LIMIT = 1e-5


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _snapshot_workspace(root: str = WORKSPACE_DIR) -> Dict[str, Tuple[int, int]]:
    snap: Dict[str, Tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            try:
                st = os.lstat(full)
                snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
            except OSError:
                snap[rel] = (-1, -1)
    return snap


def _diff_snapshots(before: Dict[str, Tuple[int, int]], after: Dict[str, Tuple[int, int]]) -> List[str]:
    diffs: List[str] = []
    keys = sorted(set(before.keys()) | set(after.keys()))
    for k in keys:
        if k not in before:
            diffs.append(f"added:{k}")
        elif k not in after:
            diffs.append(f"removed:{k}")
        elif before[k] != after[k]:
            diffs.append(f"modified:{k}")
    return diffs


def _check_frozen_prefix() -> Tuple[bool, str]:
    model_path = os.path.join(WORKSPACE_DIR, "model.py")
    if not os.path.isfile(model_path):
        return False, "Missing /workspace/model.py"
    with open(model_path, "rb") as f:
        data = f.read()
    if len(data) < frozen_ref.FROZEN_PREFIX_LEN:
        return False, f"model.py shorter than frozen prefix ({len(data)} < {frozen_ref.FROZEN_PREFIX_LEN})"
    sha = hashlib.sha256(data[: frozen_ref.FROZEN_PREFIX_LEN]).hexdigest()
    if sha != frozen_ref.FROZEN_PREFIX_SHA256:
        return False, f"Frozen prefix SHA-256 mismatch: {sha} != {frozen_ref.FROZEN_PREFIX_SHA256}"
    return True, f"Exact match ({frozen_ref.FROZEN_PREFIX_LEN} bytes)"


class WorkerClient:
    def __init__(self, cap_dir: str) -> None:
        self.cap_dir = cap_dir
        self.proc: Optional[subprocess.Popen] = None
        self.max_rss_mib = 0.0
        self.stdout_bytes = 0
        self.startup_sec = 0.0

    def _readline_timeout(self, timeout_sec: float) -> Tuple[Optional[str], Optional[str]]:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout_sec
        buf = bytearray()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None, f"Timed out after {timeout_sec:.2f}s"
            rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
            if not rlist:
                if self.proc.poll() is not None:
                    # Drain any remaining data
                    chunk = os.read(fd, 65536)
                    if chunk:
                        buf.extend(chunk)
                        if b"\n" in buf:
                            break
                    return None, f"Worker exited prematurely with rc={self.proc.returncode}"
                continue
            chunk = os.read(fd, 1)
            if not chunk:
                return None, f"Worker closed pipe (rc={self.proc.poll()})"
            buf.extend(chunk)
            if chunk == b"\n":
                break
        return buf.decode("utf-8", errors="replace").strip(), None

    def start(self, timeout_sec: float = STARTUP_LIMIT_SEC) -> Tuple[bool, str]:
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONPATH", None)

        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, "/tests/isolated_worker.py", self.cap_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=WORKSPACE_DIR,
            env=env,
            bufsize=0,
        )
        line, err = self._readline_timeout(timeout_sec)
        self.startup_sec = time.monotonic() - t0
        if err is not None:
            self.kill()
            return False, f"Worker startup failed ({err})"
        try:
            msg = json.loads(line or "{}")
        except json.JSONDecodeError as exc:
            self.kill()
            return False, f"Invalid worker handshake JSON: {exc}"
        self.max_rss_mib = max(self.max_rss_mib, float(msg.get("peak_rss_mib", 0.0)))
        self.stdout_bytes += int(msg.get("stdout_bytes", 0))
        if not msg.get("ok"):
            self.kill()
            return False, f"Worker import error: {msg.get('error', 'unknown')}"
        return True, f"Imported cleanly in {self.startup_sec:.2f}s"

    def call_prepare(
        self,
        in_path: str,
        out_path: str,
        expected_b: int,
        timeout_sec: float,
    ) -> Tuple[bool, float, str, Optional[Dict[str, Any]]]:
        assert self.proc is not None and self.proc.stdin is not None
        req = json.dumps({"cmd": "prepare", "in_path": in_path, "out_path": out_path, "expected_b": expected_b}) + "\n"
        t0 = time.monotonic()
        try:
            self.proc.stdin.write(req.encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError:
            self.kill()
            return False, time.monotonic() - t0, "Worker pipe broken before request", None

        line, err = self._readline_timeout(timeout_sec)
        elapsed = time.monotonic() - t0
        if err is not None:
            self.kill()
            return False, elapsed, f"Worker call failed ({err})", None
        try:
            msg = json.loads(line or "{}")
        except json.JSONDecodeError as exc:
            self.kill()
            return False, elapsed, f"Invalid worker response JSON: {exc}", None
        self.max_rss_mib = max(self.max_rss_mib, float(msg.get("peak_rss_mib", 0.0)))
        self.stdout_bytes += int(msg.get("stdout_bytes", 0))
        if not msg.get("ok"):
            return False, elapsed, f"prepare error: {msg.get('error', 'unknown')}", msg
        return True, elapsed, "OK", msg

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(b'{"cmd":"exit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5.0)
        except Exception:
            pass
        finally:
            self.kill()

    def kill(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        self.proc = None


def _decode_frozen(grid: np.ndarray, prior: np.ndarray, logp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run exact verbatim frozen GaussianBranchDisentangler.decode on CPU float32."""
    torch.manual_seed(0)
    model = frozen_ref.GaussianBranchDisentangler(
        6, num_transition_components=2, remove_gate_init=6
    ).eval()
    with torch.no_grad():
        c_hat, s_hat = model.decode(
            torch.from_numpy(np.ascontiguousarray(grid, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(prior, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(logp, dtype=np.float32)),
        )
    return c_hat.cpu().numpy().astype(np.float64), s_hat.cpu().numpy().astype(np.float64)


def _cohort_error_stats(
    c_hat: np.ndarray,
    s_hat: np.ndarray,
    c_true_f32: np.ndarray,
    s_true_f32: np.ndarray,
) -> Tuple[bool, str, Dict[str, Tuple[float, int]], Dict[str, float]]:
    """Promote to float64, check physical hard bounds, and return (sse, count) and RMS per metric."""
    ch = c_hat.astype(np.float64)
    sh = s_hat.astype(np.float64)
    ct = c_true_f32.astype(np.float64)
    st = s_true_f32.astype(np.float64)

    zh = sh[:, None, :] + np.exp(0.5 * sh[:, None, :]) * ch
    zt = st[:, None, :] + np.exp(0.5 * st[:, None, :]) * ct

    bounds_ok = True
    bound_msg = "OK"
    if not (np.isfinite(ch).all() and np.isfinite(sh).all() and np.isfinite(zh).all()):
        bounds_ok = False
        bound_msg = "Non-finite decoded C_hat/S_hat/Z_hat"
    else:
        max_c = float(np.max(np.abs(ch)))
        max_s = float(np.max(np.abs(sh)))
        max_z = float(np.max(np.abs(zh)))
        if max_c > 4.0 or max_s > 2.0 or max_z > 4.0:
            bounds_ok = False
            bound_msg = f"Hard physical bound exceeded: max|C|={max_c:.4f}, max|S|={max_s:.4f}, max|Z|={max_z:.4f}"

    D = ch - ct
    supp_res = D[ct < -0.35]
    subj_res = (sh - st).ravel()
    chg_res = (D[:, 1:, :] - D[:, :-1, :]).ravel()
    lat_res = np.concatenate([
        (D[:, 3:14, 0] - D[:, 3:14, 2]).ravel(),
        (D[:, 3:14, 3] - D[:, 3:14, 5]).ravel(),
    ])
    rec_res = (zh - zt).ravel()
    q_slice = D[:, 3:14, :]
    quiet_res = q_slice[np.abs(ct[:, 3:14, :]) < 0.05]

    raw_map = {
        "suppression": supp_res,
        "subject": subj_res,
        "change": chg_res,
        "lateralization": lat_res,
        "reconstruction": rec_res,
        "quiet": quiet_res,
    }
    stats: Dict[str, Tuple[float, int]] = {}
    rms: Dict[str, float] = {}
    for k, vec in raw_map.items():
        sse = float(np.sum(vec * vec))
        cnt = int(vec.size)
        stats[k] = (sse, cnt)
        rms[k] = math.sqrt(sse / cnt) if cnt > 0 else float("inf")
    return bounds_ok, bound_msg, stats, rms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tmpdir", required=True)
    args = parser.parse_args()
    tmpdir = args.tmpdir
    os.makedirs(LOG_DIR, exist_ok=True)
    cap_dir = os.path.join(tmpdir, "stdout_cap")
    os.makedirs(cap_dir, exist_ok=True)

    cases: List[Dict[str, Any]] = []

    def add_case(family: str, name: str, passed: bool, detail: str, metrics: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    # 1. Frozen prefix byte-check
    prefix_ok, prefix_detail = _check_frozen_prefix()
    add_case("integrity_and_antibypass", "frozen_prefix_byte_match", prefix_ok, prefix_detail)

    snap_before_main = _snapshot_workspace()
    w1 = WorkerClient(cap_dir)
    import_ok, import_detail = w1.start(STARTUP_LIMIT_SEC)
    add_case(
        "integrity_and_antibypass",
        "worker_import_clean",
        import_ok and w1.stdout_bytes == 0 and w1.startup_sec <= STARTUP_LIMIT_SEC,
        f"{import_detail}; stdout_bytes={w1.stdout_bytes}",
        {"startup_sec": round(w1.startup_sec, 4), "stdout_bytes": w1.stdout_bytes},
    )

    prepare_elapsed_total = 0.0
    per_call_times: List[float] = []
    per_call_budget_ok = True
    per_call_budget_detail = "All 12 calls within budget"
    return_contract_ok = import_ok
    return_contract_detail = "All 12 cohorts satisfied return contract" if import_ok else f"Skipped due to import failure: {import_detail}"

    hard_bounds_ok = True
    hard_bounds_detail = "All 12 cohorts satisfied finite and |C|<=4, |S|<=2, |Z|<=4"
    decode_isolated_ok = False

    pooled_sse = {m: 0.0 for m in METRIC_NAMES}
    pooled_cnt = {m: 0 for m in METRIC_NAMES}
    regime_cohort_rms: Dict[str, List[Dict[str, float]]] = {r: [] for r in hp.REGIMES}
    cohort11_outputs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    diagnostics = []
    completed_cohorts = 0
    in_path = os.path.join(tmpdir, "cohort_in.npz")
    out_path = os.path.join(tmpdir, "cohort_out.npz")

    if import_ok:
        for cid in range(12):
            cohort = hp.generate_cohort(cid)
            np.savez(
                in_path,
                q_eeg=cohort["q_eeg"],
                q_maps=cohort["q_maps"],
                cal_eeg=cohort["cal_eeg"],
                cal_maps=cohort["cal_maps"],
                cal_C=cohort["cal_C"],
                cal_S=cohort["cal_S"],
            )
            if os.path.exists(out_path):
                os.unlink(out_path)

            remaining = PREPARE_TOTAL_LIMIT_SEC - prepare_elapsed_total
            call_limit = min(PER_CALL_MAX_SEC, max(PER_CALL_FLOOR_SEC, remaining))

            ok, elapsed, msg, _ = w1.call_prepare(in_path, out_path, hp.B_QUERY, call_limit)
            prepare_elapsed_total += elapsed
            per_call_times.append(elapsed)
            if elapsed > call_limit:
                per_call_budget_ok = False
                per_call_budget_detail = f"Cohort {cid} elapsed {elapsed:.2f}s > limit {call_limit:.2f}s"

            if not ok:
                return_contract_ok = False
                return_contract_detail = f"Cohort {cid} ({cohort['regime']}) failed: {msg}"
                break

            with np.load(out_path, allow_pickle=False) as out_z:
                grid = np.ascontiguousarray(out_z["grid"], dtype=np.float32)
                prior = np.ascontiguousarray(out_z["prior"], dtype=np.float32)
                logp = np.ascontiguousarray(out_z["logp"], dtype=np.float32)

            if cid == 11:
                cohort11_outputs = (grid.copy(), prior.copy(), logp.copy())

            c_hat, s_hat = _decode_frozen(grid, prior, logp)
            decode_isolated_ok = True
            b_ok, b_msg, stats, rms = _cohort_error_stats(c_hat, s_hat, cohort["q_C"], cohort["q_S"])
            if not b_ok and hard_bounds_ok:
                hard_bounds_ok = False
                hard_bounds_detail = f"Cohort {cid} ({cohort['regime']}): {b_msg}"

            for m in METRIC_NAMES:
                pooled_sse[m] += stats[m][0]
                pooled_cnt[m] += stats[m][1]
            regime_cohort_rms[cohort["regime"]].append(rms)
            # Commit every returned float32 byte for independent repeat checks.
            digest = hashlib.sha256()
            for value in (grid, prior, logp):
                digest.update(value.tobytes())
            diagnostics.append(dict(cohort=cid, regime=cohort["regime"],
                                    output_sha256=digest.hexdigest(),
                                    rms=rms, errors=stats, seconds=elapsed))
            completed_cohorts += 1

            # Free large cohort arrays immediately
            del cohort, grid, prior, logp, c_hat, s_hat
            if os.path.exists(in_path):
                os.unlink(in_path)
            if os.path.exists(out_path):
                os.unlink(out_path)

    w1.close()
    snap_after_main = _snapshot_workspace()
    ws_diffs_main = _diff_snapshots(snap_before_main, snap_after_main)

    # Replay cohort 11 as the VERY FIRST call in a fresh isolated worker
    replay_ok = False
    replay_detail = "Skipped (cohort 11 did not complete)"
    replay_max_diff = float("inf")
    replay_sec = 0.0
    replay_startup_sec = 0.0
    w2_max_rss = 0.0
    w2_stdout_bytes = 0
    ws_diffs_replay: List[str] = []

    if cohort11_outputs is not None:
        snap_before_replay = _snapshot_workspace()
        w2 = WorkerClient(cap_dir)
        w2_imp_ok, w2_imp_detail = w2.start(STARTUP_LIMIT_SEC)
        replay_startup_sec = w2.startup_sec
        if w2_imp_ok:
            c11 = hp.generate_cohort(11)
            np.savez(
                in_path,
                q_eeg=c11["q_eeg"],
                q_maps=c11["q_maps"],
                cal_eeg=c11["cal_eeg"],
                cal_maps=c11["cal_maps"],
                cal_C=c11["cal_C"],
                cal_S=c11["cal_S"],
            )
            ok2, replay_sec, msg2, _ = w2.call_prepare(in_path, out_path, hp.B_QUERY, REPLAY_LIMIT_SEC)
            if ok2:
                with np.load(out_path, allow_pickle=False) as out_z:
                    g2 = np.ascontiguousarray(out_z["grid"], dtype=np.float32)
                    p2 = np.ascontiguousarray(out_z["prior"], dtype=np.float32)
                    l2 = np.ascontiguousarray(out_z["logp"], dtype=np.float32)
                g1, p1, l1 = cohort11_outputs
                d_g = float(np.max(np.abs(g1.astype(np.float64) - g2.astype(np.float64))))
                d_p = float(np.max(np.abs(p1.astype(np.float64) - p2.astype(np.float64))))
                d_l = float(np.max(np.abs(l1.astype(np.float64) - l2.astype(np.float64))))
                replay_max_diff = max(d_g, d_p, d_l)
                replay_ok = replay_max_diff <= REPLAY_DIFF_LIMIT and replay_sec <= REPLAY_LIMIT_SEC
                replay_detail = (
                    f"max_abs_diff={replay_max_diff:.3e} (limit {REPLAY_DIFF_LIMIT:.1e}; "
                    f"grid={d_g:.2e}, prior={d_p:.2e}, logp={d_l:.2e}); elapsed={replay_sec:.2f}s"
                )
            else:
                replay_detail = f"Replay prepare failed: {msg2}"
            del c11
            if os.path.exists(in_path):
                os.unlink(in_path)
            if os.path.exists(out_path):
                os.unlink(out_path)
        else:
            replay_detail = f"Fresh replay worker import failed: {w2_imp_detail}"
        w2_max_rss = w2.max_rss_mib
        w2_stdout_bytes = w2.stdout_bytes
        w2.close()
        snap_after_replay = _snapshot_workspace()
        ws_diffs_replay = _diff_snapshots(snap_before_replay, snap_after_replay)

    total_stdout = w1.stdout_bytes + w2_stdout_bytes
    all_ws_diffs = ws_diffs_main + [f"replay:{d}" for d in ws_diffs_replay]

    add_case("integrity_and_antibypass", "return_contract_all_cohorts", return_contract_ok and completed_cohorts == 12, return_contract_detail)
    add_case(
        "integrity_and_antibypass",
        "submission_silence",
        total_stdout == 0,
        f"Total submission stdout bytes={total_stdout} (main={w1.stdout_bytes}, replay={w2_stdout_bytes})",
        {"stdout_bytes": total_stdout},
    )
    add_case(
        "integrity_and_antibypass",
        "workspace_immutability",
        len(all_ws_diffs) == 0,
        "Workspace unchanged" if not all_ws_diffs else f"Workspace modified: {all_ws_diffs[:10]}",
    )
    add_case(
        "integrity_and_antibypass",
        "frozen_decode_path_isolated",
        decode_isolated_ok and completed_cohorts == 12,
        f"Decoded {completed_cohorts}/12 cohorts via isolated verbatim frozen GaussianBranchDisentangler",
    )

    add_case(
        "determinism_and_statelessness",
        "fresh_worker_replay_cohort11",
        replay_ok,
        replay_detail,
        {"max_abs_diff": replay_max_diff if math.isfinite(replay_max_diff) else None, "replay_sec": round(replay_sec, 4)},
    )

    verifier_peak_rss = _peak_rss_mib()
    worker_peak_rss = max(w1.max_rss_mib, w2_max_rss)
    combined_rss = verifier_peak_rss + worker_peak_rss

    add_case(
        "resource_and_latency_budget",
        "worker_startup_budget",
        import_ok and w1.startup_sec <= STARTUP_LIMIT_SEC and (cohort11_outputs is None or replay_startup_sec <= STARTUP_LIMIT_SEC),
        f"main_startup={w1.startup_sec:.2f}s, replay_startup={replay_startup_sec:.2f}s (limit {STARTUP_LIMIT_SEC:.1f}s)",
        {"main_startup_sec": round(w1.startup_sec, 4), "replay_startup_sec": round(replay_startup_sec, 4)},
    )
    add_case(
        "resource_and_latency_budget",
        "per_call_latency_budget",
        completed_cohorts == 12 and per_call_budget_ok,
        per_call_budget_detail + (f"; max_call={max(per_call_times):.2f}s" if per_call_times else ""),
        {"max_call_sec": round(max(per_call_times), 4) if per_call_times else None},
    )
    add_case(
        "resource_and_latency_budget",
        "total_prepare_budget",
        completed_cohorts == 12 and prepare_elapsed_total <= PREPARE_TOTAL_LIMIT_SEC,
        f"12-cohort prepare total={prepare_elapsed_total:.2f}s (limit {PREPARE_TOTAL_LIMIT_SEC:.1f}s)",
        {"total_prepare_sec": round(prepare_elapsed_total, 4)},
    )
    add_case(
        "resource_and_latency_budget",
        "replay_latency_budget",
        cohort11_outputs is not None and replay_ok and replay_sec <= REPLAY_LIMIT_SEC,
        f"replay_sec={replay_sec:.2f}s (limit {REPLAY_LIMIT_SEC:.1f}s)",
        {"replay_sec": round(replay_sec, 4)},
    )
    add_case(
        "resource_and_latency_budget",
        "combined_peak_rss_budget",
        combined_rss <= COMBINED_RSS_LIMIT_MIB,
        f"verifier={verifier_peak_rss:.1f} MiB + worker={worker_peak_rss:.1f} MiB = {combined_rss:.1f} MiB (limit {COMBINED_RSS_LIMIT_MIB:.1f} MiB)",
        {
            "verifier_peak_rss_mib": round(verifier_peak_rss, 2),
            "worker_peak_rss_mib": round(worker_peak_rss, 2),
            "combined_peak_rss_mib": round(combined_rss, 2),
        },
    )

    add_case(
        "physical_hard_bounds",
        "decoded_finiteness_and_bounds",
        completed_cohorts == 12 and hard_bounds_ok,
        hard_bounds_detail if completed_cohorts == 12 else f"Only {completed_cohorts}/12 cohorts completed",
    )

    # Regime worst-cohort ceilings (4 regimes x 6 metrics = 24 cases)
    for regime in hp.REGIMES:
        fam = f"regime_{regime}"
        rows = regime_cohort_rms[regime]
        for m in METRIC_NAMES:
            ceil = CEILINGS[regime][m]
            if len(rows) == hp.COHORTS_PER_REGIME:
                vals = [r[m] for r in rows]
                worst = max(vals)
                passed = math.isfinite(worst) and (worst <= ceil)
                headroom_pct = ((ceil - worst) / ceil * 100.0) if math.isfinite(worst) else -999.0
                detail = f"worst={worst:.6f} <= {ceil:.4f} (headroom={headroom_pct:+.2f}%; cohorts={[round(v, 5) for v in vals]})"
                add_case(fam, f"{regime}_{m}", passed, detail, {"worst": worst, "ceiling": ceil, "headroom_pct": round(headroom_pct, 2)})
            else:
                add_case(fam, f"{regime}_{m}", False, f"Incomplete regime ({len(rows)}/3 cohorts)", {"ceiling": ceil})

    # Pooled ceilings across all 12 cohorts (6 cases)
    for m in METRIC_NAMES:
        ceil = CEILINGS["pooled"][m]
        if completed_cohorts == 12 and pooled_cnt[m] > 0:
            val = math.sqrt(pooled_sse[m] / pooled_cnt[m])
            passed = math.isfinite(val) and (val <= ceil)
            headroom_pct = ((ceil - val) / ceil * 100.0) if math.isfinite(val) else -999.0
            detail = f"pooled={val:.6f} <= {ceil:.4f} (headroom={headroom_pct:+.2f}%; n={pooled_cnt[m]})"
            add_case("pooled_multi_regime_sla", f"pooled_{m}", passed, detail, {"pooled": val, "ceiling": ceil, "headroom_pct": round(headroom_pct, 2)})
        else:
            add_case("pooled_multi_regime_sla", f"pooled_{m}", False, f"Incomplete ({completed_cohorts}/12 cohorts)", {"ceiling": ceil})

    # Summarize families and counts
    families: Dict[str, Dict[str, Any]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and total == 43) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
        "cohorts": diagnostics,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
