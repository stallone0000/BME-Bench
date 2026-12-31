"""Independent hidden verifier for EEG observation adapter strictly per CONTRACT.md."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pwd
import resource
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import generator as G  # noqa: E402

# Exact SHA-256 and byte length of /workspace/model.py up to and including "    # BEGIN EDITABLE\n".
EXPECTED_PREFIX_LEN = 11656
EXPECTED_PREFIX_SHA256 = "1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1"

# Exact budgets per CONTRACT.md.
IMPORT_TIMEOUT_SEC = 30.0
TOTAL_PREPARE_BUDGET_SEC = 240.0
PER_REQUEST_MAX_SEC = 70.0
PER_REQUEST_FLOOR_SEC = 5.0
REPLAY_TIMEOUT_SEC = 70.0
COMBINED_RSS_LIMIT_MIB = 3072.0
REPLAY_MAX_DIFF = 1e-5

# Exact inclusive ceilings per CONTRACT.md.
METRICS = ("suppression", "subject", "change", "lateralization", "reconstruction", "quiet")
CEILINGS: Dict[str, Dict[str, float]] = {
    "Pooled": {
        "suppression": 0.1337,
        "subject": 0.0306,
        "change": 0.0632,
        "lateralization": 0.0945,
        "reconstruction": 0.0598,
        "quiet": 0.0510,
    },
    "Wet": {
        "suppression": 0.1295,
        "subject": 0.0334,
        "change": 0.0636,
        "lateralization": 0.1003,
        "reconstruction": 0.0637,
        "quiet": 0.0546,
    },
    "Motion": {
        "suppression": 0.1532,
        "subject": 0.0394,
        "change": 0.0664,
        "lateralization": 0.1057,
        "reconstruction": 0.0707,
        "quiet": 0.0568,
    },
    "Overlap": {
        "suppression": 0.1320,
        "subject": 0.0311,
        "change": 0.0614,
        "lateralization": 0.0962,
        "reconstruction": 0.0607,
        "quiet": 0.0496,
    },
    "Rapid": {
        "suppression": 0.1693,
        "subject": 0.0270,
        "change": 0.0741,
        "lateralization": 0.1018,
        "reconstruction": 0.0574,
        "quiet": 0.0545,
    },
}


def _snapshot_workspace(root: str = "/workspace") -> Dict[str, Tuple[int, int]]:
    """Snapshot file paths, sizes, and mtime_ns excluding Python bytecode and __pycache__."""
    snap: Dict[str, Tuple[int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            st = os.lstat(full)
            snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def _workspace_readable_by_others(root: str = "/workspace") -> bool:
    """Return True if all non-cache workspace files/dirs are readable by unprivileged nobody."""
    try:
        st_root = os.stat(root)
        if (st_root.st_mode & (stat.S_IROTH | stat.S_IXOTH)) != (stat.S_IROTH | stat.S_IXOTH):
            return False
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for d in dirnames:
                st = os.stat(os.path.join(dirpath, d))
                if (st.st_mode & (stat.S_IROTH | stat.S_IXOTH)) != (stat.S_IROTH | stat.S_IXOTH):
                    return False
            for fn in filenames:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                st = os.stat(os.path.join(dirpath, fn))
                if (st.st_mode & stat.S_IROTH) == 0:
                    return False
        return True
    except OSError:
        return False


def _read_json_line(fd: int, timeout_sec: float) -> Optional[dict]:
    """Read one newline-delimited JSON object from fd within timeout_sec."""
    buf = bytearray()
    deadline = time.perf_counter() + timeout_sec
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0:
            return None
        rlist, _, _ = select.select([fd], [], [], min(rem, 0.25))
        if not rlist:
            continue
        chunk = os.read(fd, 4096)
        if not chunk:
            return None
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            return json.loads(buf[:nl].decode("utf-8"))


def _write_json_line(fd: int, payload: dict) -> None:
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    view = memoryview(raw)
    sent = 0
    while sent < len(raw):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker command pipe closed")
        sent += n


class WorkerHandle:
    """Manages an isolated candidate worker subprocess with strict timeouts and stdout capture."""

    def __init__(self, worker_script: str, ipc_root: str, drop_privs: bool) -> None:
        self.ipc_root = ipc_root
        self.stdout_path = os.path.join(ipc_root, "worker_stdout.log")
        self.stderr_path = os.path.join(ipc_root, "worker_stderr.log")
        self.cmd_r, self.cmd_w = os.pipe()
        self.res_r, self.res_w = os.pipe()
        os.set_inheritable(self.cmd_r, True)
        os.set_inheritable(self.res_w, True)

        self.uid: Optional[int] = None
        self.gid: Optional[int] = None
        if drop_privs and os.geteuid() == 0:
            pw = pwd.getpwnam("nobody")
            self.uid, self.gid = pw.pw_uid, pw.pw_gid
            os.chown(ipc_root, self.uid, self.gid)

        self._stdout_f = open(self.stdout_path, "wb+")
        self._stderr_f = open(self.stderr_path, "wb+")
        if self.uid is not None and self.gid is not None:
            os.chown(self.stdout_path, self.uid, self.gid)
            os.chown(self.stderr_path, self.uid, self.gid)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": ipc_root,
            "TMPDIR": ipc_root,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": self._stdout_f,
            "stderr": self._stderr_f,
            "pass_fds": (self.cmd_r, self.res_w),
            "env": env,
            "cwd": "/workspace",
        }
        if self.uid is not None and self.gid is not None:
            popen_kwargs["user"] = self.uid
            popen_kwargs["group"] = self.gid

        self.proc = subprocess.Popen(
            [sys.executable, "-B", worker_script, "--cmd-fd", str(self.cmd_r), "--res-fd", str(self.res_w)],
            **popen_kwargs,
        )
        os.close(self.cmd_r)
        os.close(self.res_w)
        self.peak_rss_kib = 0

    def wait_ready(self, timeout_sec: float = IMPORT_TIMEOUT_SEC) -> Tuple[bool, dict]:
        msg = _read_json_line(self.res_r, timeout_sec)
        if msg is None:
            return False, {"error": f"Worker import timed out or crashed within {timeout_sec:.1f}s"}
        self.peak_rss_kib = max(self.peak_rss_kib, int(msg.get("ru_maxrss_kib", 0)))
        return bool(msg.get("ok", False)), msg

    def run_cohort(self, in_dir: str, out_dir: str, timeout_sec: float) -> Tuple[bool, dict]:
        if self.uid is not None and self.gid is not None:
            for d in (in_dir, out_dir):
                os.chown(d, self.uid, self.gid)
                for fn in os.listdir(d):
                    os.chown(os.path.join(d, fn), self.uid, self.gid)
        t0 = time.perf_counter()
        try:
            _write_json_line(self.cmd_w, {"cmd": "run", "in_dir": in_dir, "out_dir": out_dir})
        except OSError as exc:
            return False, {"error": f"Failed to dispatch request: {exc}", "wall_sec": time.perf_counter() - t0}
        msg = _read_json_line(self.res_r, timeout_sec)
        wall_sec = time.perf_counter() - t0
        if msg is None:
            return False, {"error": f"Worker request timed out or crashed after {wall_sec:.2f}s (limit {timeout_sec:.2f}s)", "wall_sec": wall_sec}
        msg["wall_sec"] = wall_sec
        self.peak_rss_kib = max(self.peak_rss_kib, int(msg.get("ru_maxrss_kib", 0)))
        return bool(msg.get("ok", False)), msg

    def total_stdout_bytes(self) -> int:
        try:
            return int(os.path.getsize(self.stdout_path))
        except OSError:
            return 0

    def close(self) -> None:
        try:
            _write_json_line(self.cmd_w, {"cmd": "quit"})
        except OSError:
            pass
        for fd in (self.cmd_w, self.res_r):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
        self._stdout_f.close()
        self._stderr_f.close()


def _run_isolated_decoder(in_dir: str, out_dir: str, timeout_sec: float = 30.0) -> Tuple[np.ndarray, np.ndarray]:
    """Run fixed GaussianBranchDisentangler.decode() in a fresh isolated subprocess."""
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
    )
    res = subprocess.run(
        [sys.executable, "-B", os.path.join(TESTS_DIR, "decoder.py"), "--in-dir", in_dir, "--out-dir", out_dir],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Isolated decoder failed (rc={res.returncode}): {res.stderr.strip()}")
    c_hat = np.load(os.path.join(out_dir, "c_hat.npy"))
    s_hat = np.load(os.path.join(out_dir, "s_hat.npy"))
    return c_hat, s_hat


def _check_interface_arrays(
    grid: np.ndarray,
    prior: np.ndarray,
    logp: np.ndarray,
    batch_size: int = 512,
) -> Optional[str]:
    checks = [
        ("grid", grid, (batch_size, 1, 16, 6), -5.0, 5.0),
        ("prior", prior, (batch_size, 6), -2.0, 2.0),
        ("logp", logp, (batch_size, 16, 6), -7.0, 7.0),
    ]
    for name, arr, exp_shape, lo, hi in checks:
        if arr.dtype != np.float32:
            return f"{name} dtype is {arr.dtype}, expected float32"
        if arr.shape != exp_shape:
            return f"{name} shape is {arr.shape}, expected {exp_shape}"
        if not np.all(np.isfinite(arr)):
            return f"{name} contains non-finite values"
        mn = float(np.min(arr))
        mx = float(np.max(arr))
        if mn < lo or mx > hi:
            return f"{name} range [{mn:.6g}, {mx:.6g}] violates inclusive bounds [{lo}, {hi}]"
    return None


def _score_cohort(
    c_hat_f32: np.ndarray,
    s_hat_f32: np.ndarray,
    C_f32: np.ndarray,
    S_f32: np.ndarray,
) -> Tuple[Optional[str], Dict[str, Tuple[float, int]], Dict[str, float]]:
    """Promote to float64, check hard physical bounds, return (err, sumsq_counts, rms_dict)."""
    c_hat = c_hat_f32.astype(np.float64)
    s_hat = s_hat_f32.astype(np.float64)
    C = C_f32.astype(np.float64)
    S = S_f32.astype(np.float64)

    if not (np.all(np.isfinite(c_hat)) and np.all(np.isfinite(s_hat))):
        return "Decoded outputs (C_hat, S_hat) contain non-finite values", {}, {}

    z_hat = s_hat[:, None, :] + np.exp(0.5 * s_hat[:, None, :]) * c_hat
    if not np.all(np.isfinite(z_hat)):
        return "Reconstructed Z_hat contains non-finite values", {}, {}

    max_c = float(np.max(np.abs(c_hat)))
    max_s = float(np.max(np.abs(s_hat)))
    max_z = float(np.max(np.abs(z_hat)))
    if max_c > 4.0 or max_s > 2.0 or max_z > 4.0:
        return (
            f"Hard bounds violated: max|C_hat|={max_c:.6g} (<=4), max|S_hat|={max_s:.6g} (<=2), max|Z_hat|={max_z:.6g} (<=4)",
            {},
            {},
        )

    Z = S[:, None, :] + np.exp(0.5 * S[:, None, :]) * C
    D = c_hat - C

    sup_res = D[C < -0.35]
    sub_res = (s_hat - S).ravel()
    chg_res = (D[:, 1:16, :] - D[:, 0:15, :]).ravel()
    lat_res = (D[:, 3:14, [0, 3]] - D[:, 3:14, [2, 5]]).ravel()
    rec_res = (z_hat - Z).ravel()
    qui_mask = np.abs(C[:, 3:14, :]) < 0.05
    qui_res = D[:, 3:14, :][qui_mask]

    res_map = {
        "suppression": sup_res,
        "subject": sub_res,
        "change": chg_res,
        "lateralization": lat_res,
        "reconstruction": rec_res,
        "quiet": qui_res,
    }
    sumsq_counts: Dict[str, Tuple[float, int]] = {}
    rms_dict: Dict[str, float] = {}
    for k, vec in res_map.items():
        cnt = int(vec.size)
        if cnt == 0:
            return f"Empty selection for metric {k}", {}, {}
        ss = float(np.sum(vec * vec))
        sumsq_counts[k] = (ss, cnt)
        rms_dict[k] = float(np.sqrt(ss / cnt))
    return None, sumsq_counts, rms_dict


def _save_cohort_inputs(cohort: G.CohortData, in_dir: str) -> None:
    np.save(os.path.join(in_dir, "eeg.npy"), cohort.eeg)
    np.save(os.path.join(in_dir, "maps.npy"), cohort.maps)
    np.save(os.path.join(in_dir, "cal_eeg.npy"), cohort.cal_eeg)
    np.save(os.path.join(in_dir, "cal_maps.npy"), cohort.cal_maps)
    np.save(os.path.join(in_dir, "cal_C.npy"), cohort.cal_C)
    np.save(os.path.join(in_dir, "cal_S.npy"), cohort.cal_S)


def main() -> int:
    os.makedirs("/logs/verifier", exist_ok=True)
    t_wall0 = time.perf_counter()

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}

    def record(family: str, name: str, passed: bool, detail: str = "", value: Any = None, limit: Any = None) -> None:
        item: Dict[str, Any] = {"family": family, "name": name, "status": "pass" if passed else "fail"}
        if detail:
            item["detail"] = detail
        if value is not None:
            item["value"] = value
        if limit is not None:
            item["limit"] = limit
        cases.append(item)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # -------------------------------------------------------------------------
    # Family 1: Integrity & Prefix Byte-Check
    # -------------------------------------------------------------------------
    model_path = "/workspace/model.py"
    prefix_ok = False
    prefix_detail = ""
    if not os.path.isfile(model_path):
        prefix_detail = "/workspace/model.py missing"
    else:
        raw_model = open(model_path, "rb").read()
        if len(raw_model) < EXPECTED_PREFIX_LEN:
            prefix_detail = f"model.py shorter than immutable prefix ({len(raw_model)} < {EXPECTED_PREFIX_LEN})"
        else:
            actual_sha = hashlib.sha256(raw_model[:EXPECTED_PREFIX_LEN]).hexdigest()
            if actual_sha == EXPECTED_PREFIX_SHA256:
                prefix_ok = True
                prefix_detail = "Immutable prefix + BEGIN EDITABLE LF verified exact"
            else:
                prefix_detail = f"Prefix SHA-256 mismatch: got {actual_sha}, expected {EXPECTED_PREFIX_SHA256}"
    record("integrity_and_contract", "model_prefix_byte_check", prefix_ok, prefix_detail)

    snap_before = _snapshot_workspace("/workspace")
    drop_privs = _workspace_readable_by_others("/workspace")

    # Prepare temporary directory outside /tests and /workspace so worker can run cleanly.
    tmp_root = tempfile.mkdtemp(prefix="bme_verify_")
    worker_script_copy = os.path.join(tmp_root, "worker.py")
    shutil.copyfile(os.path.join(TESTS_DIR, "worker.py"), worker_script_copy)
    os.chmod(tmp_root, 0o755)
    os.chmod(worker_script_copy, 0o644)

    pooled_ss = {m: 0.0 for m in METRICS}
    pooled_cnt = {m: 0 for m in METRICS}
    regime_scores: Dict[str, List[Dict[str, float]]] = {r: [] for r in ("Wet", "Motion", "Overlap", "Rapid")}
    cohort_metrics_log: List[Dict[str, Any]] = []

    total_prepare_sec = 0.0
    worker1_import_sec = 0.0
    worker2_import_sec = 0.0
    replay_elapsed_sec = 0.0
    worker1_peak_rss_kib = 0
    worker2_peak_rss_kib = 0
    verifier_peak_rss_kib = 0

    all_cohorts_ok = prefix_ok
    last_outputs: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    last_spec = G.COHORT_SPECS[-1]

    w1_dir = os.path.join(tmp_root, "w1")
    os.makedirs(w1_dir, exist_ok=True)
    worker1: Optional[WorkerHandle] = None
    worker2: Optional[WorkerHandle] = None

    try:
        if prefix_ok:
            worker1 = WorkerHandle(worker_script_copy, w1_dir, drop_privs)
            ok_imp, imp_msg = worker1.wait_ready(IMPORT_TIMEOUT_SEC)
            worker1_import_sec = float(imp_msg.get("import_sec", IMPORT_TIMEOUT_SEC))
            imp_stdout_ok = int(imp_msg.get("stdout_bytes", 0)) == 0 and worker1.total_stdout_bytes() == 0
            record(
                "resource_and_budget",
                "worker1_import_timeout",
                ok_imp and worker1_import_sec <= IMPORT_TIMEOUT_SEC,
                imp_msg.get("error", "Import succeeded"),
                value=round(worker1_import_sec, 4),
                limit=IMPORT_TIMEOUT_SEC,
            )
            record(
                "integrity_and_contract",
                "worker1_import_stdout_silence",
                imp_stdout_ok,
                f"stdout_bytes={worker1.total_stdout_bytes()}",
            )
            if not (ok_imp and imp_stdout_ok):
                all_cohorts_ok = False
        else:
            record("resource_and_budget", "worker1_import_timeout", False, "Skipped due to prefix check failure")
            record("integrity_and_contract", "worker1_import_stdout_silence", False, "Skipped due to prefix check failure")

        # Run all 12 cohorts sequentially in Worker 1.
        all_interface_ok = True
        all_bounds_ok = True
        all_req_timeout_ok = True
        all_stdout_silent = True
        interface_errs: List[str] = []
        bounds_errs: List[str] = []
        timeout_errs: List[str] = []

        if all_cohorts_ok and worker1 is not None:
            for c_idx, (regime, r_idx, seed, sigma_e) in enumerate(G.COHORT_SPECS):
                cohort = G.generate_cohort(regime, r_idx, seed, sigma_e)
                C_ref = cohort.C.copy()
                S_ref = cohort.S.copy()

                req_in = os.path.join(w1_dir, f"in_{c_idx}")
                req_out = os.path.join(w1_dir, f"out_{c_idx}")
                dec_out = os.path.join(tmp_root, f"dec_{c_idx}")
                os.makedirs(req_in, exist_ok=True)
                os.makedirs(req_out, exist_ok=True)
                os.makedirs(dec_out, exist_ok=True)

                _save_cohort_inputs(cohort, req_in)
                # Drop bulky cohort EEG arrays from verifier RAM before running worker.
                del cohort
                gc.collect()

                remaining = TOTAL_PREPARE_BUDGET_SEC - total_prepare_sec
                req_limit = min(PER_REQUEST_MAX_SEC, max(PER_REQUEST_FLOOR_SEC, remaining))
                ok_req, msg = worker1.run_cohort(req_in, req_out, req_limit)
                req_wall = float(msg.get("wall_sec", msg.get("elapsed_sec", req_limit)))
                total_prepare_sec += req_wall
                verifier_peak_rss_kib = max(verifier_peak_rss_kib, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

                if int(msg.get("stdout_bytes", 0)) != 0 or worker1.total_stdout_bytes() != 0:
                    all_stdout_silent = False

                if not ok_req or req_wall > req_limit:
                    all_req_timeout_ok = False
                    all_cohorts_ok = False
                    timeout_errs.append(f"cohort {c_idx} ({regime}-{r_idx}): {msg.get('error', 'exceeded limit')}")
                    shutil.rmtree(req_in, ignore_errors=True)
                    shutil.rmtree(req_out, ignore_errors=True)
                    shutil.rmtree(dec_out, ignore_errors=True)
                    break

                grid = np.load(os.path.join(req_out, "grid.npy"))
                prior = np.load(os.path.join(req_out, "prior.npy"))
                logp = np.load(os.path.join(req_out, "logp.npy"))

                iface_err = _check_interface_arrays(grid, prior, logp, batch_size=512)
                if iface_err is not None:
                    all_interface_ok = False
                    all_cohorts_ok = False
                    interface_errs.append(f"cohort {c_idx} ({regime}-{r_idx}): {iface_err}")
                    shutil.rmtree(req_in, ignore_errors=True)
                    shutil.rmtree(req_out, ignore_errors=True)
                    shutil.rmtree(dec_out, ignore_errors=True)
                    break

                if c_idx == len(G.COHORT_SPECS) - 1:
                    last_outputs = (grid.copy(), prior.copy(), logp.copy())

                # Run fixed deployment path in a fresh isolated subprocess.
                c_hat, s_hat = _run_isolated_decoder(req_out, dec_out)
                bnd_err, ss_cnt, rms_d = _score_cohort(c_hat, s_hat, C_ref, S_ref)
                if bnd_err is not None:
                    all_bounds_ok = False
                    all_cohorts_ok = False
                    bounds_errs.append(f"cohort {c_idx} ({regime}-{r_idx}): {bnd_err}")
                else:
                    for m in METRICS:
                        pooled_ss[m] += ss_cnt[m][0]
                        pooled_cnt[m] += ss_cnt[m][1]
                    regime_scores[regime].append(rms_d)
                    cohort_metrics_log.append(
                        {
                            "cohort_idx": c_idx,
                            "regime": regime,
                            "regime_idx": r_idx,
                            "wall_sec": round(req_wall, 4),
                            "metrics": {m: round(rms_d[m], 6) for m in METRICS},
                        }
                    )

                del grid, prior, logp, c_hat, s_hat, C_ref, S_ref
                shutil.rmtree(req_in, ignore_errors=True)
                shutil.rmtree(req_out, ignore_errors=True)
                shutil.rmtree(dec_out, ignore_errors=True)
                gc.collect()

            worker1_peak_rss_kib = worker1.peak_rss_kib
            worker1.close()
            worker1 = None
        else:
            all_interface_ok = False
            all_bounds_ok = False
            all_req_timeout_ok = False
            all_stdout_silent = False

        snap_after_w1 = _snapshot_workspace("/workspace")
        ws_unchanged_w1 = snap_before == snap_after_w1

        record(
            "integrity_and_contract",
            "cohorts_interface_schema_and_ranges",
            all_interface_ok and len(cohort_metrics_log) == len(G.COHORT_SPECS),
            "; ".join(interface_errs) if interface_errs else f"All {len(cohort_metrics_log)}/12 cohorts valid",
        )
        record(
            "integrity_and_contract",
            "cohorts_decoded_hard_bounds",
            all_bounds_ok and len(cohort_metrics_log) == len(G.COHORT_SPECS),
            "; ".join(bounds_errs) if bounds_errs else "All |C_hat|<=4, |S_hat|<=2, |Z_hat|<=4 passed",
        )
        record(
            "integrity_and_contract",
            "worker1_stdout_silence",
            all_stdout_silent,
            "Zero stdout bytes during all 12 calls" if all_stdout_silent else "Unexpected stdout output detected",
        )
        record(
            "integrity_and_contract",
            "workspace_immutable_after_worker1",
            ws_unchanged_w1,
            "Workspace paths/sizes/mtimes unchanged" if ws_unchanged_w1 else "Workspace modified during verification",
        )
        record(
            "resource_and_budget",
            "per_request_timeouts",
            all_req_timeout_ok and len(cohort_metrics_log) == len(G.COHORT_SPECS),
            "; ".join(timeout_errs) if timeout_errs else "All 12 requests within per-request cap",
        )
        record(
            "resource_and_budget",
            "total_prepare_budget_240s",
            all_req_timeout_ok and total_prepare_sec <= TOTAL_PREPARE_BUDGET_SEC and len(cohort_metrics_log) == len(G.COHORT_SPECS),
            f"Total prepare elapsed {total_prepare_sec:.2f}s",
            value=round(total_prepare_sec, 4),
            limit=TOTAL_PREPARE_BUDGET_SEC,
        )

        # ---------------------------------------------------------------------
        # Family 2: Determinism & Replay (Cohort 12 as first call in fresh Worker 2)
        # ---------------------------------------------------------------------
        w2_dir = os.path.join(tmp_root, "w2")
        os.makedirs(w2_dir, exist_ok=True)
        replay_ok = False
        replay_diff = float("inf")
        replay_detail = "Skipped due to earlier failure"
        replay_stdout_ok = False
        ws_unchanged_w2 = False

        if last_outputs is not None:
            worker2 = WorkerHandle(worker_script_copy, w2_dir, drop_privs)
            ok_imp2, imp_msg2 = worker2.wait_ready(IMPORT_TIMEOUT_SEC)
            worker2_import_sec = float(imp_msg2.get("import_sec", IMPORT_TIMEOUT_SEC))
            record(
                "resource_and_budget",
                "worker2_import_timeout",
                ok_imp2 and worker2_import_sec <= IMPORT_TIMEOUT_SEC,
                imp_msg2.get("error", "Fresh replay worker import succeeded"),
                value=round(worker2_import_sec, 4),
                limit=IMPORT_TIMEOUT_SEC,
            )
            if ok_imp2:
                regime, r_idx, seed, sigma_e = last_spec
                cohort_r = G.generate_cohort(regime, r_idx, seed, sigma_e)
                rep_in = os.path.join(w2_dir, "in_replay")
                rep_out = os.path.join(w2_dir, "out_replay")
                os.makedirs(rep_in, exist_ok=True)
                os.makedirs(rep_out, exist_ok=True)
                _save_cohort_inputs(cohort_r, rep_in)
                del cohort_r
                gc.collect()

                ok_rep, rep_msg = worker2.run_cohort(rep_in, rep_out, REPLAY_TIMEOUT_SEC)
                replay_elapsed_sec = float(rep_msg.get("wall_sec", rep_msg.get("elapsed_sec", REPLAY_TIMEOUT_SEC)))
                replay_stdout_ok = int(rep_msg.get("stdout_bytes", 0)) == 0 and worker2.total_stdout_bytes() == 0
                verifier_peak_rss_kib = max(verifier_peak_rss_kib, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

                if ok_rep and replay_elapsed_sec <= REPLAY_TIMEOUT_SEC:
                    g_r = np.load(os.path.join(rep_out, "grid.npy"))
                    p_r = np.load(os.path.join(rep_out, "prior.npy"))
                    l_r = np.load(os.path.join(rep_out, "logp.npy"))
                    iface_r = _check_interface_arrays(g_r, p_r, l_r, batch_size=512)
                    if iface_r is not None:
                        replay_detail = f"Replay interface error: {iface_r}"
                    else:
                        g0, p0, l0 = last_outputs
                        d_g = float(np.max(np.abs(g0.astype(np.float64) - g_r.astype(np.float64))))
                        d_p = float(np.max(np.abs(p0.astype(np.float64) - p_r.astype(np.float64))))
                        d_l = float(np.max(np.abs(l0.astype(np.float64) - l_r.astype(np.float64))))
                        replay_diff = max(d_g, d_p, d_l)
                        replay_ok = replay_diff <= REPLAY_MAX_DIFF
                        replay_detail = f"max_abs_diff={replay_diff:.3e} (grid={d_g:.3e}, prior={d_p:.3e}, logp={d_l:.3e})"
                else:
                    replay_detail = rep_msg.get("error", f"Replay exceeded {REPLAY_TIMEOUT_SEC}s")

                shutil.rmtree(rep_in, ignore_errors=True)
                shutil.rmtree(rep_out, ignore_errors=True)

            worker2_peak_rss_kib = worker2.peak_rss_kib
            worker2.close()
            worker2 = None
            snap_after_w2 = _snapshot_workspace("/workspace")
            ws_unchanged_w2 = snap_before == snap_after_w2
        else:
            record("resource_and_budget", "worker2_import_timeout", False, "Skipped due to earlier failure")

        record(
            "determinism_and_replay",
            "replay_max_abs_diff_1e-5",
            replay_ok,
            replay_detail,
            value=None if not np.isfinite(replay_diff) else replay_diff,
            limit=REPLAY_MAX_DIFF,
        )
        record(
            "determinism_and_replay",
            "replay_stdout_silence",
            replay_stdout_ok,
            "Zero stdout bytes on replay" if replay_stdout_ok else "Unexpected stdout or replay did not complete",
        )
        record(
            "determinism_and_replay",
            "workspace_immutable_after_replay",
            ws_unchanged_w2,
            "Workspace unchanged on replay" if ws_unchanged_w2 else "Workspace modified or replay skipped",
        )
        record(
            "resource_and_budget",
            "replay_timeout_70s",
            last_outputs is not None and replay_elapsed_sec <= REPLAY_TIMEOUT_SEC and replay_ok,
            f"Replay elapsed {replay_elapsed_sec:.2f}s",
            value=round(replay_elapsed_sec, 4),
            limit=REPLAY_TIMEOUT_SEC,
        )

        # Combined Peak RSS check: verifier peak RSS + max(worker1, worker2) peak RSS <= 3072 MiB.
        verifier_peak_rss_kib = max(verifier_peak_rss_kib, int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        max_worker_rss_kib = max(worker1_peak_rss_kib, worker2_peak_rss_kib)
        combined_rss_mib = (verifier_peak_rss_kib + max_worker_rss_kib) / 1024.0
        record(
            "resource_and_budget",
            "combined_peak_rss_3072_mib",
            combined_rss_mib <= COMBINED_RSS_LIMIT_MIB and max_worker_rss_kib > 0,
            f"verifier={verifier_peak_rss_kib/1024.0:.1f} MiB + worker={max_worker_rss_kib/1024.0:.1f} MiB = {combined_rss_mib:.1f} MiB",
            value=round(combined_rss_mib, 2),
            limit=COMBINED_RSS_LIMIT_MIB,
        )

        # ---------------------------------------------------------------------
        # Families 4-8: 4 Regimes (Wet, Motion, Overlap, Rapid) + Pooled Global SLA
        # ---------------------------------------------------------------------
        summary_metrics: Dict[str, Dict[str, Optional[float]]] = {}

        # Pooled across all 12 cohorts (combine all selected scalars before RMS).
        summary_metrics["Pooled"] = {}
        for m in METRICS:
            if len(cohort_metrics_log) == len(G.COHORT_SPECS) and pooled_cnt[m] > 0:
                val = float(np.sqrt(pooled_ss[m] / pooled_cnt[m]))
                lim = CEILINGS["Pooled"][m]
                passed = val <= lim
                headroom_pct = 100.0 * (lim - val) / lim
                summary_metrics["Pooled"][m] = val
                record(
                    "pooled_global_sla",
                    f"pooled_{m}",
                    passed,
                    f"{val:.6f} <= {lim:.4f} (headroom {headroom_pct:+.1f}%)",
                    value=round(val, 6),
                    limit=lim,
                )
            else:
                summary_metrics["Pooled"][m] = None
                record("pooled_global_sla", f"pooled_{m}", False, "Incomplete cohort evaluation", limit=CEILINGS["Pooled"][m])

        # Per-regime worst-of-3 cohort RMS.
        for regime in ("Wet", "Motion", "Overlap", "Rapid"):
            fam_name = f"regime_{regime.lower()}"
            summary_metrics[regime] = {}
            scores_list = regime_scores[regime]
            for m in METRICS:
                lim = CEILINGS[regime][m]
                if len(scores_list) == 3:
                    val = max(d[m] for d in scores_list)
                    passed = val <= lim
                    headroom_pct = 100.0 * (lim - val) / lim
                    summary_metrics[regime][m] = val
                    record(
                        fam_name,
                        f"{regime.lower()}_{m}",
                        passed,
                        f"max3={val:.6f} <= {lim:.4f} (headroom {headroom_pct:+.1f}%)",
                        value=round(val, 6),
                        limit=lim,
                    )
                else:
                    summary_metrics[regime][m] = None
                    record(fam_name, f"{regime.lower()}_{m}", False, f"Only {len(scores_list)}/3 cohorts scored", limit=lim)

    finally:
        if worker1 is not None:
            worker1.close()
        if worker2 is not None:
            worker2.close()
        shutil.rmtree(tmp_root, ignore_errors=True)

    total_cases = len(cases)
    pass_cases = sum(1 for c in cases if c["status"] == "pass")
    fail_cases = total_cases - pass_cases
    reward = 1.0 if (total_cases > 0 and fail_cases == 0) else 0.0
    total_wall_sec = time.perf_counter() - t_wall0

    results = {
        "counts": {"total": total_cases, "pass": pass_cases, "fail": fail_cases},
        "reward": reward,
        "families": families,
        "metrics": summary_metrics,
        "cohorts": cohort_metrics_log,
        "budgets": {
            "total_wall_sec": round(total_wall_sec, 3),
            "worker1_import_sec": round(worker1_import_sec, 3),
            "worker2_import_sec": round(worker2_import_sec, 3),
            "total_prepare_sec": round(total_prepare_sec, 3),
            "replay_elapsed_sec": round(replay_elapsed_sec, 3),
            "verifier_peak_rss_mib": round(verifier_peak_rss_kib / 1024.0, 2),
            "worker_peak_rss_mib": round(max(worker1_peak_rss_kib, worker2_peak_rss_kib) / 1024.0, 2),
            "combined_peak_rss_mib": round((verifier_peak_rss_kib + max(worker1_peak_rss_kib, worker2_peak_rss_kib)) / 1024.0, 2),
            "drop_privs_nobody": drop_privs,
        },
        "cases": cases,
    }

    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(
        f"[VERIFIER] reward={reward:.1f} pass={pass_cases}/{total_cases} "
        f"prepare={total_prepare_sec:.2f}s replay={replay_elapsed_sec:.2f}s "
        f"wall={total_wall_sec:.2f}s rss={results['budgets']['combined_peak_rss_mib']:.1f}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
