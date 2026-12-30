"""Main hidden verifier orchestrator for multi-echo MR reconstruction."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import pathlib
import pickle
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
import numpy as np

from workloads import LIMITS, METRICS, PROTOCOLS, SPECS, evaluate_metrics, generate_train

MAX_FILE_BYTES = 1048576  # 1 MiB
MAX_MEM_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_TOTAL_SEC = 600.0
PER_SCAN_TIMEOUT_SEC = 120.0
REPLAY_INDEX = 18  # bursts train (64x64 C=8 S=5) exercises all mechanisms

EXPECTED_SHA256 = {
    "engine.py": "fad98f2171e8bd1ae746875dde2a0fa5c2e2be73c463fcf63f1a8a277574f088",
    "physics.py": "8aaa66f0c16c7fbf76d80e262f5a5391459b8d86efd1d0be86fafd73a064f8e1",
}
EXPECTED_PREFIX = {
    "sampling.py": (1278, "4a2fb60bc2f6917c2ba0f867c331ff28103ba2abc16cd5a323a60e8cd697066e"),
    "SAKE.py": (624, "f375e7512e2d97b04b5e7fcb21201b46182672327b207565969c9cd69f86e4c6"),
}
REQUIRED_MODULES = ("engine.py", "physics.py", "sampling.py", "SAKE.py")


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _read_cgroup_working_set():
    """Read container memory working set (current - inactive_file) in bytes."""
    # cgroup v2
    p_cur = pathlib.Path("/sys/fs/cgroup/memory.current")
    p_stat = pathlib.Path("/sys/fs/cgroup/memory.stat")
    if p_cur.exists() and p_stat.exists():
        try:
            cur = int(p_cur.read_text().strip())
            inactive = 0
            for line in p_stat.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "inactive_file":
                    inactive = int(parts[1])
                    break
            return max(0, cur - inactive)
        except Exception:
            pass
    # cgroup v1 fallback
    p_cur1 = pathlib.Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    p_stat1 = pathlib.Path("/sys/fs/cgroup/memory/memory.stat")
    if p_cur1.exists() and p_stat1.exists():
        try:
            cur = int(p_cur1.read_text().strip())
            inactive = 0
            for line in p_stat1.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "total_inactive_file":
                    inactive = int(parts[1])
                    break
            return max(0, cur - inactive)
        except Exception:
            pass
    return 0


class MemoryMonitor:
    def __init__(self, interval=0.2):
        self.interval = interval
        self.peak_working_set = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            ws = _read_cgroup_working_set()
            if ws > self.peak_working_set:
                self.peak_working_set = ws
            self._stop.wait(self.interval)

    def start(self):
        self.peak_working_set = _read_cgroup_working_set()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        ws = _read_cgroup_working_set()
        if ws > self.peak_working_set:
            self.peak_working_set = ws


def _compute_ref_sigs(stage_dir):
    """Extract reference bytecode signatures of fixed functions in a clean temporary namespace."""
    code = r"""
import importlib.util, os, pickle, sys

stage = sys.argv[1]
def sig(fn):
    c = fn.__code__
    return (c.co_code, c.co_argcount, c.co_kwonlyargcount, c.co_names, c.co_varnames)

sys.path.insert(0, stage)
import physics

# Execute only the immutable prefixes of SAKE.py and sampling.py to get exact clean signatures
def load_prefix(path, length, name):
    with open(path, "rb") as f:
        src = f.read(length).decode("utf-8")
    ns = {"__name__": name}
    exec(compile(src, path, "exec"), ns)
    return ns

sake_ns = load_prefix(os.path.join(stage, "SAKE.py"), 624, "SAKE_ref")
samp_ns = load_prefix(os.path.join(stage, "sampling.py"), 1278, "sampling_ref")

# Load engine.py with dummy Prior/Receiver/project/pc_mean in a sandboxed module dict
import types
fake_sake = types.ModuleType("SAKE")
fake_sake.project = sake_ns["project"]
fake_sake.Receiver = object
fake_samp = types.ModuleType("sampling")
fake_samp.pc_mean = samp_ns["pc_mean"]
fake_samp.Prior = object
sys.modules["SAKE"] = fake_sake
sys.modules["sampling"] = fake_samp
import engine

sigs = {
    "physics.fft2c": sig(physics.fft2c),
    "physics.ifft2c": sig(physics.ifft2c),
    "physics.im2row": sig(physics.im2row),
    "physics.row2im": sig(physics.row2im),
    "engine.reconstruct": sig(engine.reconstruct),
    "engine.encode": sig(engine.encode),
    "engine.decode": sig(engine.decode),
    "engine.grid": sig(engine.grid),
    "SAKE.project": sig(sake_ns["project"]),
    "sampling.k2wgt": sig(samp_ns["k2wgt"]),
    "sampling.wgt2k": sig(samp_ns["wgt2k"]),
    "sampling.pc_mean": sig(samp_ns["pc_mean"]),
}
sys.stdout.buffer.write(pickle.dumps(sigs, protocol=pickle.HIGHEST_PROTOCOL))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(stage_dir)],
        capture_output=True,
        check=True,
        timeout=15.0,
    )
    return pickle.loads(proc.stdout)


def check_integrity_and_stage(workspace, stage_root):
    checks = []
    stage_code = pathlib.Path(stage_root) / "code"
    stage_cwd = pathlib.Path(stage_root) / "ro_cwd"
    stage_code.mkdir(parents=True, exist_ok=True)
    stage_cwd.mkdir(parents=True, exist_ok=True)

    all_ok = True
    for name in REQUIRED_MODULES:
        p = pathlib.Path(workspace) / name
        detail = {"module": name}
        if not p.exists():
            checks.append({"name": f"file_exists:{name}", "pass": False, "detail": "missing file"})
            all_ok = False
            continue
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode):
            checks.append({"name": f"regular_file:{name}", "pass": False, "detail": "not a regular file (e.g. symlink)"})
            all_ok = False
            continue
        if st.st_size > MAX_FILE_BYTES:
            checks.append({"name": f"file_size:{name}", "pass": False, "detail": f"{st.st_size} > {MAX_FILE_BYTES}"})
            all_ok = False
            continue

        data = p.read_bytes()
        if name in EXPECTED_SHA256:
            got = _sha256_bytes(data)
            ok = (got == EXPECTED_SHA256[name])
            checks.append({
                "name": f"immutable_module:{name}",
                "pass": ok,
                "detail": "ok" if ok else f"sha256 mismatch: {got} != {EXPECTED_SHA256[name]}",
            })
            if not ok:
                all_ok = False
        elif name in EXPECTED_PREFIX:
            pref_len, exp_sha = EXPECTED_PREFIX[name]
            got = _sha256_bytes(data[:pref_len]) if len(data) >= pref_len else "too_short"
            ok = (len(data) >= pref_len and got == exp_sha)
            checks.append({
                "name": f"immutable_prefix:{name}",
                "pass": ok,
                "detail": "ok" if ok else f"prefix sha256 mismatch: {got} != {exp_sha}",
            })
            if not ok:
                all_ok = False

        # Stage only the 4 contract modules, read-only
        dst = stage_code / name
        dst.write_bytes(data)
        os.chmod(dst, 0o444)

    os.chmod(stage_root, 0o555)
    os.chmod(stage_code, 0o555)
    os.chmod(stage_cwd, 0o555)
    return all_ok, checks, stage_code, stage_cwd


def run_single_worker(train, stage_code, stage_cwd, ref_sigs, worker_script, timeout_sec):
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    os.set_inheritable(in_r, True)
    os.set_inheritable(out_w, True)

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HOME": str(stage_cwd),
    }

    cmd = [
        sys.executable,
        str(worker_script),
        "--stage", str(stage_code),
        "--cwd", str(stage_cwd),
        "--in-fd", str(in_r),
        "--out-fd", str(out_w),
        "--uid", "65534",
        "--gid", "65534",
    ]

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(in_r, out_w),
        env=env,
        cwd=str(stage_cwd),
    )
    os.close(in_r)
    os.close(out_w)

    payload_bytes = pickle.dumps({"train": train, "ref_sigs": ref_sigs}, protocol=pickle.HIGHEST_PROTOCOL)

    # Feed input pipe in a helper thread to prevent deadlock on large trains
    def _writer():
        try:
            view = memoryview(payload_bytes)
            pos = 0
            while pos < len(view):
                n = os.write(in_w, view[pos:])
                if n <= 0:
                    break
                pos += n
        except OSError:
            pass
        finally:
            try:
                os.close(in_w)
            except OSError:
                pass

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()

    # Read output pipe in a helper thread
    out_buf = bytearray()
    def _reader():
        try:
            while True:
                chunk = os.read(out_r, 65536)
                if not chunk:
                    break
                out_buf.extend(chunk)
        except OSError:
            pass
        finally:
            try:
                os.close(out_r)
            except OSError:
                pass

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()

    timed_out = False
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout_b, stderr_b = proc.communicate()

    wt.join(timeout=2.0)
    rt.join(timeout=2.0)
    elapsed = time.perf_counter() - t0

    if timed_out:
        return {
            "ok": False,
            "error": f"worker timed out after {timeout_sec:.1f}s",
            "stdout_len": len(stdout_b),
            "stderr": stderr_b.decode("utf-8", errors="replace")[:1000],
            "elapsed": elapsed,
            "peak_rss_bytes": 0,
        }

    if len(out_buf) < 8:
        return {
            "ok": False,
            "error": f"worker exited rc={proc.returncode} without result payload",
            "stdout_len": len(stdout_b),
            "stderr": stderr_b.decode("utf-8", errors="replace")[:1000],
            "elapsed": elapsed,
            "peak_rss_bytes": 0,
        }

    msg_len = struct.unpack("<Q", out_buf[:8])[0]
    if len(out_buf) != 8 + msg_len:
        return {
            "ok": False,
            "error": f"truncated worker payload ({len(out_buf) - 8} != {msg_len})",
            "stdout_len": len(stdout_b),
            "stderr": stderr_b.decode("utf-8", errors="replace")[:1000],
            "elapsed": elapsed,
            "peak_rss_bytes": 0,
        }

    res = pickle.loads(bytes(out_buf[8:]))
    res["stdout_len"] = len(stdout_b)
    res["stderr"] = stderr_b.decode("utf-8", errors="replace")[:1000]
    res["elapsed"] = elapsed
    res["returncode"] = proc.returncode
    if stdout_b:
        res["ok"] = False
        prev = res.get("error") or ""
        res["error"] = (prev + f"\nnon-empty stdout ({len(stdout_b)} bytes): {stdout_b[:200]!r}").strip()
    return res


def _snapshot_nobody_tmp():
    found = set()
    for root_dir in ("/tmp", "/var/tmp"):
        if not os.path.isdir(root_dir):
            continue
        try:
            for entry in os.scandir(root_dir):
                try:
                    if entry.stat(follow_symlinks=False).st_uid == 65534:
                        found.add(entry.path)
                except OSError:
                    pass
        except OSError:
            pass
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    logs_dir = pathlib.Path(args.logs)
    logs_dir.mkdir(parents=True, exist_ok=True)
    worker_script = pathlib.Path(__file__).resolve().parent / "worker.py"

    mem_mon = MemoryMonitor(interval=0.2)
    mem_mon.start()

    cases = []
    families = {}
    summary = {}
    reward = 0.0

    try:
        # 1. File integrity & read-only staging
        integ_ok, integ_checks, stage_code, stage_cwd = check_integrity_and_stage(args.workspace, args.stage)
        for chk in integ_checks:
            cases.append({"family": "integrity_and_contract", **chk})

        if not integ_ok:
            families["integrity_and_contract"] = {"pass": False, "detail": "file integrity check failed"}
            _write_outputs(logs_dir, cases, families, summary, 0.0, time.perf_counter() - t_start)
            return

        ref_sigs = _compute_ref_sigs(stage_code)
        nobody_before = _snapshot_nobody_tmp()

        # 2. Generate all 24 independent trains deterministically in verifier process
        trains_and_truths = [generate_train(i) for i in range(len(SPECS))]

        # 3. Execute all 24 trains in isolated unprivileged fresh interpreters (2 workers for 2 CPU cores)
        train_results = [None] * len(SPECS)
        max_worker_rss = 0

        def _exec_idx(idx):
            train, _ = trains_and_truths[idx]
            return idx, run_single_worker(train, stage_code, stage_cwd, ref_sigs, worker_script, PER_SCAN_TIMEOUT_SEC)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_exec_idx, i) for i in range(len(SPECS))]
            for fut in as_completed(futs):
                idx, res = fut.result()
                train_results[idx] = res
                if res.get("peak_rss_bytes", 0) > max_worker_rss:
                    max_worker_rss = res["peak_rss_bytes"]

        # 4. Byte-for-byte replay determinism in a fresh interpreter
        replay_train, _ = trains_and_truths[REPLAY_INDEX]
        replay_res = run_single_worker(replay_train, stage_code, stage_cwd, ref_sigs, worker_script, PER_SCAN_TIMEOUT_SEC)
        if replay_res.get("peak_rss_bytes", 0) > max_worker_rss:
            max_worker_rss = replay_res["peak_rss_bytes"]

        nobody_after = _snapshot_nobody_tmp()
        new_nobody_files = sorted(nobody_after - nobody_before)
        no_disk_ok = (len(new_nobody_files) == 0)
        cases.append({
            "family": "integrity_and_contract",
            "name": "no_unprivileged_disk_output",
            "pass": no_disk_ok,
            "detail": "ok" if no_disk_ok else f"created files: {new_nobody_files[:5]}",
        })

        # Evaluate per-train execution & metrics
        all_exec_ok = no_disk_ok
        metrics_by_proto = {p: [] for p in PROTOCOLS}
        all_metrics = []

        for idx, res in enumerate(train_results):
            train, truth = trains_and_truths[idx]
            proto = truth["protocol"]
            fam = f"protocol_{proto}"
            if not res["ok"]:
                all_exec_ok = False
                cases.append({
                    "family": "integrity_and_contract",
                    "name": f"exec_train_{idx:02d}_{proto}",
                    "pass": False,
                    "detail": res.get("error", "unknown worker error"),
                    "elapsed_sec": round(res.get("elapsed", 0.0), 3),
                })
                cases.append({
                    "family": fam,
                    "name": f"train_{idx:02d}_{proto}",
                    "pass": False,
                    "detail": "execution failed",
                })
                continue

            cases.append({
                "family": "integrity_and_contract",
                "name": f"exec_train_{idx:02d}_{proto}",
                "pass": True,
                "counts": res.get("counts", {}),
                "elapsed_sec": round(res.get("elapsed", 0.0), 3),
            })

            Z_c64 = np.frombuffer(res["Z_bytes"], dtype=np.complex64).reshape(res["Z_shape"])
            p_f64 = np.frombuffer(res["p_bytes"], dtype=np.float64).reshape(res["p_shape"])
            m = evaluate_metrics(Z_c64, p_f64, train, truth)
            all_metrics.append(m)
            metrics_by_proto[proto].append(m)

            lim = LIMITS[proto]
            passed_metrics = {k: (m[k] <= lim[k]) for k in METRICS}
            train_pass = all(passed_metrics.values())
            cases.append({
                "family": fam,
                "name": f"train_{idx:02d}_{proto}",
                "pass": train_pass,
                "shape": list(truth["shape"]),
                "elapsed_sec": round(res.get("elapsed", 0.0), 3),
                "metrics": {k: round(m[k], 7) for k in METRICS},
                "limits": lim,
                "passed_metrics": passed_metrics,
                "E": round(m["E"], 7),
                "J": round(m["J"], 7),
            })

        # Replay determinism check
        ref_res = train_results[REPLAY_INDEX]
        replay_ok = (
            ref_res is not None
            and ref_res.get("ok", False)
            and replay_res.get("ok", False)
            and ref_res.get("Z_bytes") == replay_res.get("Z_bytes")
            and ref_res.get("p_bytes") == replay_res.get("p_bytes")
        )
        cases.append({
            "family": "determinism_and_resources",
            "name": f"byte_exact_replay_train_{REPLAY_INDEX:02d}",
            "pass": replay_ok,
            "detail": "exact byte match on Z (complex64) and p (float64)" if replay_ok else (
                replay_res.get("error") or "byte mismatch between fresh interpreter runs"
            ),
        })

        # Resource & runtime checks
        mem_mon.stop()
        total_elapsed = time.perf_counter() - t_start
        peak_ws = mem_mon.peak_working_set
        rss_ok = max_worker_rss < MAX_MEM_BYTES
        ws_ok = peak_ws < MAX_MEM_BYTES
        time_ok = total_elapsed <= MAX_TOTAL_SEC

        cases.append({
            "family": "determinism_and_resources",
            "name": "worker_peak_rss_under_3gib",
            "pass": rss_ok,
            "peak_rss_mib": round(max_worker_rss / (1024 * 1024), 2),
            "limit_mib": 3072.0,
        })
        cases.append({
            "family": "determinism_and_resources",
            "name": "container_working_set_under_3gib",
            "pass": ws_ok,
            "peak_working_set_mib": round(peak_ws / (1024 * 1024), 2),
            "limit_mib": 3072.0,
        })
        cases.append({
            "family": "determinism_and_resources",
            "name": "total_runtime_under_600s",
            "pass": time_ok,
            "elapsed_sec": round(total_elapsed, 3),
            "limit_sec": MAX_TOTAL_SEC,
        })

        # Protocol maxima & pooled means
        pooled_ok = False
        pooled_vals = {}
        if len(all_metrics) == len(SPECS):
            pooled_lim = LIMITS["pooled"]
            pooled_ok = True
            for k in METRICS:
                val = float(np.mean([m[k] for m in all_metrics]))
                pooled_vals[k] = val
                ok_k = val <= pooled_lim[k]
                if not ok_k:
                    pooled_ok = False
                cases.append({
                    "family": "pooled_quality",
                    "name": f"pooled_mean_{k}",
                    "pass": ok_k,
                    "value": round(val, 7),
                    "limit": pooled_lim[k],
                    "headroom_pct": round((1.0 - val / pooled_lim[k]) * 100.0, 2),
                })
        else:
            for k in METRICS:
                cases.append({
                    "family": "pooled_quality",
                    "name": f"pooled_mean_{k}",
                    "pass": False,
                    "detail": f"incomplete evaluation ({len(all_metrics)}/{len(SPECS)} trains succeeded)",
                })

        # Summarize per family
        for fam_name in (
            "integrity_and_contract",
            "determinism_and_resources",
            "protocol_staggered",
            "protocol_periodic",
            "protocol_late",
            "protocol_bursts",
            "pooled_quality",
        ):
            fam_cases = [c for c in cases if c["family"] == fam_name]
            n_tot = len(fam_cases)
            n_pass = sum(1 for c in fam_cases if c["pass"])
            fam_entry = {"total": n_tot, "pass": n_pass, "fail": n_tot - n_pass, "all_pass": (n_tot > 0 and n_pass == n_tot)}
            if fam_name.startswith("protocol_"):
                proto = fam_name.split("_", 1)[1]
                rows = metrics_by_proto[proto]
                if len(rows) == 6:
                    fam_entry["maxima"] = {k: round(float(np.max([r[k] for r in rows])), 7) for k in METRICS}
                    fam_entry["limits"] = LIMITS[proto]
                    fam_entry["headroom_pct"] = {
                        k: round((1.0 - fam_entry["maxima"][k] / LIMITS[proto][k]) * 100.0, 2) for k in METRICS
                    }
            elif fam_name == "pooled_quality" and pooled_vals:
                fam_entry["means"] = {k: round(pooled_vals[k], 7) for k in METRICS}
                fam_entry["limits"] = LIMITS["pooled"]
                fam_entry["headroom_pct"] = {
                    k: round((1.0 - pooled_vals[k] / LIMITS["pooled"][k]) * 100.0, 2) for k in METRICS
                }
            families[fam_name] = fam_entry

        summary = {
            "total_elapsed_sec": round(total_elapsed, 3),
            "max_worker_rss_mib": round(max_worker_rss / (1024 * 1024), 2),
            "peak_working_set_mib": round(peak_ws / (1024 * 1024), 2),
            "trains_evaluated": len(all_metrics),
            "replay_exact": replay_ok,
        }

        all_passed = all(c["pass"] for c in cases) and len(all_metrics) == len(SPECS)
        reward = 1.0 if all_passed else 0.0
    except Exception as exc:
        mem_mon.stop()
        cases.append({
            "family": "integrity_and_contract",
            "name": "verifier_internal",
            "pass": False,
            "detail": f"{type(exc).__name__}: {exc}",
        })
        reward = 0.0
    finally:
        mem_mon.stop()

    _write_outputs(logs_dir, cases, families, summary, reward, time.perf_counter() - t_start)


def _write_outputs(logs_dir, cases, families, summary, reward, elapsed):
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    report = {
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "summary": summary,
        "cases": cases,
    }
    (logs_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (logs_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
