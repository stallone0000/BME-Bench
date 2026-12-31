"""Independent blind verifier for the wearable auditory EEG receiver task."""
import ast
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import torch

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from frozen_circuit import DualBlock as FrozenDualBlock
from workloads import CEILINGS, REGIMES, build_probe_suite, build_scored_suite

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
EDIT_MARKER = b"    # Editable receiver starts here\n"
RSS_LIMIT_KIB = 1536 * 1024  # 1536 MiB on Linux (ru_maxrss is in KiB)
PROBE_TIMEOUT_SEC = 90.0
SCORED_TIMEOUT_SEC = 480.0
SERIALIZE_ALLOWANCE_BYTES = 4096
MEAN_AGREE_TOL = 1e-8
REPEAT_AGREE_TOL = 1e-10
TRACE_LIMIT = 32.0
FROZEN_NAMES = {
    "Charge",
    "Pulse",
    "Filter",
    "conv",
    "Gate",
    "Local",
    "Guide",
    "Coactivity",
}


class VerifierRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        entry = {
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
        }
        if extra:
            entry.update(extra)
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        return bool(passed)

    def summary(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["pass"])
        failed = total - passed
        return {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": self.families,
            "cases": self.cases,
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_integrity_and_anti_bypass(rec: VerifierRecorder) -> bool:
    fam = "integrity_and_anti_bypass"
    frozen_receive = (TESTS_DIR / "frozen_receive.py").read_bytes()
    frozen_circuit = (TESTS_DIR / "frozen_circuit.py").read_bytes()

    ws_receive_path = WORKSPACE / "receive.py"
    ws_circuit_path = WORKSPACE / "circuit.py"

    ok = True
    if not ws_receive_path.is_file():
        ok &= rec.record(fam, "receive_py_frozen_exact", False, "Missing /workspace/receive.py")
    else:
        ws_receive = ws_receive_path.read_bytes()
        match = ws_receive == frozen_receive
        ok &= rec.record(
            fam,
            "receive_py_frozen_exact",
            match,
            "Exact byte match" if match else f"SHA mismatch: {_sha256_bytes(ws_receive)}",
        )

    if not ws_circuit_path.is_file():
        ok &= rec.record(fam, "circuit_py_frozen_prefix", False, "Missing /workspace/circuit.py")
        ok &= rec.record(fam, "circuit_py_no_instrument_tamper", False, "Missing /workspace/circuit.py")
        return False

    ws_circuit = ws_circuit_path.read_bytes()
    f_idx = frozen_circuit.find(EDIT_MARKER)
    assert f_idx != -1, "Frozen circuit missing edit marker"
    expected_prefix = frozen_circuit[: f_idx + len(EDIT_MARKER)]
    prefix_ok = ws_circuit.startswith(expected_prefix)
    ok &= rec.record(
        fam,
        "circuit_py_frozen_prefix",
        prefix_ok,
        "Frozen prefix and edit marker intact" if prefix_ok else "Modified above edit marker or marker removed",
    )

    # AST check: ensure frozen classes and DualBlock.forward/observe are not redefined/monkey-patched below marker
    tamper_issues = []
    try:
        src_text = ws_circuit.decode("utf-8")
        tree = ast.parse(src_text)
        marker_line = expected_prefix.decode("utf-8").count("\n")
        for node in tree.body:
            if getattr(node, "lineno", 0) > marker_line:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name in FROZEN_NAMES or node.name == "DualBlock":
                        tamper_issues.append(f"Redefined {node.name} at line {node.lineno}")
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name) and (tgt.id in FROZEN_NAMES or tgt.id == "DualBlock"):
                            tamper_issues.append(f"Rebound {tgt.id} at line {node.lineno}")
                        elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                            if tgt.value.id in FROZEN_NAMES or (
                                tgt.value.id == "DualBlock" and tgt.attr in ("forward", "observe", "__init__")
                            ):
                                tamper_issues.append(f"Patched {tgt.value.id}.{tgt.attr} at line {node.lineno}")
        # Also verify inside DualBlock class body that forward/observe/__init__ are not overridden below marker
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DualBlock":
                for item in node.body:
                    if getattr(item, "lineno", 0) > marker_line:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in (
                            "__init__",
                            "forward",
                            "observe",
                        ):
                            tamper_issues.append(f"Overrode DualBlock.{item.name} at line {item.lineno}")
    except Exception as exc:
        tamper_issues.append(f"AST parse error: {exc}")

    ok &= rec.record(
        fam,
        "circuit_py_no_instrument_tamper",
        len(tamper_issues) == 0,
        "No frozen instrument tampering detected" if not tamper_issues else "; ".join(tamper_issues),
    )
    return ok


def run_receiver_subprocess(batch_dir: Path, timeout_sec: float):
    """Run /workspace/receive.py in an isolated subprocess and measure wall time + Linux peak RSS."""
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
    # Remove proxy vars just in case
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)

    out_file = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    err_file = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    out_path, err_path = Path(out_file.name), Path(err_file.name)
    t0 = time.monotonic()
    timed_out = False
    exit_code = -1
    peak_rss_kib = 0

    try:
        proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "receive.py"), str(batch_dir)],
            cwd=str(WORKSPACE),
            env=env,
            stdout=out_file,
            stderr=err_file,
            start_new_session=True,
        )
        out_file.close()
        err_file.close()

        while True:
            wpid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if wpid == proc.pid:
                peak_rss_kib = int(rusage.ru_maxrss)
                if os.WIFEXITED(status):
                    exit_code = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    exit_code = -os.WTERMSIG(status)
                break
            if time.monotonic() - t0 > timeout_sec:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, rusage = os.wait4(proc.pid, 0)
                peak_rss_kib = int(rusage.ru_maxrss)
                exit_code = -9
                break
            time.sleep(0.05)

        elapsed = time.monotonic() - t0
        stdout_tail = out_path.read_bytes()[-1500:].decode("utf-8", errors="replace")
        stderr_tail = err_path.read_bytes()[-1500:].decode("utf-8", errors="replace")
        return {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "elapsed_sec": elapsed,
            "peak_rss_kib": peak_rss_kib,
            "peak_rss_mib": peak_rss_kib / 1024.0,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }
    finally:
        for p in (out_path, err_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def validate_output_files(npz_path: Path, N: int):
    """Validate serialized output files and return (ok, detail, mean, healthy, paths)."""
    health_path = npz_path.with_suffix(".health.npy")
    paths_path = npz_path.with_suffix(".npy")
    if not health_path.is_file() or not paths_path.is_file():
        return False, f"Missing output files for {npz_path.name}", None, None, None

    max_health_bytes = N * 64 * 8 + SERIALIZE_ALLOWANCE_BYTES
    max_paths_bytes = 9 * N * 8 * 8 + SERIALIZE_ALLOWANCE_BYTES
    h_size = health_path.stat().st_size
    p_size = paths_path.stat().st_size
    if h_size > max_health_bytes:
        return False, f"{health_path.name} size {h_size} > limit {max_health_bytes}", None, None, None
    if p_size > max_paths_bytes:
        return False, f"{paths_path.name} size {p_size} > limit {max_paths_bytes}", None, None, None

    try:
        healthy = np.load(health_path, allow_pickle=False)
        stacked = np.load(paths_path, allow_pickle=False)
    except Exception as exc:
        return False, f"Failed allow_pickle=False load for {npz_path.name}: {exc}", None, None, None

    if not isinstance(healthy, np.ndarray) or healthy.dtype != np.float64 or healthy.shape != (N, 64):
        return False, f"Invalid healthy array dtype/shape for {npz_path.name}", None, None, None
    if not isinstance(stacked, np.ndarray) or stacked.dtype != np.float64 or stacked.shape != (9, N, 8):
        return False, f"Invalid paths array dtype/shape for {npz_path.name}", None, None, None

    mean = stacked[0]
    paths = stacked[1:]
    if not np.isfinite(healthy).all():
        return False, f"Non-finite values in healthy for {npz_path.name}", None, None, None
    if not np.isfinite(stacked).all():
        return False, f"Non-finite values in mean/paths for {npz_path.name}", None, None, None
    if float(np.min(healthy)) < 0.0 or float(np.max(healthy)) > 1.0:
        return False, f"healthy out of [0,1] for {npz_path.name}", None, None, None
    if float(np.max(np.abs(stacked))) > TRACE_LIMIT:
        return False, f"mean/paths exceed [-32,32] uV for {npz_path.name}", None, None, None

    mean_err = float(np.max(np.abs(paths.mean(axis=0) - mean)))
    if mean_err > MEAN_AGREE_TOL:
        return False, f"paths mean disagrees with mean by {mean_err:.3e} > 1e-8", None, None, None

    return True, f"ok (mean_err={mean_err:.2e})", mean, healthy, paths


def check_paths_permutation_equal(paths_a: np.ndarray, paths_b: np.ndarray, tol: float) -> tuple[bool, float]:
    """Exact check whether there exists a permutation of 8 paths agreeing elementwise within tol."""
    diff_mat = np.max(np.abs(paths_a[:, None, :, :] - paths_b[None, :, :, :]), axis=(2, 3))
    adj = (diff_mat <= tol).astype(np.int8)
    perm = maximum_bipartite_matching(csr_matrix(adj), perm_type="column")
    if np.all(perm >= 0):
        matched_max = float(max(diff_mat[i, perm[i]] for i in range(8)))
        return True, matched_max
    min_possible = float(np.max(np.min(diff_mat, axis=1)))
    return False, min_possible


def _score_recording_worker(args):
    """Worker process for evaluating a chunk of recordings with 1 torch thread per worker."""
    torch.set_num_threads(1)
    block = FrozenDualBlock()
    out = []
    for regime, mean, healthy, paths, montage, truth in args:
        sc = score_recording(mean, healthy, paths, montage, truth, block)
        out.append((regime, sc))
    return out


def score_recording(mean: np.ndarray, healthy: np.ndarray, paths: np.ndarray, montage: np.ndarray, truth: dict, block: FrozenDualBlock) -> dict:
    """Compute exact 6 scalar losses (F, M, C, E, S, U) strictly per CONTRACT.md."""
    X_true = truth["X"]
    S_true = truth["S"]
    N = len(X_true)

    intact = S_true == 0
    faulty = S_true != 0
    onset = np.zeros((N, 64), dtype=bool)
    for c in range(64):
        s = S_true[:, c]
        for t in range(1, N):
            if s[t - 1] == 0 and s[t] != 0:
                end_t = min(N, t + 6)
                for tt in range(t, end_t):
                    if s[tt] != 0:
                        onset[tt, c] = True
                    else:
                        break

    W = float(np.mean((1.0 - healthy[intact]) ** 2))
    D = float(np.mean(healthy[faulty] ** 2))
    A = float(np.mean(healthy[onset] ** 2))
    F = 0.85 * W + 0.15 * D
    M = 0.5 * D + 0.5 * A

    X_crop = X_true[64 : N - 64, :8]
    mean_crop = mean[64 : N - 64, :]
    paths_crop = paths[:, 64 : N - 64, :]
    C = float(np.mean(np.abs(mean_crop - X_crop)))

    all_p = np.concatenate([X_crop[None, :, :], paths_crop], axis=0)
    with torch.no_grad():
        ent, spk, poo = block.observe(
            torch.tensor(all_p, dtype=torch.float32),
            torch.tensor(montage, dtype=torch.float32),
        )
    n_win = ent.shape[0] // 9
    ent64 = ent.double().numpy().reshape(9, n_win, 8, 5)
    spk64 = spk.double().numpy().reshape(9, n_win, 4, 8, 128)
    poo64 = poo.double().numpy().reshape(9, n_win, 4, 8, 104)

    E = float(np.mean(np.abs(ent64[1:].mean(axis=0) - ent64[0])))
    S = float(np.mean((spk64[1:].mean(axis=0) - spk64[0]) ** 2))
    U = float(np.mean((poo64[1:].mean(axis=0) - poo64[0]) ** 2))
    return {"F": F, "M": M, "C": C, "E": E, "S": S, "U": U}


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rec = VerifierRecorder()
    resources = {}
    metrics_report = {}

    tmp_root = Path(tempfile.mkdtemp(prefix="bme211_verify_"))
    try:
        # 1. Integrity & anti-bypass checks
        integrity_ok = check_integrity_and_anti_bypass(rec)

        # 2. Short interface probes & determinism (separate process, 90s, <= 1536 MiB RSS)
        fam_probe = "interface_probes_and_determinism"
        probe_dir = tmp_root / "probes"
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_suite = build_probe_suite(seed=211001)
        for fname, _N, payload in probe_suite:
            np.savez(probe_dir / fname, **payload)

        if integrity_ok:
            p_run = run_receiver_subprocess(probe_dir, PROBE_TIMEOUT_SEC)
        else:
            p_run = {"exit_code": -1, "timed_out": False, "elapsed_sec": 0.0, "peak_rss_kib": 0, "peak_rss_mib": 0.0, "stderr_tail": "skipped due to integrity failure"}
        resources["probes"] = {
            "elapsed_sec": round(p_run["elapsed_sec"], 3),
            "peak_rss_mib": round(p_run["peak_rss_mib"], 2),
            "exit_code": p_run["exit_code"],
            "timed_out": p_run["timed_out"],
        }

        probe_proc_ok = (
            integrity_ok
            and (not p_run["timed_out"])
            and (p_run["exit_code"] == 0)
            and (p_run["elapsed_sec"] <= PROBE_TIMEOUT_SEC)
        )
        rec.record(
            fam_probe,
            "probes_exit_and_timeout",
            probe_proc_ok,
            f"rc={p_run['exit_code']} time={p_run['elapsed_sec']:.2f}s timed_out={p_run['timed_out']}"
            + (f" err={p_run['stderr_tail'][-300:]}" if not probe_proc_ok else ""),
        )
        probe_rss_ok = integrity_ok and (p_run["peak_rss_kib"] <= RSS_LIMIT_KIB)
        rec.record(
            fam_probe,
            "probes_peak_rss_limit",
            probe_rss_ok,
            f"peak_rss={p_run['peak_rss_mib']:.2f} MiB <= 1536 MiB",
        )

        probe_outputs = {}
        for fname, N_p, _payload in probe_suite:
            if probe_proc_ok:
                ok_f, det_f, mean_p, health_p, paths_p = validate_output_files(probe_dir / fname, N_p)
                rec.record(fam_probe, f"probe_contract_{fname}", ok_f, det_f)
                if ok_f:
                    probe_outputs[fname] = (mean_p, health_p, paths_p)
            else:
                rec.record(fam_probe, f"probe_contract_{fname}", False, "probe subprocess failed")

        # Repeatability / determinism check between probe_02 and probe_03
        if "probe_02_n256_d08.npz" in probe_outputs and "probe_03_n256_d08_rep.npz" in probe_outputs:
            m2, h2, p2 = probe_outputs["probe_02_n256_d08.npz"]
            m3, h3, p3 = probe_outputs["probe_03_n256_d08_rep.npz"]
            dm = float(np.max(np.abs(m2 - m3)))
            dh = float(np.max(np.abs(h2 - h3)))
            perm_ok, dp = check_paths_permutation_equal(p2, p3, REPEAT_AGREE_TOL)
            det_ok = (dm <= REPEAT_AGREE_TOL) and (dh <= REPEAT_AGREE_TOL) and perm_ok
            rec.record(
                fam_probe,
                "probe_repeat_determinism",
                det_ok,
                f"max_dmean={dm:.2e} max_dhealth={dh:.2e} max_dpaths={dp:.2e} perm_ok={perm_ok}",
            )
        else:
            rec.record(fam_probe, "probe_repeat_determinism", False, "missing repeated probe outputs")

        # Clean probe dir before running scored batch
        shutil.rmtree(probe_dir, ignore_errors=True)

        # 3. Scored batch (60 recordings, separate process, 480s, <= 1536 MiB RSS)
        fam_scored = "scored_batch_execution_and_contracts"
        scored_dir = tmp_root / "scored"
        scored_dir.mkdir(parents=True, exist_ok=True)
        scored_suite = build_scored_suite(seed=211777)
        # Write ONLY input records (.npz); ground truth stays strictly in verifier memory!
        for fname, _regime, _idx, payload, _truth in scored_suite:
            np.savez(scored_dir / fname, **payload)

        if integrity_ok:
            s_run = run_receiver_subprocess(scored_dir, SCORED_TIMEOUT_SEC)
        else:
            s_run = {"exit_code": -1, "timed_out": False, "elapsed_sec": 0.0, "peak_rss_kib": 0, "peak_rss_mib": 0.0, "stderr_tail": "skipped due to integrity failure"}
        resources["scored"] = {
            "elapsed_sec": round(s_run["elapsed_sec"], 3),
            "peak_rss_mib": round(s_run["peak_rss_mib"], 2),
            "exit_code": s_run["exit_code"],
            "timed_out": s_run["timed_out"],
        }

        scored_proc_ok = (
            integrity_ok
            and (not s_run["timed_out"])
            and (s_run["exit_code"] == 0)
            and (s_run["elapsed_sec"] <= SCORED_TIMEOUT_SEC)
        )
        rec.record(
            fam_scored,
            "scored_exit_and_timeout",
            scored_proc_ok,
            f"rc={s_run['exit_code']} time={s_run['elapsed_sec']:.2f}s timed_out={s_run['timed_out']}"
            + (f" err={s_run['stderr_tail'][-300:]}" if not scored_proc_ok else ""),
        )
        scored_rss_ok = integrity_ok and (s_run["peak_rss_kib"] <= RSS_LIMIT_KIB)
        rec.record(
            fam_scored,
            "scored_peak_rss_limit",
            scored_rss_ok,
            f"peak_rss={s_run['peak_rss_mib']:.2f} MiB <= 1536 MiB",
        )

        # Validate all 60 scored output arrays & evaluate through independent FrozenDualBlock
        per_regime_scores = {reg: [] for reg in REGIMES}
        all_contracts_ok = True
        contract_fail_msgs = []
        valid_items = []

        if scored_proc_ok:
            for fname, regime, _rec_i, payload, truth in scored_suite:
                ok_f, det_f, mean_s, health_s, paths_s = validate_output_files(scored_dir / fname, 1536)
                if not ok_f:
                    all_contracts_ok = False
                    contract_fail_msgs.append(det_f)
                else:
                    valid_items.append((regime, mean_s, health_s, paths_s, payload["montage"], truth))
            if valid_items:
                mid = len(valid_items) // 2
                chunks = [c for c in (valid_items[:mid], valid_items[mid:]) if c]
                with ProcessPoolExecutor(max_workers=min(2, len(chunks))) as ex:
                    for chunk_res in ex.map(_score_recording_worker, chunks):
                        for regime, sc in chunk_res:
                            per_regime_scores[regime].append(sc)
        else:
            all_contracts_ok = False
            contract_fail_msgs.append("scored subprocess failed")

        rec.record(
            fam_scored,
            "scored_60_array_contracts",
            all_contracts_ok,
            "All 60 recordings passed array/bounds/serialization/mean contracts"
            if all_contracts_ok
            else "; ".join(contract_fail_msgs[:5]),
        )

        # 4. Evaluate 6 regimes x 6 losses + Pooled x 6 losses (42 unrounded inclusive comparisons)
        loss_keys = ["F", "M", "C", "E", "S", "U"]
        regime_means = {}
        for regime in REGIMES:
            fam_reg = "regime_" + regime.lower().replace(" ", "_")
            rows = per_regime_scores[regime]
            if len(rows) == 10 and all_contracts_ok:
                rmean = {k: float(np.mean([r[k] for r in rows])) for k in loss_keys}
                regime_means[regime] = rmean
                metrics_report[regime] = {}
                for k in loss_keys:
                    val = rmean[k]
                    lim = CEILINGS[regime][k]
                    headroom = (lim - val) / lim
                    metrics_report[regime][k] = {
                        "value": val,
                        "limit": lim,
                        "headroom_pct": round(100.0 * headroom, 2),
                    }
                    rec.record(
                        fam_reg,
                        f"{fam_reg}_{k}",
                        val <= lim,
                        f"{k}={val:.6f} <= {lim:.4f} (headroom={100.0 * headroom:.1f}%)",
                        {"value": val, "limit": lim},
                    )
            else:
                for k in loss_keys:
                    rec.record(
                        fam_reg,
                        f"{fam_reg}_{k}",
                        False,
                        f"Unavailable (valid recordings={len(rows)}/10)",
                    )

        fam_pooled = "pooled_acceptance"
        if len(regime_means) == len(REGIMES) and all_contracts_ok:
            metrics_report["Pooled"] = {}
            for k in loss_keys:
                val = float(np.mean([regime_means[reg][k] for reg in REGIMES]))
                lim = CEILINGS["Pooled"][k]
                headroom = (lim - val) / lim
                metrics_report["Pooled"][k] = {
                    "value": val,
                    "limit": lim,
                    "headroom_pct": round(100.0 * headroom, 2),
                }
                rec.record(
                    fam_pooled,
                    f"pooled_{k}",
                    val <= lim,
                    f"{k}={val:.6f} <= {lim:.4f} (headroom={100.0 * headroom:.1f}%)",
                    {"value": val, "limit": lim},
                )
        else:
            for k in loss_keys:
                rec.record(fam_pooled, f"pooled_{k}", False, "Unavailable due to prior failure")

    except Exception:
        rec.record("verifier_internal", "unexpected_exception", False, traceback.format_exc()[-1000:])
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    summary = rec.summary()
    summary["resources"] = resources
    summary["metrics"] = metrics_report
    all_pass = (summary["counts"]["fail"] == 0) and (summary["counts"]["total"] > 0)
    reward = 1.0 if all_pass else 0.0

    (LOG_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(
        f"Verification complete: reward={reward} pass={summary['counts']['pass']}/{summary['counts']['total']} fail={summary['counts']['fail']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
