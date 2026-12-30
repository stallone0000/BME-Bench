#!/usr/bin/env python3
"""Hidden verifier for streaming chest phantom recovery."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Enforce single-threaded BLAS/OMP before numerical imports
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from phantom import build_specs, generate_session
from worker import infer
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


BASE_SEED = 1311096215
MAX_FILE_BYTES = 1048576
MAX_RSS_KIB = 3 * 1024 * 1024  # Strictly below 3 GiB
MIN_SEPARATION_MS = 450.0
PROTECTED_FILES = ("__init__.py", "equations.py", "ode_params.py", "readout.py")
EDITABLE_FILES = ("decoder.py", "ODE_solver.py")
ALL_NET_FILES = PROTECTED_FILES + EDITABLE_FILES

AXES = ("R", "RR", "T", "Wave", "Cycle", "Peak")
LIMITS = json.loads(Path(__file__).with_name("limits.json").read_text())


def check_source_integrity(workspace: Path, ref_nets_dir: Path, staged_dir: Path):
    """Verify source rules strictly per CONTRACT.md and stage ONLY allowed modules."""
    nets_dir = workspace / "nets"
    checks = []
    ok_all = True

    def record(name, passed, detail):
        nonlocal ok_all
        if not passed:
            ok_all = False
        checks.append({"name": name, "passed": passed, "detail": detail})

    for fname in ALL_NET_FILES:
        fpath = nets_dir / fname
        exists = fpath.exists()
        not_link = not fpath.is_symlink()
        is_reg = fpath.is_file()
        size = fpath.stat().st_size if (exists and not_link and is_reg) else -1
        passed = exists and not_link and is_reg and (0 <= size <= MAX_FILE_BYTES)
        record(
            f"regular_file_and_size:{fname}",
            passed,
            f"exists={exists} not_link={not_link} is_file={is_reg} size={size}",
        )

    for fname in PROTECTED_FILES:
        fpath = nets_dir / fname
        rpath = ref_nets_dir / fname
        if fpath.is_file() and not fpath.is_symlink() and fpath.stat().st_size <= MAX_FILE_BYTES:
            b_ws = fpath.read_bytes()
            b_ref = rpath.read_bytes()
            h_ws = hashlib.sha256(b_ws).hexdigest()
            h_ref = hashlib.sha256(b_ref).hexdigest()
            passed = (b_ws == b_ref)
            record(f"protected_unchanged:{fname}", passed, f"sha256={h_ws[:16]} expected={h_ref[:16]}")
        else:
            record(f"protected_unchanged:{fname}", False, "missing or non-regular")

    for fname in EDITABLE_FILES:
        fpath = nets_dir / fname
        rpath = ref_nets_dir / fname
        if fpath.is_file() and not fpath.is_symlink() and fpath.stat().st_size <= MAX_FILE_BYTES:
            b_ws = fpath.read_bytes()
            b_ref = rpath.read_bytes()
            idx = b_ref.index(b"# EDIT BELOW")
            end_nl = b_ref.index(b"\n", idx) + 1
            prefix_nl = b_ref[:end_nl]
            passed = b_ws.startswith(prefix_nl)
            record(
                f"marker_prefix_preserved:{fname}",
                passed,
                f"prefix_bytes={len(prefix_nl)} matched={passed}",
            )
        else:
            record(f"marker_prefix_preserved:{fname}", False, "missing or non-regular")

    if ok_all:
        staged_nets = staged_dir / "nets"
        staged_nets.mkdir(parents=True, exist_ok=True)
        for fname in PROTECTED_FILES:
            shutil.copyfile(ref_nets_dir / fname, staged_nets / fname)
        for fname in EDITABLE_FILES:
            shutil.copyfile(nets_dir / fname, staged_nets / fname)

    return ok_all, checks


def evaluate_session_metrics(est_full, true_full, total_n, z_est, z_true, assemble_fn):
    """Compute the 6 session errors per CONTRACT.md."""
    r_est = est_full[:, 0]
    r_true = true_full[:, 0]
    w_est, t_est = assemble_fn(r_est, z_est, total_n)
    w_true, t_true = assemble_fn(r_true, z_true, total_n)

    dr = r_est - r_true
    r_err = float(5.0 * np.mean(np.abs(dr)))
    rr_err = float(5.0 * np.mean(np.abs(np.diff(dr))))
    t_err = float(5.0 * np.mean(np.abs(t_est - t_true)))
    wave_err = float(np.sqrt(np.mean((w_est - w_true) ** 2)))
    cycle_err = float(np.sqrt(np.mean((z_est - z_true) ** 2)))
    peak_rel = np.abs(z_est.max(axis=1) / z_true.max(axis=1) - 1.0)
    peak_err = float(np.mean(np.sort(peak_rel)[-8:]))

    return {
        "R": r_err,
        "RR": rr_err,
        "T": t_err,
        "Wave": wave_err,
        "Cycle": cycle_err,
        "Peak": peak_err,
    }


def write_outputs(out_dir: Path, payload: dict, reward: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    res_tmp = out_dir / "results.json.tmp"
    rew_tmp = out_dir / "reward.txt.tmp"
    res_tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    rew_tmp.write_text(f"{reward:.1f}\n", encoding="utf-8")
    os.replace(res_tmp, out_dir / "results.json")
    os.replace(rew_tmp, out_dir / "reward.txt")


# Process.start polls all outstanding children during cleanup. A competing
# join must not read the same fork-server status pipe at the same time.
# Serialize only process bookkeeping. Acquisition and inference stay parallel.
_process_lock = Lock()


def run_session(ctx, staged, empty, kernel, epochs):
    # Fork from a clean server that has never loaded the simulator or truth.
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=infer, args=(staged, empty, child))
    with _process_lock:
        proc.start()
    child.close()
    rows = []
    offset = 0
    try:
        parent.send((kernel, len(epochs)))
        for ep in epochs:
            n, count = ep["N"], ep["count"]
            parent.send((ep["radar"], ep["quiet"], count))
            data = parent.recv_bytes(1024)
            if not data.startswith(b"=") or len(data) != 1 + count * 24:
                raise ValueError(data.decode(errors="replace"))
            beats = np.frombuffer(data[1:], dtype=np.float64).reshape(count, 3).copy()
            if not np.isfinite(beats).all() or not (np.all(beats[:, 0] >= 0) and
                    np.all(beats[:, 0] < n) and np.all(np.abs(beats[:, 1:]) <= 1)):
                raise ValueError("Invalid coordinates")
            beats[:, 0] += offset
            rows.append(beats)
            offset += n
        rss = int.from_bytes(parent.recv_bytes(8), "little")
        with _process_lock:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker exited with status {proc.exitcode}")
        return np.vstack(rows), rss
    finally:
        parent.close()
        with _process_lock:
            if proc.is_alive():
                proc.kill()
            proc.join()
            proc.close()


def main():
    from ref_nets.readout import cycles, assemble
    t_start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()
    workspace = Path(args.workspace)
    out_dir = Path(args.out_dir)
    ref_nets_dir = Path(__file__).resolve().parent / "ref_nets"
    tmp_root = Path(tempfile.mkdtemp())
    try:
        staged = tmp_root / "staged"
        empty = tmp_root / "run"
        empty.mkdir()
        cases = []
        families_summary = {}

        def record(group, checks):
            cases.extend(dict(c, family=group) for c in checks)
            passed = sum(c["passed"] for c in checks)
            families_summary[group] = {"pass": passed, "fail": len(checks) - passed,
                                       "passed": passed == len(checks)}

        src_ok, checks = check_source_integrity(workspace, ref_nets_dir, staged)
        record("source_integrity", checks)
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["torch", "scipy.signal", "scipy.ndimage", "scipy.optimize"])
        specs = build_specs(BASE_SEED)
        session_preds = [None] * len(specs)
        session_truth = [None] * len(specs)
        session_total_n = [0] * len(specs)
        session_errors_msg = ["Skipped after interface or integrity failure"] * len(specs)
        session_rss = [0] * len(specs)
        session_sep_ok = [False] * len(specs)
        session_min_sep = [0.] * len(specs)

        def evaluate(spec):
            sid = spec.session_id
            kernel, epochs = generate_session(spec)
            try:
                pred, rss = run_session(ctx, staged, empty, kernel, epochs)
                session_rss[sid] = rss
                if rss >= MAX_RSS_KIB:
                    raise ValueError("Peak RSS exceeds budget")
                offset, truth = 0, []
                for ep in epochs:
                    truth.append(ep["truth"] + np.array([offset, 0, 0]))
                    offset += ep["N"]
                session_truth[sid] = np.vstack(truth)
                session_total_n[sid] = offset
                session_preds[sid] = pred
                session_min_sep[sid] = float(5 * np.min(np.diff(pred[:, 0])))
                session_sep_ok[sid] = session_min_sep[sid] >= MIN_SEPARATION_MS
                session_errors_msg[sid] = ""
            except (ValueError, RuntimeError, OSError, EOFError) as exc:
                session_errors_msg[sid] = repr(exc)

        if src_ok:
            evaluate(specs[0])
        pred0 = session_preds[0]
        replay_ok = prefix_ok = False
        replay_rss = 0
        if pred0 is not None:
            kernel, epochs = generate_session(specs[0])
            try:
                replay, replay_rss = run_session(ctx, staged, empty, kernel, epochs)
                replay_ok = bool(np.max(np.abs(pred0 - replay)) <= 1e-12)
                first, prefix_rss = run_session(ctx, staged, empty, kernel, epochs[:1])
                replay_rss = max(replay_rss, prefix_rss)
                prefix_ok = bool(np.max(np.abs(pred0[:12] - first)) <= 1e-12)
            except (ValueError, RuntimeError, OSError, EOFError):
                pass
            with ThreadPoolExecutor(max_workers=2 if session_rss[0] < 1200 * 1024 else 1) as pool:
                list(pool.map(evaluate, specs[1:]))
        max_rss_kib = max(replay_rss, max(session_rss))
        record("interface_and_determinism", [
            dict(name="interface", passed=pred0 is not None, detail=session_errors_msg[0]),
            dict(name="deterministic_replay", passed=replay_ok, detail="session replay within 1e-12"),
            dict(name="causal_zero_lookahead", passed=prefix_ok, detail="prefix replay within 1e-12"),
        ])

        # Independent oscillator rows share a batch. Waveform assembly stays per session.
        session_metrics = [None] * len(specs)
        valid = [i for i, pred in enumerate(session_preds) if pred is not None]
        if valid:
            ze = cycles(np.vstack([session_preds[i] for i in valid])).reshape(-1, 48, 200)
            zt = cycles(np.vstack([session_truth[i] for i in valid])).reshape(-1, 48, 200)
            for i, sid in enumerate(valid):
                session_metrics[sid] = evaluate_session_metrics(
                    session_preds[sid], session_truth[sid], session_total_n[sid], ze[i], zt[i], assemble)
        # 3. Separation, coordinate validity, and memory budget summary
        valid_count = sum(1 for sid in range(160) if session_preds[sid] is not None)
        sep_pass_count = sum(1 for sid in range(160) if session_preds[sid] is not None and session_sep_ok[sid])
        mem_pass_count = sum(1 for sid in range(160) if session_preds[sid] is not None and session_rss[sid] < MAX_RSS_KIB)
        min_sep_overall = min((session_min_sep[sid] for sid in range(160) if session_preds[sid] is not None), default=0.0)

        sep_mem_checks = [
            {
                "name": "all_160_sessions_valid",
                "passed": valid_count == 160,
                "detail": f"{valid_count}/160 valid"
                + ("" if valid_count == 160 else f"; first_error={next(m for m in session_errors_msg if m)}"),
            },
            {
                "name": "adjacent_r_separation_ge_450ms",
                "passed": sep_pass_count == 160,
                "detail": f"{sep_pass_count}/160 passed; min_sep_ms={min_sep_overall:.3f}",
            },
            {
                "name": "peak_rss_below_3gib",
                "passed": (mem_pass_count == 160) and (max_rss_kib < MAX_RSS_KIB),
                "detail": f"max_rss_mib={max_rss_kib / 1024.0:.2f} limit=3072.0",
            },
        ]
        for c in sep_mem_checks:
            cases.append({"family": "separation_and_memory", **c})
        families_summary["separation_and_memory"] = {
            "pass": sum(1 for c in sep_mem_checks if c["passed"]),
            "fail": sum(1 for c in sep_mem_checks if not c["passed"]),
            "passed": all(c["passed"] for c in sep_mem_checks),
        }

        # Build regime index lists
        regime_indices = {name: [] for name in LIMITS}
        for spec in specs:
            sid = spec.session_id
            regime_indices[spec.family].append(sid)
            regime_indices[spec.interference].append(sid)
            regime_indices[spec.pacing].append(sid)
            regime_indices[f"{spec.pacing} {spec.interference.lower()}"].append(sid)
            regime_indices["Pooled"].append(sid)

        for regime, sids in regime_indices.items():
            all_present = all(session_metrics[sid] is not None for sid in sids)
            reg_pass = 0
            reg_fail = 0
            reg_means = {}
            reg_headroom = {}
            for axis in AXES:
                limit = LIMITS[regime][axis]
                if all_present:
                    val = float(np.mean([session_metrics[sid][axis] for sid in sids]))
                    ok = bool(np.isfinite(val) and (val <= limit))
                    headroom_pct = float((limit - val) / limit * 100.0)
                    reg_means[axis] = val
                    reg_headroom[axis] = round(headroom_pct, 2)
                    detail = f"mean={val:.6f} limit={limit:.6f} headroom={headroom_pct:+.2f}%"
                else:
                    ok = False
                    reg_means[axis] = None
                    reg_headroom[axis] = None
                    detail = f"missing sessions in regime ({sum(session_metrics[s] is not None for s in sids)}/{len(sids)})"
                if ok:
                    reg_pass += 1
                else:
                    reg_fail += 1
                cases.append({
                    "family": regime,
                    "name": f"{regime}:{axis}",
                    "passed": ok,
                    "detail": detail,
                })
            families_summary[regime] = {
                "n_sessions": len(sids),
                "pass": reg_pass,
                "fail": reg_fail,
                "passed": reg_fail == 0,
                "means": reg_means,
                "limits": LIMITS[regime],
                "headroom_pct": reg_headroom,
            }

        total_cases = len(cases)
        pass_cases = sum(1 for c in cases if c["passed"])
        fail_cases = total_cases - pass_cases
        reward = 1.0 if (total_cases > 0 and fail_cases == 0) else 0.0

        payload = {
            "counts": {"total": total_cases, "pass": pass_cases, "fail": fail_cases},
            "families": families_summary,
            "cases": cases,
            "prediction_sha256": hashlib.sha256(b"".join(v.tobytes() for v in session_preds if v is not None)).hexdigest(),
            "runtime_sec": round(time.monotonic() - t_start, 3),
            "max_rss_mib": round(max_rss_kib / 1024.0, 2),
        }
        write_outputs(out_dir, payload, reward)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
