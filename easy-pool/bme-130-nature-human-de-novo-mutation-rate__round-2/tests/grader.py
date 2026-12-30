"""Blind independent hidden verifier orchestrator for bme-130."""

from __future__ import annotations

import ast
import json
import os
import pickle
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np

from cohort_gen import generate_batch
from metrics import (
    GATES,
    METRIC_NAMES,
    SCOPE_NAMES,
    compute_panel_stats,
    evaluate_all_scopes,
    validate_outputs,
)

WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_LOG_DIR", "/logs/verifier")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(TESTS_DIR, "ref")

MAX_SOURCE_BYTES = 512 * 1024
MAX_WORKER_RSS_KIB = 524288
MAX_WORKER_FILE_BYTES = 32 * 1024 * 1024
WALL_BUDGET_SEC = 580.0
POLL_INTERVAL_SEC = 0.05

FORBIDDEN_REDEFS = {
    "consistency.py": {"eval_assignment", "residuals"},
    "inheritance.py": {
        "convert_state",
        "create_transition_matrix",
        "powerset",
        "marker_table",
    },
}


def _read_proc_status(pid: int) -> tuple[int, int, int, list[int]]:
    """Return (vm_hwm_kib, vm_rss_kib, threads, child_pids) for pid."""
    hwm = 0
    rss = 0
    threads = 1
    children: list[int] = []
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
                elif line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("Threads:"):
                    threads = int(line.split()[1])
        task_dir = f"/proc/{pid}/task"
        if os.path.isdir(task_dir):
            for tid in os.listdir(task_dir):
                ch_path = os.path.join(task_dir, tid, "children")
                if os.path.isfile(ch_path):
                    with open(ch_path, "r", encoding="utf-8") as cf:
                        txt = cf.read().strip()
                        if txt:
                            children.extend(int(x) for x in txt.split())
    except OSError:
        pass
    return hwm, rss, threads, children


def _check_static_submission() -> tuple[bool, list[dict], dict[str, bytes]]:
    """Validate submission files strictly per CONTRACT.md."""
    cases: list[dict] = []
    files_bytes: dict[str, bytes] = {}
    all_ok = True

    # 1. File existence, regular file (not symlink), size <= 512 KiB
    size_ok = True
    size_detail = []
    for fname in ("panel.py", "consistency.py", "inheritance.py"):
        fpath = os.path.join(WORKSPACE_DIR, fname)
        if not os.path.exists(fpath) or os.path.islink(fpath) or not os.path.isfile(fpath):
            size_ok = False
            size_detail.append(f"{fname}: missing or non-regular file")
            continue
        st = os.stat(fpath)
        if st.st_size > MAX_SOURCE_BYTES:
            size_ok = False
            size_detail.append(f"{fname}: {st.st_size} bytes > {MAX_SOURCE_BYTES}")
            continue
        with open(fpath, "rb") as fh:
            files_bytes[fname] = fh.read()
        size_detail.append(f"{fname}: {st.st_size}B")

    cases.append(
        {
            "id": "static_regular_files_and_size",
            "family": "integration_and_anti_bypass",
            "passed": size_ok,
            "detail": "; ".join(size_detail),
        }
    )
    if not size_ok:
        return False, cases, files_bytes

    # 2. panel.py byte-for-byte unchanged
    with open(os.path.join(REF_DIR, "panel.py"), "rb") as fh:
        ref_panel = fh.read()
    panel_ok = files_bytes["panel.py"] == ref_panel
    cases.append(
        {
            "id": "static_panel_unchanged",
            "family": "integration_and_anti_bypass",
            "passed": panel_ok,
            "detail": "exact byte match" if panel_ok else "panel.py was modified",
        }
    )
    all_ok &= panel_ok

    # 3. Prefix byte-for-byte preserved, extended below # EDIT BELOW, no shadowing
    prefix_ok = True
    prefix_msgs = []
    marker_bytes = b"# EDIT BELOW\n"
    for fname, ref_name in (
        ("consistency.py", "consistency_starter.py"),
        ("inheritance.py", "inheritance_starter.py"),
    ):
        with open(os.path.join(REF_DIR, ref_name), "rb") as fh:
            ref_src = fh.read()
        idx = ref_src.index(marker_bytes) + len(marker_bytes)
        expected_prefix = ref_src[:idx]
        sub = files_bytes[fname]
        if not sub.startswith(expected_prefix):
            prefix_ok = False
            prefix_msgs.append(f"{fname}: prefix before # EDIT BELOW altered")
            continue
        if sub == ref_src:
            prefix_ok = False
            prefix_msgs.append(f"{fname}: still identical to unimplemented starter")
            continue
        # AST check below # EDIT BELOW for syntax & redefinition of installed operators
        try:
            tree = ast.parse(sub.decode("utf-8"), filename=fname)
            tail = sub[idx:].decode("utf-8")
            tail_tree = ast.parse(tail, filename=fname)
            for node in ast.walk(tail_tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name in FORBIDDEN_REDEFS[fname]:
                        prefix_ok = False
                        prefix_msgs.append(f"{fname}: redefines installed operator {node.name}")
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in FORBIDDEN_REDEFS[fname]:
                            prefix_ok = False
                            prefix_msgs.append(f"{fname}: reassigns installed operator {tgt.id}")
            del tree
        except Exception as exc:
            prefix_ok = False
            prefix_msgs.append(f"{fname}: parse error {exc}")

    cases.append(
        {
            "id": "static_prefix_and_extension",
            "family": "integration_and_anti_bypass",
            "passed": prefix_ok,
            "detail": "prefixes preserved and both modules extended"
            if prefix_ok
            else "; ".join(prefix_msgs),
        }
    )
    all_ok &= prefix_ok
    return all_ok, cases, files_bytes


def _write_results(cases: list[dict], extra: dict | None = None) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    families: dict[str, dict[str, int]] = {}
    passed_cnt = 0
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
            passed_cnt += 1
        else:
            families[fam]["fail"] += 1

    total_cnt = len(cases)
    fail_cnt = total_cnt - passed_cnt
    reward = 1.0 if (total_cnt > 0 and fail_cnt == 0) else 0.0

    payload = {
        "counts": {"total": total_cnt, "pass": passed_cnt, "fail": fail_cnt},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["diagnostics"] = extra

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    cases: list[dict] = []
    diagnostics: dict = {}

    static_ok, static_cases, files_bytes = _check_static_submission()
    cases.extend(static_cases)

    if not static_ok:
        diagnostics["aborted_after_static"] = True
        diagnostics["wall_sec"] = round(time.monotonic() - t_start, 3)
        _write_results(cases, diagnostics)
        return 0

    work_root = tempfile.mkdtemp(prefix="bme130_eval_")
    tests_orig_mode = os.stat(TESTS_DIR).st_mode & 0o777
    try:
        os.chmod(work_root, 0o755)
        stage_dir = os.path.join(work_root, "stage")
        ref_stage_dir = os.path.join(work_root, "ref")
        os.makedirs(stage_dir, mode=0o755)
        os.makedirs(ref_stage_dir, mode=0o755)

        for fname, content in files_bytes.items():
            p = os.path.join(stage_dir, fname)
            with open(p, "wb") as fh:
                fh.write(content)
            os.chmod(p, 0o644)

        shutil.copy2(os.path.join(TESTS_DIR, "worker_runner.py"), os.path.join(stage_dir, "worker_runner.py"))
        os.chmod(os.path.join(stage_dir, "worker_runner.py"), 0o644)

        for rname in ("panel.py", "consistency_starter.py", "inheritance_starter.py"):
            dst = os.path.join(ref_stage_dir, rname)
            shutil.copy2(os.path.join(REF_DIR, rname), dst)
            os.chmod(dst, 0o644)

        # Generate all 3 independent batches (1920 chromosomes total)
        t_gen0 = time.monotonic()
        batch_meta: list[list[dict]] = []
        batch_dirs: list[str] = []
        batch_in_paths: list[str] = []
        batch_pred_paths: list[str] = []
        batch_tel_paths: list[str] = []

        nobody = pwd.getpwnam("nobody")
        uid_nobody, gid_nobody = nobody.pw_uid, nobody.pw_gid

        for b in range(3):
            panels_in, meta = generate_batch(b)
            batch_meta.append(meta)

            bdir = os.path.join(work_root, f"batch_{b}")
            os.makedirs(bdir, mode=0o700)
            os.chown(bdir, uid_nobody, gid_nobody)

            in_path = os.path.join(bdir, "inputs.pkl")
            with open(in_path, "wb") as fh:
                pickle.dump(panels_in, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.chown(in_path, 0, 0)
            os.chmod(in_path, 0o644)

            batch_dirs.append(bdir)
            batch_in_paths.append(in_path)
            batch_pred_paths.append(os.path.join(bdir, "preds.bin"))
            batch_tel_paths.append(os.path.join(bdir, "telemetry.json"))
            del panels_in

        t_gen_sec = time.monotonic() - t_gen0
        diagnostics["gen_serialize_sec"] = round(t_gen_sec, 3)

        # Lock down /tests while unprivileged workers execute
        os.chmod(TESTS_DIR, 0o700)

        worker_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": "/nonexistent",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }

        procs: list[subprocess.Popen] = []
        stderr_files = []
        stderr_paths = []
        for b in range(3):
            err_path = os.path.join(batch_dirs[b], "stderr.log")
            err_f = open(err_path, "wb")
            os.chown(err_path, uid_nobody, gid_nobody)
            stderr_files.append(err_f)
            stderr_paths.append(err_path)

            b_env = dict(worker_env)
            b_env["TMPDIR"] = batch_dirs[b]

            cmd = [
                sys.executable,
                "-I",
                os.path.join(stage_dir, "worker_runner.py"),
                str(b),
                stage_dir,
                ref_stage_dir,
                batch_in_paths[b],
                batch_pred_paths[b],
                batch_tel_paths[b],
            ]
            p = subprocess.Popen(
                cmd,
                cwd=batch_dirs[b],
                env=b_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err_f,
                user=uid_nobody,
                group=gid_nobody,
                start_new_session=True,
            )
            procs.append(p)

        peak_hwm = [0, 0, 0]
        peak_rss = [0, 0, 0]
        final_ru_maxrss = [0, 0, 0]
        max_threads = [1, 1, 1]
        spawned_children = [False, False, False]
        exit_codes: list[int | None] = [None, None, None]
        wall_exceeded = False
        rss_exceeded = False
        thread_or_proc_violation = False

        def _kill_all() -> None:
            for p in procs:
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            p.kill()
                        except OSError:
                            pass

        while any(ec is None for ec in exit_codes):
            elapsed = time.monotonic() - t_start
            if elapsed > WALL_BUDGET_SEC:
                wall_exceeded = True
                _kill_all()
                break

            for b, p in enumerate(procs):
                if exit_codes[b] is not None:
                    continue
                hwm, rss, thr, kids = _read_proc_status(p.pid)
                if hwm > peak_hwm[b]:
                    peak_hwm[b] = hwm
                if rss > peak_rss[b]:
                    peak_rss[b] = rss
                if thr > max_threads[b]:
                    max_threads[b] = thr
                if kids:
                    spawned_children[b] = True

                if hwm > MAX_WORKER_RSS_KIB or rss > MAX_WORKER_RSS_KIB:
                    rss_exceeded = True
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass
                if thr > 1 or kids:
                    thread_or_proc_violation = True
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass

                # Non-blocking wait4 to harvest rusage
                try:
                    wpid, status, rusage = os.wait4(p.pid, os.WNOHANG)
                    if wpid == p.pid:
                        final_ru_maxrss[b] = int(rusage.ru_maxrss)
                        if os.WIFEXITED(status):
                            exit_codes[b] = os.WEXITSTATUS(status)
                        elif os.WIFSIGNALED(status):
                            exit_codes[b] = -os.WTERMSIG(status)
                        else:
                            exit_codes[b] = -999
                        p.returncode = exit_codes[b]
                except ChildProcessError:
                    exit_codes[b] = p.poll() if p.poll() is not None else -1

            if any(ec is None for ec in exit_codes):
                time.sleep(POLL_INTERVAL_SEC)

        # Reap any killed workers
        for b, p in enumerate(procs):
            if exit_codes[b] is None:
                try:
                    _, status, rusage = os.wait4(p.pid, 0)
                    final_ru_maxrss[b] = int(rusage.ru_maxrss)
                    exit_codes[b] = (
                        os.WEXITSTATUS(status)
                        if os.WIFEXITED(status)
                        else -os.WTERMSIG(status)
                    )
                    p.returncode = exit_codes[b]
                except ChildProcessError:
                    exit_codes[b] = p.poll() if p.poll() is not None else -1
        for ef in stderr_files:
            ef.close()

        worker_wall_sec = time.monotonic() - t_start
        for b in range(3):
            if final_ru_maxrss[b] > MAX_WORKER_RSS_KIB:
                rss_exceeded = True

        # Check output file sizes <= 32 MiB
        file_sizes_ok = True
        max_file_bytes_seen = 0
        for b in range(3):
            for fname in os.listdir(batch_dirs[b]):
                if fname == "inputs.pkl":
                    continue
                sz = os.path.getsize(os.path.join(batch_dirs[b], fname))
                if sz > max_file_bytes_seen:
                    max_file_bytes_seen = sz
                if sz > MAX_WORKER_FILE_BYTES:
                    file_sizes_ok = False

        # Load worker telemetry
        tels = []
        for b in range(3):
            if os.path.isfile(batch_tel_paths[b]):
                with open(batch_tel_paths[b], "r", encoding="utf-8") as tf:
                    tels.append(json.load(tf))
            else:
                tels.append({"ok": False, "error": "missing telemetry"})

        workers_ok = all(ec == 0 for ec in exit_codes) and all(t.get("ok") for t in tels)
        op_ok = workers_ok and all(t.get("operator_checks_ok", False) for t in tels)
        ro_ok = workers_ok and all(t.get("readonly_checks_ok", False) for t in tels)
        det_ok = (
            workers_ok
            and tels[0].get("determinism_ok", False)
            and tels[0].get("determinism_checked", 0) >= 4
        )
        peak_rss_overall = max(max(peak_hwm), max(peak_rss), max(final_ru_maxrss))

        cases.extend(
            [
                {
                    "id": "runtime_wall_clock_580s",
                    "family": "integration_and_anti_bypass",
                    "passed": (not wall_exceeded) and (worker_wall_sec <= WALL_BUDGET_SEC),
                    "detail": f"elapsed={worker_wall_sec:.2f}s / {WALL_BUDGET_SEC:.0f}s",
                },
                {
                    "id": "runtime_peak_rss_512mib",
                    "family": "integration_and_anti_bypass",
                    "passed": (not rss_exceeded) and (peak_rss_overall <= MAX_WORKER_RSS_KIB),
                    "detail": f"peak_kib={peak_rss_overall} / {MAX_WORKER_RSS_KIB} (hwm={peak_hwm}, rusage={final_ru_maxrss})",
                },
                {
                    "id": "runtime_single_thread_no_subproc",
                    "family": "integration_and_anti_bypass",
                    "passed": (not thread_or_proc_violation)
                    and all(t <= 1 for t in max_threads)
                    and not any(spawned_children),
                    "detail": f"max_threads={max_threads}, spawned_children={spawned_children}",
                },
                {
                    "id": "runtime_worker_file_limit_32mib",
                    "family": "integration_and_anti_bypass",
                    "passed": file_sizes_ok,
                    "detail": f"max_worker_file={max_file_bytes_seen}B / {MAX_WORKER_FILE_BYTES}B",
                },
                {
                    "id": "runtime_operators_executed_and_readonly",
                    "family": "integration_and_anti_bypass",
                    "passed": op_ok and ro_ok,
                    "detail": f"exit_codes={exit_codes}, op_ok={op_ok}, ro_ok={ro_ok}"
                    + (
                        ""
                        if workers_ok
                        else f", errors={[t.get('error', '')[:200] for t in tels if not t.get('ok')]}"
                    ),
                },
                {
                    "id": "runtime_determinism_replay",
                    "family": "integration_and_anti_bypass",
                    "passed": det_ok,
                    "detail": f"checked={tels[0].get('determinism_checked', 0)}, ok={det_ok}",
                },
            ]
        )

        diagnostics.update(
            {
                "worker_wall_sec": round(worker_wall_sec, 3),
                "exit_codes": exit_codes,
                "peak_hwm_kib": peak_hwm,
                "final_ru_maxrss_kib": final_ru_maxrss,
                "max_worker_file_bytes": max_file_bytes_seen,
            }
        )

        if not workers_ok:
            diagnostics["aborted_after_workers"] = True
            _write_results(cases, diagnostics)
            return 0

        # Stream predictions back, verify hard constraints & boundary panels, score all 1920 panels
        panel_stats_list: list[tuple[tuple[int, int, int, int, int], dict[str, float | int]]] = []
        boundary_counts = {
            "two_row_boundary": [0, 0],
            "five_child_boundary": [0, 0],
            "four_child": [0, 0],
            "long_144": [0, 0],
        }
        all_hard_ok = True
        hard_err_msg = ""

        for b in range(3):
            with open(batch_pred_paths[b], "rb") as pf:
                for p_idx, meta in enumerate(batch_meta[b]):
                    T = meta["T"]
                    N = meta["N"]
                    n_o = T * N * 2 * 8
                    n_i = T * N * 2 * 8
                    n_e = T * N * 13 * 8
                    buf_o = pf.read(n_o)
                    buf_i = pf.read(n_i)
                    buf_e = pf.read(n_e)
                    if len(buf_o) != n_o or len(buf_i) != n_i or len(buf_e) != n_e:
                        all_hard_ok = False
                        hard_err_msg = f"Truncated prediction stream at batch {b} panel {p_idx}"
                        break
                    origin = np.frombuffer(buf_o, dtype=np.float64).reshape(T, N, 2)
                    interval = np.frombuffer(buf_i, dtype=np.float64).reshape(T, N, 2)
                    event = np.frombuffer(buf_e, dtype=np.float64).reshape(T, N, 13)

                    herr = validate_outputs(origin, interval, event, meta["valid"], T, N)
                    kind = meta["kind"]
                    if kind in boundary_counts:
                        boundary_counts[kind][0] += 1
                    if herr is not None:
                        all_hard_ok = False
                        if not hard_err_msg:
                            hard_err_msg = f"batch {b} panel {p_idx} ({kind}): {herr}"
                    else:
                        if kind in boundary_counts:
                            boundary_counts[kind][1] += 1

                    stats = compute_panel_stats(origin, interval, event, meta)
                    panel_stats_list.append((meta["factors"], stats))

                rem = pf.read(1)
                if rem:
                    all_hard_ok = False
                    hard_err_msg = f"Trailing bytes in prediction stream for batch {b}"

        # Boundary & hard constraint family cases
        cases.extend(
            [
                {
                    "id": "hard_all_1920_constraints",
                    "family": "hard_constraints_and_boundaries",
                    "passed": all_hard_ok and len(panel_stats_list) == 1920,
                    "detail": f"panels={len(panel_stats_list)}/1920"
                    + ("" if all_hard_ok else f" err={hard_err_msg}"),
                },
                {
                    "id": "boundary_two_row_override_panels",
                    "family": "hard_constraints_and_boundaries",
                    "passed": boundary_counts["two_row_boundary"] == [3, 3],
                    "detail": f"pass={boundary_counts['two_row_boundary'][1]}/{boundary_counts['two_row_boundary'][0]}",
                },
                {
                    "id": "boundary_five_child_panels",
                    "family": "hard_constraints_and_boundaries",
                    "passed": boundary_counts["five_child_boundary"] == [3, 3],
                    "detail": f"pass={boundary_counts['five_child_boundary'][1]}/{boundary_counts['five_child_boundary'][0]}",
                },
                {
                    "id": "boundary_four_child_and_144row_panels",
                    "family": "hard_constraints_and_boundaries",
                    "passed": boundary_counts["four_child"] == [93, 93]
                    and boundary_counts["long_144"] == [93, 93],
                    "detail": f"4child={boundary_counts['four_child']}, 144row={boundary_counts['long_144']}",
                },
            ]
        )

        # Compute all 11 scopes x 6 metrics = 66 quantitative gate cases
        scores = evaluate_all_scopes(panel_stats_list)
        diagnostics["scores"] = scores

        scope_to_family = {
            "Separated": "regime_conversion_density",
            "Dense": "regime_conversion_density",
            "Stable": "regime_phase_stability",
            "Unstable": "regime_phase_stability",
            "Low clone": "regime_mosaicism",
            "High clone": "regime_mosaicism",
            "Paired": "regime_assay_dropout",
            "Dropout": "regime_assay_dropout",
            "Slow relay": "regime_offspring_relay",
            "Fast relay": "regime_offspring_relay",
            "Pooled": "pooled_cohort",
        }

        headroom_min = float("inf")
        headroom_binding = ""
        for scope in SCOPE_NAMES:
            for metric in METRIC_NAMES:
                val = scores[scope][metric]
                lim = GATES[scope][metric]
                ok = bool(np.isfinite(val) and val <= lim)
                margin_pct = ((lim - val) / lim * 100.0) if np.isfinite(val) else float("nan")
                if np.isfinite(margin_pct) and margin_pct < headroom_min:
                    headroom_min = margin_pct
                    headroom_binding = f"{scope}:{metric}"
                cases.append(
                    {
                        "id": f"gate_{scope.lower().replace(' ', '_')}_{metric}",
                        "family": scope_to_family[scope],
                        "passed": ok,
                        "value": round(val, 6) if np.isfinite(val) else None,
                        "limit": lim,
                        "headroom_pct": round(margin_pct, 2) if np.isfinite(margin_pct) else None,
                    }
                )

        diagnostics["min_headroom_pct"] = round(headroom_min, 2) if np.isfinite(headroom_min) else None
        diagnostics["binding_gate"] = headroom_binding
        diagnostics["total_wall_sec"] = round(time.monotonic() - t_start, 3)

        _write_results(cases, diagnostics)
        return 0
    finally:
        try:
            os.chmod(TESTS_DIR, tests_orig_mode)
        except OSError:
            pass
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
