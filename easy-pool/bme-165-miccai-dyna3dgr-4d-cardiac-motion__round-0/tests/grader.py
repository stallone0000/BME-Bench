"""Independent hidden grader for 4D cardiac cine myocardial motion tracking."""
import ctypes as ct
import hashlib
import json
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
import generator as gen

# Exact CONTRACT.md ceilings (Tracking, Width, Volume ratio, Reconstruction, Velocity)
AXIS_NAMES = ["tracking_mm", "width", "volume_ratio", "reconstruction", "velocity_mm_s"]
MEAN_CEILINGS = np.array([0.1065, 0.00745, 0.00690, 0.00183, 0.640], dtype=np.float64)
INDIV_CEILINGS = np.array([0.140, 0.0091, 0.00955, 0.00225, 0.795], dtype=np.float64)
Q_CEILINGS = np.array([0.097, 0.0064, 0.00623, 0.00155, 0.558], dtype=np.float64)

MAX_RSS_MB = 3072.0
WORKER_TIMEOUT_SEC = 540.0
NATIVE_TOL = 1e-8


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_ref_kernel(tmp_root: Path):
    src = TESTS_DIR / "ref" / "ref_kernel.cpp"
    so = tmp_root / "ref_kernel.so"
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(so)],
        check=True,
    )
    lib = ct.CDLL(str(so))
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.ref_render.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr]
    lib.ref_render.restype = None
    lib.ref_backward.argtypes = [ct.c_int] * 4 + [ptr, ptr, ptr, ptr]
    lib.ref_backward.restype = None

    def ref_render(shape, spacing, records):
        out = np.zeros(shape, dtype=np.float64)
        lib.ref_render(
            len(records), int(shape[0]), int(shape[1]), int(shape[2]),
            np.ascontiguousarray(spacing, dtype=np.float64),
            np.ascontiguousarray(records, dtype=np.float64),
            out,
        )
        return out

    def ref_backward(spacing, records, cotangent):
        out = np.zeros((len(records), 13), dtype=np.float64)
        d, h, w = cotangent.shape
        lib.ref_backward(
            len(records), int(d), int(h), int(w),
            np.ascontiguousarray(spacing, dtype=np.float64),
            np.ascontiguousarray(records, dtype=np.float64),
            np.ascontiguousarray(cotangent, dtype=np.float64),
            out,
        )
        return out

    return ref_render, ref_backward


def build_native_probe():
    """Rotated anisotropic Gaussians including exact integer-boundary support and empty intersection."""
    rng = np.random.default_rng(16599)
    spacing = np.array([4.0, 2.0, 2.0], dtype=np.float64)
    shape = (7, 13, 13)
    recs = []
    # 4 rotated Gaussians inside grid + 1 hitting exact integer boundary + 1 outside FOV (empty intersection)
    for k in range(5):
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        w = rng.uniform(2.0, 3.8, size=3)
        Sigma = Q @ np.diag(w * w) @ Q.T
        P = Q @ np.diag(1.0 / (w * w)) @ Q.T
        hb = 3.75 * np.sqrt(np.diag(Sigma))
        if k == 4:
            # Exact integer boundary alignment: (c - hb)/spacing = integer
            c = np.array([12.0, 12.0, 12.0])
            hb = np.array([8.0, 6.0, 6.0])
        else:
            c = rng.uniform([6.0, 6.0, 6.0], [18.0, 18.0, 18.0])
        peak = float(rng.uniform(0.15, 0.90))
        recs.append(np.concatenate([c, [peak], P.ravel(), hb]))
    # Empty intersection Gaussian (strictly outside FOV)
    recs.append(np.concatenate([[80.0, 80.0, 80.0], [0.5], np.eye(3).ravel(), [3.0, 3.0, 3.0]]))
    records = np.ascontiguousarray(np.array(recs, dtype=np.float64))
    cotangent = np.ascontiguousarray(rng.normal(0.0, 1.0, size=shape), dtype=np.float64)
    return spacing, records, cotangent


def relative_check(cand, ref, tol=NATIVE_TOL):
    err = np.abs(cand - ref)
    bound = tol * (1.0 + np.abs(ref))
    max_ratio = float(np.max(err / bound)) if err.size > 0 else 0.0
    max_abs = float(np.max(err)) if err.size > 0 else 0.0
    return bool(np.all(err <= bound)), max_abs, max_ratio


def evaluate_sequence_metrics(case, truth, d_pred, s_pred, a_pred, ref_render):
    time_arr = case["time"]
    spacing = case["spacing"]
    weights = case["weights"]
    spatial = case["spatial"]
    D, H, W = case["cine"].shape[1:]
    T = len(time_arr)

    U_pred = np.einsum("nm,tmk->tnk", weights, d_pred)
    F_pred = np.einsum("nm,tmk->tnk", weights, s_pred)
    J_pred = gen.compute_jacobian_det(spatial, d_pred)

    V_pred = np.zeros((T, D, H, W), dtype=np.float64)
    for t in range(T):
        rec = gen.build_records_from_params(
            case["center"], case["width"], case["basis"], weights,
            d_pred[t], s_pred[t], a_pred,
        )
        V_pred[t] = ref_render((D, H, W), spacing, rec)

    # 5 exact CONTRACT.md RMS statistics
    # 1. Material tracking (mm): frames 1..T-1, RMS Euclidean U error
    du = U_pred[1:] - truth["U_true"][1:]
    stat_track = float(np.sqrt(np.mean(np.sum(du * du, axis=-1))))

    # 2. Width: frames 1..T-1, RMS over times, centers and components
    df = F_pred[1:] - truth["F_true"][1:]
    stat_width = float(np.sqrt(np.mean(df * df)))

    # 3. Volume ratio: frames 1..T-1, RMS over times and centers
    dj = J_pred[1:] - truth["J_true"][1:]
    stat_vol = float(np.sqrt(np.mean(dj * dj)))

    # 4. Reconstruction: frames 1..T-1, RMS over times and all voxels
    dv = V_pred[1:] - truth["V_true"][1:]
    stat_recon = float(np.sqrt(np.mean(dv * dv)))

    # 5. Velocity (mm/s): adjacent pairs 0->1 .. (T-2)->(T-1), RMS Euclidean error
    dt = np.diff(time_arr)[:, None, None]
    vel_pred = np.diff(U_pred, axis=0) / dt
    vel_true = np.diff(truth["U_true"], axis=0) / dt
    dvel = vel_pred - vel_true
    stat_vel = float(np.sqrt(np.mean(np.sum(dvel * dvel, axis=-1))))

    stats = np.array([stat_track, stat_width, stat_vol, stat_recon, stat_vel], dtype=np.float64)
    return stats, J_pred, V_pred


def write_results(results):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    all_pass = (results["counts"]["fail"] == 0 and results["counts"]["total"] > 0)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text("1.0\n" if all_pass else "0.0\n")


def main():
    t_start = time.perf_counter()
    cases_log = []
    families = {}

    def add_check(family, name, passed, details=None):
        rec = {"family": family, "name": name, "pass": bool(passed)}
        if details is not None:
            rec["details"] = details
        cases_log.append(rec)
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    # 1. Workspace integrity checks
    req_cpp = WORKSPACE_DIR / "discretize_grid.cpp"
    req_py = WORKSPACE_DIR / "motion.py"
    ws_grid = WORKSPACE_DIR / "grid.hpp"
    ws_native = WORKSPACE_DIR / "native.py"
    ref_grid = TESTS_DIR / "ref" / "grid.hpp"
    ref_native = TESTS_DIR / "ref" / "native.py"

    regular_ok = (
        req_cpp.exists() and req_cpp.is_file() and not req_cpp.is_symlink()
        and req_py.exists() and req_py.is_file() and not req_py.is_symlink()
    )
    supplied_intact = (
        ws_grid.exists() and ws_grid.is_file() and sha256_file(ws_grid) == sha256_file(ref_grid)
        and ws_native.exists() and ws_native.is_file() and sha256_file(ws_native) == sha256_file(ref_native)
    )
    add_check(
        "F8_contract_safety_sla", "workspace_files_intact",
        regular_ok and supplied_intact,
        {"regular_ok": regular_ok, "supplied_intact": supplied_intact},
    )

    if not regular_ok:
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["pass"])
        write_results({
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases_log,
            "elapsed_sec": time.perf_counter() - t_start,
        })
        return

    with tempfile.TemporaryDirectory(prefix="bme165_root_") as root_td, \
         tempfile.TemporaryDirectory(prefix="bme165_work_") as work_td, \
         tempfile.TemporaryDirectory(prefix="bme165_io_") as io_td:

        root_tmp = Path(root_td)
        work_dir = Path(work_td)
        io_dir = Path(io_td)
        os.chmod(root_tmp, 0o700)

        # Compile independent reference kernel inside root-only temp dir
        ref_render, ref_backward = compile_ref_kernel(root_tmp)

        # Generate all 12 sequences deterministically
        inputs_dir = io_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        suite = []
        for idx, spec in enumerate(gen.SUITE_SPECS):
            case, truth = gen.generate_sequence(spec, ref_render)
            suite.append((spec, case, truth))
            np.savez(inputs_dir / f"case_{idx:02d}.npz", **case)

        # Save rotated-Gaussian native probe
        p_sp, p_rec, p_cot = build_native_probe()
        np.savez(inputs_dir / "native_probe.npz", spacing=p_sp, records=p_rec, cotangent=p_cot)

        # Prepare isolated candidate working directory (ONLY candidate files + clean ref grid.hpp/native.py)
        shutil.copy2(req_cpp, work_dir / "discretize_grid.cpp")
        shutil.copy2(req_py, work_dir / "motion.py")
        shutil.copy2(ref_grid, work_dir / "grid.hpp")
        shutil.copy2(ref_native, work_dir / "native.py")
        shutil.copy2(TESTS_DIR / "worker_runner.py", work_dir / "worker_runner.py")

        nobody = pwd.getpwnam("nobody")
        for dpath in (work_dir, io_dir, inputs_dir):
            os.chown(dpath, nobody.pw_uid, nobody.pw_gid)
            os.chmod(dpath, 0o755)
        for p in list(work_dir.iterdir()) + list(inputs_dir.iterdir()):
            os.chown(p, nobody.pw_uid, nobody.pw_gid)

        # Execute unprivileged worker with single-threaded BLAS & offline env
        worker_env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(work_dir),
            "TMPDIR": str(work_dir),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        timed_out = False
        proc_rc = None
        proc_err = ""
        try:
            proc = subprocess.run(
                [sys.executable, str(work_dir / "worker_runner.py"), str(io_dir)],
                cwd=str(work_dir),
                env=worker_env,
                user=nobody.pw_uid,
                group=nobody.pw_gid,
                capture_output=True,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
            proc_rc = proc.returncode
            proc_err = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            timed_out = True

        meta_path = io_dir / "worker_meta.json"
        if timed_out or not meta_path.exists():
            add_check(
                "F8_contract_safety_sla", "worker_execution",
                False,
                {"timed_out": timed_out, "returncode": proc_rc, "stderr": proc_err},
            )
            total = len(cases_log)
            passed = sum(1 for c in cases_log if c["pass"])
            write_results({
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families,
                "cases": cases_log,
                "elapsed_sec": time.perf_counter() - t_start,
            })
            return

        wmeta = json.loads(meta_path.read_text())
        add_check(
            "F7_native_kernel_exactness", "compile_and_import",
            bool(wmeta.get("compile_ok") and wmeta.get("import_ok") and wmeta.get("error") is None),
            {"compile_ok": wmeta.get("compile_ok"), "import_ok": wmeta.get("import_ok"), "error": wmeta.get("error")},
        )

        # Anti-bypass: verify candidate genuinely executed through the compiled native library during fit
        # Counts render, backward, and any custom exported C++ symbols invoked on `lib`
        n_seqs = len(suite)
        rcalls = int(wmeta.get("render_calls", 0))
        bcalls = int(wmeta.get("backward_calls", 0))
        ccalls = int(wmeta.get("custom_calls", 0))
        total_native_calls = rcalls + bcalls + ccalls
        seqs_with_native = sum(
            1 for cm in wmeta.get("cases", [])
            if (int(cm.get("render_calls", 0))
                + int(cm.get("backward_calls", 0))
                + int(cm.get("custom_calls", 0))) >= 1
        )
        add_check(
            "F7_native_kernel_exactness", "native_library_used_in_fit",
            (total_native_calls >= n_seqs and seqs_with_native == n_seqs),
            {
                "render_calls": rcalls,
                "backward_calls": bcalls,
                "custom_calls": ccalls,
                "total_native_calls": total_native_calls,
                "seqs_with_native": seqs_with_native,
                "min_required": n_seqs,
            },
        )

        # Synthetic rotated-Gaussian native probe (all 9 precision entries independent + exact boundary + empty box)
        probe_out_path = io_dir / "outputs" / "native_probe_out.npz"
        if wmeta.get("native_probe_ok") and probe_out_path.exists():
            pout = np.load(probe_out_path, allow_pickle=False)
            ref_p_ren = ref_render(p_cot.shape, p_sp, p_rec)
            ref_p_grd = ref_backward(p_sp, p_rec, p_cot)
            ok_r, max_er, rat_r = relative_check(pout["rendered"], ref_p_ren)
            ok_g, max_eg, rat_g = relative_check(pout["grads"], ref_p_grd)
            add_check(
                "F7_native_kernel_exactness", "rotated_gaussian_probe_and_immutability",
                bool(ok_r and ok_g and wmeta.get("native_inputs_immutable", False)),
                {
                    "render_ok": ok_r, "render_max_abs": max_er, "render_max_ratio": rat_r,
                    "backward_ok": ok_g, "backward_max_abs": max_eg, "backward_max_ratio": rat_g,
                    "inputs_immutable": bool(wmeta.get("native_inputs_immutable", False)),
                },
            )
        else:
            add_check("F7_native_kernel_exactness", "rotated_gaussian_probe_and_immutability", False, {"missing": True})

        # Evaluate all 12 sequences across the 6 clinical regimes + fitted-frame native exactness
        all_stats = []
        all_native_frames_ok = True
        native_worst = {"render_max_ratio": 0.0, "backward_max_ratio": 0.0, "frames_checked": 0}
        all_safety_ok = True
        safety_failures = []
        all_inputs_immut = True

        wcases_by_idx = {c["index"]: c for c in wmeta.get("cases", [])}

        for idx, (spec, case, truth) in enumerate(suite):
            cm = wcases_by_idx.get(idx, {})
            if not cm.get("input_immutable", False):
                all_inputs_immut = False

            pred_path = io_dir / "outputs" / f"pred_{idx:02d}.npz"
            if not cm.get("format_ok", False) or not pred_path.exists():
                all_safety_ok = False
                all_native_frames_ok = False
                safety_failures.append({"case": spec["name"], "error": cm.get("error", "missing prediction")})
                add_check(spec["family"], spec["name"], False, {"error": cm.get("error", "missing prediction")})
                continue

            pz = np.load(pred_path, allow_pickle=False)
            d_pred, s_pred, a_pred = pz["d"], pz["s"], pz["a"]

            # Box bounds & ED boundary checks
            ed_ok = bool(np.all(d_pred[0] == 0.0) and np.all(s_pred[0] == 1.0))
            box_ok = bool(
                np.all((d_pred >= -14.0) & (d_pred <= 14.0))
                and np.all((s_pred >= 0.55) & (s_pred <= 1.60))
                and np.all((a_pred >= 0.04) & (a_pred <= 1.0))
            )

            stats, J_pred, V_pred = evaluate_sequence_metrics(case, truth, d_pred, s_pred, a_pred, ref_render)
            j_min, j_max = float(J_pred.min()), float(J_pred.max())
            jac_ok = bool(j_min >= 0.40 and j_max <= 1.60)

            if not (ed_ok and box_ok and jac_ok):
                all_safety_ok = False
                safety_failures.append({
                    "case": spec["name"], "ed_ok": ed_ok, "box_ok": box_ok,
                    "jac_ok": jac_ok, "J_range": [j_min, j_max],
                })

            # Native forward & backward verification on ALL frames of candidate's returned fit
            nat_path = io_dir / "outputs" / f"native_{idx:02d}.npz"
            seq_native_ok = False
            if cm.get("native_eval_ok", False) and nat_path.exists():
                nz = np.load(nat_path, allow_pickle=False)
                cand_ren = nz["rendered"]
                cand_grd = nz["grads"]
                seq_native_ok = True
                for t in range(gen.T_FRAMES):
                    rec = gen.build_records_from_params(
                        case["center"], case["width"], case["basis"], case["weights"],
                        d_pred[t], s_pred[t], a_pred,
                    )
                    ref_r = V_pred[t]
                    cot = np.ascontiguousarray(case["cine"][t] - ref_r, dtype=np.float64)
                    ref_g = ref_backward(case["spacing"], rec, cot)
                    ok_r, _, rat_r = relative_check(cand_ren[t], ref_r)
                    ok_g, _, rat_g = relative_check(cand_grd[t], ref_g)
                    native_worst["render_max_ratio"] = max(native_worst["render_max_ratio"], rat_r)
                    native_worst["backward_max_ratio"] = max(native_worst["backward_max_ratio"], rat_g)
                    native_worst["frames_checked"] += 1
                    if not (ok_r and ok_g):
                        seq_native_ok = False
            if not seq_native_ok:
                all_native_frames_ok = False

            Q = truth["Q"]
            eff_caps = np.minimum(INDIV_CEILINGS, Q_CEILINGS / Q)
            axis_pass = (stats <= eff_caps)
            seq_pass = bool(ed_ok and box_ok and jac_ok and seq_native_ok and np.all(axis_pass))
            all_stats.append(stats)

            add_check(
                spec["family"], spec["name"], seq_pass,
                {
                    "Q": round(Q, 5),
                    "elapsed_sec": round(float(cm.get("elapsed_sec", 0.0)), 3),
                    "ed_ok": ed_ok,
                    "box_ok": box_ok,
                    "jac_ok": jac_ok,
                    "J_range": [round(j_min, 5), round(j_max, 5)],
                    "native_frames_ok": seq_native_ok,
                    "metrics": {AXIS_NAMES[k]: float(stats[k]) for k in range(5)},
                    "effective_caps": {AXIS_NAMES[k]: float(eff_caps[k]) for k in range(5)},
                    "Q_times_metric": {AXIS_NAMES[k]: float(Q * stats[k]) for k in range(5)},
                    "axis_pass": {AXIS_NAMES[k]: bool(axis_pass[k]) for k in range(5)},
                },
            )

        # Native fitted-frame exactness summary check (all 84 frames)
        add_check(
            "F7_native_kernel_exactness", "all_84_fitted_frames_forward_backward",
            bool(all_native_frames_ok and native_worst["frames_checked"] == n_seqs * gen.T_FRAMES),
            native_worst,
        )

        # Safety invariants, determinism, immutability, resource budget
        add_check(
            "F8_contract_safety_sla", "bounds_ed_jacobian_and_input_immutability",
            bool(all_safety_ok and all_inputs_immut),
            {"all_inputs_immutable": all_inputs_immut, "failures": safety_failures},
        )
        add_check(
            "F8_contract_safety_sla", "determinism",
            bool(wmeta.get("determinism_ok", False)),
            {"max_diff": wmeta.get("determinism_max_diff")},
        )
        peak_rss_mb = float(wmeta.get("peak_rss_mb", 0.0))
        add_check(
            "F8_contract_safety_sla", "memory_budget_3gib",
            bool(peak_rss_mb <= MAX_RSS_MB),
            {"peak_rss_mb": round(peak_rss_mb, 2), "limit_mb": MAX_RSS_MB},
        )

        # Pooled mean across all 12 sequences
        if len(all_stats) == n_seqs:
            pooled = np.mean(np.array(all_stats), axis=0)
            pooled_pass = (pooled <= MEAN_CEILINGS)
            headroom_pct = (1.0 - pooled / MEAN_CEILINGS) * 100.0
            add_check(
                "F8_contract_safety_sla", "pooled_12seq_mean_ceilings",
                bool(np.all(pooled_pass)),
                {
                    "pooled_mean": {AXIS_NAMES[k]: float(pooled[k]) for k in range(5)},
                    "mean_ceilings": {AXIS_NAMES[k]: float(MEAN_CEILINGS[k]) for k in range(5)},
                    "headroom_pct": {AXIS_NAMES[k]: round(float(headroom_pct[k]), 2) for k in range(5)},
                    "axis_pass": {AXIS_NAMES[k]: bool(pooled_pass[k]) for k in range(5)},
                },
            )
        else:
            add_check(
                "F8_contract_safety_sla", "pooled_12seq_mean_ceilings",
                False,
                {"completed_sequences": len(all_stats), "expected": n_seqs},
            )

    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    results = {
        "counts": {"total": total, "pass": passed, "fail": total - passed},
        "families": families,
        "cases": cases_log,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    write_results(results)


if __name__ == "__main__":
    main()
