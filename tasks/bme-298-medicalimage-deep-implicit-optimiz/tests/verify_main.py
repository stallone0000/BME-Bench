"""Main blind verifier for paired short-axis tagged MR registration.

Evaluates:
1. Integrity & anti-bypass checks (models/lku2d.py modified, solver/*.py byte-identical,
   separate-process feature extraction, determinism & order-independence, resource/time budgets)
2. Feature tensor contract on all 72 pairs
3. Downstream registration via verified solver.diffeo.register(features, marks)
4. Discrete physical bounds on every pair (finite U, det J(U) >= 0.39 on M, ||U|| <= 17 on M)
5. Quantitative float64 SLAs across 12 hidden regimes (60 regime checks) and pooled (5 checks)
"""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

from generate_cases import REGIME_SPECS, eval_phase, generate_all_cases


STARTER_LKU2D_SHA256 = "216c115b2b2c2cdce81177d4d909c757025a03cbb7fb8f56553b95e9a52e14c2"
SOLVER_EXPECTED_SHA256 = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "diffeo.py": "1180cf7a38c321f30d7f4fe0ae5d2889b93dba822f22831e3b66b960435f6731",
    "sampling.py": "b319c0ae34859e378cd833039ce5224cad65152baeeda7ce5d208c6e78e0414c",
    "utils.py": "9f3b28690592e0ca97a09aee3e9742893809d855b3807d2db4e269bb98183745",
}

POOLED_LIMITS = {
    "wall_mm": 0.0947,
    "area_err": 0.01486,
    "strain_err": 0.0185,
    "tag_mis": 0.0425,
    "rough": 0.0188,
}
REGIME_LIMITS = {
    "wall_mm": 0.178,
    "area_err": 0.02055,
    "strain_err": 0.0262,
    "tag_mis": 0.081,
    "rough": 0.0256,
}
METRIC_KEYS = ("wall_mm", "area_err", "strain_err", "tag_mis", "rough")

EXTRACT_TIMEOUT_SEC = 480.0
MEMORY_LIMIT_MIB = 3072.0
DET_J_MIN = 0.39
DISP_NORM_MAX = 17.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_integrity():
    cases = []
    lku_path = "/workspace/models/lku2d.py"
    if not os.path.isfile(lku_path):
        cases.append(dict(id="integrity_lku2d_modified", family="integrity_and_interface", passed=False, detail="models/lku2d.py missing"))
    else:
        digest = sha256_file(lku_path)
        modified = digest != STARTER_LKU2D_SHA256
        cases.append(
            dict(
                id="integrity_lku2d_modified",
                family="integrity_and_interface",
                passed=modified,
                detail=f"sha256={digest[:16]}... modified={modified}",
            )
        )

    solver_dir = "/workspace/solver"
    solver_ok = True
    solver_details = []
    if not os.path.isdir(solver_dir):
        solver_ok = False
        solver_details.append("solver directory missing")
    else:
        for fname, expected in SOLVER_EXPECTED_SHA256.items():
            fpath = os.path.join(solver_dir, fname)
            if not os.path.isfile(fpath):
                solver_ok = False
                solver_details.append(f"missing {fname}")
            else:
                got = sha256_file(fpath)
                if got != expected:
                    solver_ok = False
                    solver_details.append(f"modified {fname}")
        # Also forbid extra python files inside solver/
        for entry in sorted(os.listdir(solver_dir)):
            if entry.endswith(".py") and entry not in SOLVER_EXPECTED_SHA256:
                solver_ok = False
                solver_details.append(f"unexpected file solver/{entry}")
    cases.append(
        dict(
            id="integrity_solver_unchanged",
            family="integrity_and_interface",
            passed=solver_ok,
            detail="byte-identical" if solver_ok else "; ".join(solver_details),
        )
    )
    return cases


def compute_pair_metrics(U_f32, scan, gt):
    if not isinstance(U_f32, np.ndarray) or U_f32.shape != (96, 96, 2):
        return None, "invalid U shape"
    if not bool(np.isfinite(U_f32).all()):
        return None, "non-finite U"

    U = np.asarray(U_f32, dtype=np.float64)
    u = np.asarray(gt["u_true"], dtype=np.float64)
    M = scan["mask"].astype(bool)
    W = gt["W_mask"].astype(bool)
    pitch = scan["pitch"]

    I = np.zeros_like(M)
    I[1:-1, 1:-1] = (
        M[1:-1, 1:-1] & M[:-2, 1:-1] & M[2:, 1:-1] & M[1:-1, :-2] & M[1:-1, 2:]
    )

    def derivs(V):
        dVx = np.zeros_like(V)
        dVy = np.zeros_like(V)
        dVx[:, 1:-1, :] = 0.5 * (V[:, 2:, :] - V[:, :-2, :])
        dVy[1:-1, :, :] = 0.5 * (V[2:, :, :] - V[:-2, :, :])
        J = np.zeros(V.shape[:2] + (2, 2), dtype=np.float64)
        J[..., 0, 0] = 1.0 + dVx[..., 0]
        J[..., 0, 1] = dVy[..., 0]
        J[..., 1, 0] = dVx[..., 1]
        J[..., 1, 1] = 1.0 + dVy[..., 1]
        detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        JTJ = np.einsum("...ki,...kj->...ij", J, J)
        E = 0.5 * (JTJ - np.eye(2, dtype=np.float64))
        return detJ, E

    detJ_U, E_U = derivs(U)
    detJ_u, E_u = derivs(u)

    wall_mm = 1.4 * float(np.mean(np.linalg.norm(U[M] - u[M], axis=-1)))
    area_err = float(np.mean(np.abs(detJ_U[I] - detJ_u[I])))
    strain_err = float(np.mean(np.linalg.norm(E_U[I] - E_u[I], ord="fro", axis=(-2, -1))))

    yy, xx = np.mgrid[:96, :96].astype(np.float64)
    qx_U = xx + U[..., 0]
    qy_U = yy + U[..., 1]
    qx_u = xx + u[..., 0]
    qy_u = yy + u[..., 1]

    M_noW = M & (~W)
    th_x_U = eval_phase(qx_U[M_noW], qy_U[M_noW], pitch[0], gt["b_x"], 0)
    th_x_u = eval_phase(qx_u[M_noW], qy_u[M_noW], pitch[0], gt["b_x"], 0)
    th_y_U = eval_phase(qx_U[M_noW], qy_U[M_noW], pitch[1], gt["b_y"], 1)
    th_y_u = eval_phase(qx_u[M_noW], qy_u[M_noW], pitch[1], gt["b_y"], 1)
    m_x = 2.0 * np.abs(np.sin(0.5 * (th_x_U - th_x_u)))
    m_y = 2.0 * np.abs(np.sin(0.5 * (th_y_U - th_y_u)))
    tag_mis = float(0.5 * (np.mean(m_x) + np.mean(m_y)))

    lap = np.zeros_like(U)
    lap[1:-1, 1:-1] = (
        U[1:-1, 2:] + U[1:-1, :-2] + U[2:, 1:-1] + U[:-2, 1:-1] - 4.0 * U[1:-1, 1:-1]
    )
    rough = float(np.mean(np.linalg.norm(lap[I], axis=-1)))

    min_detJ = float(np.min(detJ_U[M]))
    max_norm = float(np.max(np.linalg.norm(U[M], axis=-1)))

    return (
        dict(
            wall_mm=wall_mm,
            area_err=area_err,
            strain_err=strain_err,
            tag_mis=tag_mis,
            rough=rough,
            min_detJ=min_detJ,
            max_norm=max_norm,
        ),
        None,
    )


def run_worker(worker_script, input_dir, output_dir, indices, report_path, timeout_sec):
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    cmd = [
        sys.executable,
        worker_script,
        "--input-dir",
        input_dir,
        "--output-dir",
        output_dir,
        "--indices",
        ",".join(str(i) for i in indices),
        "--report",
        report_path,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        report = None
        if os.path.isfile(report_path):
            with open(report_path, "r", encoding="utf-8") as fh:
                report = json.load(fh)
        return dict(
            returncode=proc.returncode,
            timed_out=False,
            elapsed_sec=elapsed,
            stdout=proc.stdout[-1500:],
            stderr=proc.stderr[-1500:],
            report=report,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        return dict(
            returncode=-1,
            timed_out=True,
            elapsed_sec=elapsed,
            stdout=(exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "")[-1000:] if isinstance(exc.stderr, str) else "",
            report=None,
        )


def write_results(cases, extra_summary):
    os.makedirs("/logs/verifier", exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "summary": extra_summary,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    reward = "1.0\n" if (total > 0 and failed == 0) else "0.0\n"
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(reward)
    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward.strip()}")


def main():
    t_total_start = time.perf_counter()
    torch.set_num_threads(2)

    all_cases = []
    integrity_cases = check_integrity()
    all_cases.extend(integrity_cases)
    solver_intact = all(c["passed"] for c in integrity_cases if c["id"] == "integrity_solver_unchanged")

    # Generate all 72 hidden pairs
    hidden_pairs = generate_all_cases()

    tmp_root = tempfile.mkdtemp(prefix="bme298_verify_")
    summary = {
        "num_pairs": len(hidden_pairs),
        "num_regimes": len(REGIME_SPECS),
        "pooled": {},
        "regimes": {},
    }
    try:
        in_dir = os.path.join(tmp_root, "inputs")
        out_dir = os.path.join(tmp_root, "outputs")
        det_dir = os.path.join(tmp_root, "outputs_det")
        os.makedirs(in_dir, exist_ok=True)
        for idx, (scan, _gt) in enumerate(hidden_pairs):
            np.savez(
                os.path.join(in_dir, f"scan_{idx:03d}.npz"),
                mask=scan["mask"],
                tags=scan["tags"],
                pitch=scan["pitch"],
                marks=scan["marks"],
            )

        worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_worker.py")
        main_report_path = os.path.join(tmp_root, "worker_report.json")
        worker_res = run_worker(
            worker_script,
            in_dir,
            out_dir,
            list(range(len(hidden_pairs))),
            main_report_path,
            EXTRACT_TIMEOUT_SEC,
        )

        worker_report = worker_res["report"] or {}
        worker_ok = (
            (not worker_res["timed_out"])
            and worker_res["returncode"] == 0
            and worker_report.get("num_succeeded") == len(hidden_pairs)
            and worker_res["elapsed_sec"] <= EXTRACT_TIMEOUT_SEC
        )
        worker_rss_mib = float(worker_report.get("peak_rss_mib", 0.0))
        summary["extract_elapsed_sec"] = round(worker_res["elapsed_sec"], 3)
        summary["worker_peak_rss_mib"] = round(worker_rss_mib, 2)

        detail_msg = (
            f"ok elapsed={worker_res['elapsed_sec']:.2f}s rss={worker_rss_mib:.1f}MiB"
            if worker_ok
            else f"rc={worker_res['returncode']} timeout={worker_res['timed_out']} "
            f"succeeded={worker_report.get('num_succeeded', 0)}/{len(hidden_pairs)} "
            f"err={list(worker_report.get('errors', {}).items())[:2]} stderr={worker_res['stderr'][:250]}"
        )
        all_cases.append(
            dict(
                id="interface_feature_extraction_all_72",
                family="integrity_and_interface",
                passed=worker_ok,
                detail=detail_msg,
            )
        )

        # Determinism & order-independence check on reversed pair subset
        det_ok = False
        det_detail = "skipped due to worker failure"
        if worker_ok:
            det_indices = [71, 35, 0]
            det_report_path = os.path.join(tmp_root, "det_report.json")
            det_res = run_worker(
                worker_script, in_dir, det_dir, det_indices, det_report_path, 90.0
            )
            if (not det_res["timed_out"]) and det_res["returncode"] == 0:
                max_diff = 0.0
                shape_match = True
                for idx in det_indices:
                    a = np.load(os.path.join(out_dir, f"feat_{idx:03d}.npz"))
                    b = np.load(os.path.join(det_dir, f"feat_{idx:03d}.npz"))
                    for k in ("coarse", "fine"):
                        if a[k].shape != b[k].shape:
                            shape_match = False
                        else:
                            d = float(np.max(np.abs(a[k] - b[k])))
                            if d > max_diff:
                                max_diff = d
                det_ok = shape_match and (max_diff <= 1e-5)
                det_detail = f"shape_match={shape_match} max_abs_diff={max_diff:.3e}"
            else:
                det_detail = f"det worker failed rc={det_res['returncode']} timeout={det_res['timed_out']}"
        all_cases.append(
            dict(
                id="integrity_determinism_order_independence",
                family="integrity_and_interface",
                passed=det_ok,
                detail=det_detail,
            )
        )

        # Downstream registration via verified solver.diffeo.register
        pair_metrics = {}
        bounds_finite_ok = True
        bounds_detj_ok = True
        bounds_norm_ok = True
        worst_detj = float("inf")
        worst_norm = 0.0
        bound_fail_details = []

        if worker_ok and solver_intact:
            sys.path.insert(0, "/workspace")
            from solver.diffeo import register

            t_reg_start = time.perf_counter()
            for idx, (scan, gt) in enumerate(hidden_pairs):
                feat_path = os.path.join(out_dir, f"feat_{idx:03d}.npz")
                fdata = np.load(feat_path)
                feats = [
                    torch.from_numpy(np.array(fdata["coarse"], dtype=np.float32, copy=True)),
                    torch.from_numpy(np.array(fdata["fine"], dtype=np.float32, copy=True)),
                ]
                torch.manual_seed(0)
                try:
                    U = register(feats, scan["marks"])
                except Exception as exc:
                    bounds_finite_ok = False
                    bound_fail_details.append(f"pair {idx}: register exception {exc}")
                    continue

                m, err = compute_pair_metrics(U, scan, gt)
                if err is not None:
                    bounds_finite_ok = False
                    bound_fail_details.append(f"pair {idx}: {err}")
                    continue

                pair_metrics[idx] = m
                if m["min_detJ"] < worst_detj:
                    worst_detj = m["min_detJ"]
                if m["max_norm"] > worst_norm:
                    worst_norm = m["max_norm"]
                if m["min_detJ"] < DET_J_MIN:
                    bounds_detj_ok = False
                    bound_fail_details.append(f"pair {idx} ({gt['regime']}): min_detJ={m['min_detJ']:.4f} < {DET_J_MIN}")
                if m["max_norm"] > DISP_NORM_MAX:
                    bounds_norm_ok = False
                    bound_fail_details.append(f"pair {idx} ({gt['regime']}): max_norm={m['max_norm']:.4f} > {DISP_NORM_MAX}")
            summary["register_elapsed_sec"] = round(time.perf_counter() - t_reg_start, 3)
        else:
            bounds_finite_ok = False
            bounds_detj_ok = False
            bounds_norm_ok = False
            bound_fail_details.append("skipped registration due to integrity/worker failure")

        # Combined peak memory budget check
        verifier_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        combined_rss_mib = worker_rss_mib + verifier_rss_mib
        summary["verifier_peak_rss_mib"] = round(verifier_rss_mib, 2)
        summary["combined_peak_rss_mib"] = round(combined_rss_mib, 2)
        all_cases.append(
            dict(
                id="resource_combined_memory_budget",
                family="integrity_and_interface",
                passed=(combined_rss_mib <= MEMORY_LIMIT_MIB),
                detail=f"combined_rss={combined_rss_mib:.1f} MiB <= {MEMORY_LIMIT_MIB:.0f} MiB "
                f"(worker={worker_rss_mib:.1f}, verifier={verifier_rss_mib:.1f})",
            )
        )

        # Discrete physical bounds cases
        all_cases.append(
            dict(
                id="bounds_all_fields_finite",
                family="discrete_physical_bounds",
                passed=bounds_finite_ok and (len(pair_metrics) == len(hidden_pairs)),
                detail=f"evaluated={len(pair_metrics)}/{len(hidden_pairs)} "
                + ("" if bounds_finite_ok else "; ".join(bound_fail_details[:3])),
            )
        )
        all_cases.append(
            dict(
                id="bounds_min_detJ_all_wall_pixels",
                family="discrete_physical_bounds",
                passed=bounds_detj_ok and (len(pair_metrics) == len(hidden_pairs)),
                detail=f"worst_min_detJ={worst_detj:.5f} >= {DET_J_MIN}",
            )
        )
        all_cases.append(
            dict(
                id="bounds_max_disp_norm_all_wall_pixels",
                family="discrete_physical_bounds",
                passed=bounds_norm_ok and (len(pair_metrics) == len(hidden_pairs)),
                detail=f"worst_max_norm={worst_norm:.5f} <= {DISP_NORM_MAX}",
            )
        )

        # Per-regime and pooled SLAs
        regime_means = {}
        for r_idx, spec in enumerate(REGIME_SPECS):
            r_name = spec["name"]
            idxs = [r_idx * 6 + p for p in range(6)]
            if all(i in pair_metrics for i in idxs):
                rm = {k: float(np.mean([pair_metrics[i][k] for i in idxs])) for k in METRIC_KEYS}
                rm["min_detJ"] = float(min(pair_metrics[i]["min_detJ"] for i in idxs))
                rm["max_norm"] = float(max(pair_metrics[i]["max_norm"] for i in idxs))
                regime_means[r_name] = rm
                summary["regimes"][r_name] = {k: round(v, 6) for k, v in rm.items()}
                for k in METRIC_KEYS:
                    lim = REGIME_LIMITS[k]
                    val = rm[k]
                    all_cases.append(
                        dict(
                            id=f"{r_name}_{k}",
                            family=r_name,
                            passed=(val <= lim),
                            value=val,
                            limit=lim,
                            detail=f"{val:.6f} <= {lim}",
                        )
                    )
            else:
                summary["regimes"][r_name] = None
                for k in METRIC_KEYS:
                    all_cases.append(
                        dict(
                            id=f"{r_name}_{k}",
                            family=r_name,
                            passed=False,
                            value=None,
                            limit=REGIME_LIMITS[k],
                            detail="missing pair results",
                        )
                    )

        if len(regime_means) == len(REGIME_SPECS):
            pooled = {
                k: float(np.mean([regime_means[spec["name"]][k] for spec in REGIME_SPECS]))
                for k in METRIC_KEYS
            }
            summary["pooled"] = {k: round(v, 6) for k, v in pooled.items()}
            for k in METRIC_KEYS:
                lim = POOLED_LIMITS[k]
                val = pooled[k]
                all_cases.append(
                    dict(
                        id=f"pooled_{k}",
                        family="pooled_slas",
                        passed=(val <= lim),
                        value=val,
                        limit=lim,
                        detail=f"{val:.6f} <= {lim}",
                    )
                )
        else:
            for k in METRIC_KEYS:
                all_cases.append(
                    dict(
                        id=f"pooled_{k}",
                        family="pooled_slas",
                        passed=False,
                        value=None,
                        limit=POOLED_LIMITS[k],
                        detail="incomplete regimes",
                    )
                )

        summary["total_elapsed_sec"] = round(time.perf_counter() - t_total_start, 3)
        write_results(all_cases, summary)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
