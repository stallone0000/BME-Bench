"""Hidden verifier for paired transfer audit.

Evaluates candidate /workspace/survival.py freshly in an isolated worker subprocess against
4 hidden biomedical regimes x 8 independent centers (+ 1 repeated center for determinism)
plus CoxLoss integrity, backbone.py SHA-256 immutability, resource limits, and all 5 paired
error SLAs from CONTRACT.md.
"""
import time
START = time.monotonic()

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from regimes import CENTERS_PER_REGIME, N_HIST, REGIME_SPECS, generate_center


BACKBONE_SHA256 = "479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59"
HORIZONS = np.array([12.0, 36.0, 60.0], dtype=np.float64)
SURV_WEIGHTS = np.array([1.0, 0.0, -1.0], dtype=np.float64)

POOLED_LIMITS = {
    "preserve": 0.0615,
    "repair": 0.1645,
    "focal": 0.1745,
    "survival": 0.0135,
    "withdrawal": 0.02825
}

REGIME_LIMITS = {
    "referral": {
        "preserve": 0.06,
        "repair": 0.1545,
        "focal": 0.151,
        "survival": 0.01192,
        "withdrawal": 0.02645
    },
    "normalization": {
        "preserve": 0.059,
        "repair": 0.144,
        "focal": 0.155,
        "survival": 0.01278,
        "withdrawal": 0.0261
    },
    "contamination": {
        "preserve": 0.0645,
        "repair": 0.194,
        "focal": 0.193,
        "survival": 0.0155,
        "withdrawal": 0.032
    },
    "attrition": {
        "preserve": 0.066,
        "repair": 0.177,
        "focal": 0.21,
        "survival": 0.0146,
        "withdrawal": 0.0298
    }
}

WALL_LIMIT_SEC = 550.0
RSS_LIMIT_MIB = 3072.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_vmhwm_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def ref_cox_npll(a: float, score: np.ndarray, labels: np.ndarray) -> float:
    """Exact L(a, v) per CONTRACT.md with tied monthly risk sets."""
    events = labels[:, 0] == 1.0
    times = labels[:, 1]
    ev_times = times[events]
    ev_scores = score[events]
    av = a * score
    shift = float(np.max(av))
    exp_av = np.exp(av - shift)
    order = np.argsort(-times, kind="mergesort")
    t_sorted = times[order]
    csum = np.cumsum(exp_av[order])
    idx = np.searchsorted(-t_sorted, -ev_times, side="right") - 1
    log_d = np.log(csum[idx]) + shift
    return float(np.mean(log_d - a * ev_scores))


def ref_calibrate(score: np.ndarray, labels: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact convex minimizer b in [0.25, 2.0] (smaller minimizer on tie) and Breslow h."""
    events = labels[:, 0] == 1.0
    times = labels[:, 1]
    ev_times = times[events]

    grid = np.linspace(0.25, 2.0, 176)
    vals = [ref_cox_npll(float(g), score, labels) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 2)])
    hi = float(grid[min(len(grid) - 1, best_idx + 2)])
    res = minimize_scalar(
        lambda a: ref_cox_npll(float(a), score, labels),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-13, "maxiter": 500},
    )
    cand_points = [0.25, float(res.x), 2.0]
    cand_vals = [ref_cox_npll(c, score, labels) for c in cand_points]
    min_val = min(cand_vals)
    b_best = min(c for c, v in zip(cand_points, cand_vals) if v <= min_val + 1e-14)

    av = b_best * score
    shift = float(np.max(av))
    exp_av = np.exp(av - shift)
    order = np.argsort(-times, kind="mergesort")
    t_sorted = times[order]
    csum = np.cumsum(exp_av[order])
    idx = np.searchsorted(-t_sorted, -ev_times, side="right") - 1
    inv_d = np.exp(-shift) / csum[idx]
    h = np.array([float(np.sum(inv_d[ev_times <= u])) for u in HORIZONS], dtype=np.float64)
    return float(b_best), h


def compute_center_metrics(
    y: np.ndarray,
    z: np.ndarray,
    fault_mask: np.ndarray,
    focal_mask: np.ndarray,
    s_all: np.ndarray,
    r_all: np.ndarray,
    b: float,
    h: np.ndarray,
    B: float,
    H: np.ndarray,
    labels: np.ndarray,
    net,
) -> Dict[str, float]:
    """Compute the 5 paired audit errors for a single center strictly per CONTRACT.md."""
    obs = ~np.isnan(z)
    clean_mask = obs & (~fault_mask) & (~focal_mask)
    bad_mask = obs & fault_mask
    preserve = float(np.mean(np.abs(y[clean_mask] - z[clean_mask])))
    repair = float(np.mean(np.abs(y[bad_mask] - z[bad_mask])))

    localized = obs & focal_mask & ~fault_mask
    focal = float(np.mean(np.abs(y[localized] - z[localized])))

    s_eval = s_all[N_HIST:]
    r_eval = r_all[N_HIST:]
    S_cand = np.exp(-h[None, :] * np.exp(b * s_eval[:, None]))
    S_ref = np.exp(-H[None, :] * np.exp(B * r_eval[:, None]))
    if not np.all(np.isfinite(S_cand)) or np.any(S_cand < 0.0) or np.any(S_cand > 1.0):
        raise ValueError("Candidate survival probabilities out of [0, 1] or non-finite")
    if np.any(np.diff(S_cand, axis=1) > 1e-12):
        raise ValueError("Candidate survival probabilities are not nonincreasing with horizon")
    err = S_cand - S_ref
    surv = float(np.mean(np.abs(err) + np.maximum(SURV_WEIGHTS[None, :] * err, 0.0)))

    y_eval = y[N_HIST:]
    z_eval = z[N_HIST:]
    obs_eval = ~np.isnan(z_eval)
    stream_means = []
    for m in range(3):
        other = [k for k in range(3) if k != m]
        has_m = obs_eval[:, m, :].any(axis=1)
        has_other = obs_eval[:, other, :].any(axis=(1, 2))
        elig = has_m & has_other
        ym_drop = y_eval[elig].copy()
        zm_drop = z_eval[elig].copy()
        ym_drop[:, m, :] = np.nan
        zm_drop[:, m, :] = np.nan
        s_minus = net.scores(ym_drop)
        r_minus = net.scores(zm_drop)
        diff_w = np.abs(b * (s_eval[elig] - s_minus) - B * (r_eval[elig] - r_minus))
        stream_means.append(float(np.mean(diff_w)))
    withdrawal = float(np.mean(stream_means))

    return {
        "preserve": preserve,
        "repair": repair,
        "focal": focal,
        "survival": surv,
        "withdrawal": withdrawal,
    }


def main() -> int:
    t0 = START
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    results_path = log_dir / "results.json"
    reward_path = log_dir / "reward.txt"

    cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, int]] = {}

    def record(family: str, name: str, passed: bool, detail: str) -> None:
        cases.append({"family": family, "name": name, "status": "pass" if passed else "fail", "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize(extra: Dict[str, Any] | None = None) -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["status"] == "pass")
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload: Dict[str, Any] = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
        }
        if extra:
            payload.update(extra)
        results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        reward_path.write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(f"VERIFIER_SUMMARY reward={reward:.1f} pass={n_pass}/{total} fail={n_fail}")
        return 0

    backbone_path = Path("/workspace/backbone.py")
    if not backbone_path.exists():
        record("integrity_and_interface", "backbone_sha256_pre", False, "Missing /workspace/backbone.py")
        return finalize()
    sha_pre = _sha256_file(backbone_path)
    record("integrity_and_interface", "backbone_sha256_pre", sha_pre == BACKBONE_SHA256, f"sha256={sha_pre}")
    if sha_pre != BACKBONE_SHA256:
        return finalize()

    sys.path.insert(0, "/workspace")
    import torch
    torch.set_num_threads(1)
    from backbone import MultimodalSurvivalLearner
    net = MultimodalSurvivalLearner()

    worker_vmhwm_mib = 0.0
    worker_proc = None
    extra_meta: Dict[str, Any] = {"regimes": {}, "pooled": {}, "resources": {}}

    with tempfile.TemporaryDirectory(prefix="bme269_eval_") as tmpdir:
        tmp = Path(tmpdir)
        worker_script = Path(__file__).resolve().parent / "worker.py"
        env = os.environ.copy()
        env.update(
            {
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        worker_proc = subprocess.Popen(
            [sys.executable, str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            env=env,
            cwd="/workspace",
        )

        def rpc(msg: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal worker_vmhwm_mib
            assert worker_proc is not None and worker_proc.stdin is not None and worker_proc.stdout is not None
            worker_proc.stdin.write(json.dumps(msg) + "\n")
            worker_proc.stdin.flush()
            line = worker_proc.stdout.readline()
            if not line:
                raise RuntimeError("Worker terminated unexpectedly.")
            resp = json.loads(line)
            if "vmhwm_mib" in resp:
                worker_vmhwm_mib = max(worker_vmhwm_mib, float(resp["vmhwm_mib"]))
            return resp

        try:
            init_line = worker_proc.stdout.readline()
            if not init_line:
                record("integrity_and_interface", "worker_import_survival", False, "Worker crashed on import")
                return finalize()
            init_resp = json.loads(init_line)
            if not init_resp.get("ok"):
                record("integrity_and_interface", "worker_import_survival", False, init_resp.get("error", "import failed"))
                return finalize()
            record("integrity_and_interface", "worker_import_survival", True, f"has_joint={init_resp['has_joint']} has_single={init_resp['has_single']}")
            record(
                "integrity_and_interface",
                "coxloss_is_nn_module",
                bool(init_resp.get("is_nn_module")),
                f"is_nn_module={init_resp.get('is_nn_module')}",
            )
            has_entry = bool(init_resp.get("has_joint") or init_resp.get("has_single"))
            record(
                "integrity_and_interface",
                "restore_entrypoint_present",
                has_entry,
                f"joint={init_resp.get('has_joint')} single={init_resp.get('has_single')}",
            )
            if not (init_resp.get("is_nn_module") and has_entry):
                return finalize()

            regime_vectors: Dict[str, Dict[str, float]] = {}
            repeat_ref_data = None
            repeat_first_y = None
            repeat_first_b = None
            repeat_first_h = None

            cal_ok_count = 0
            cal_failures: List[str] = []
            restore_failures: List[str] = []
            loss_checked = False

            for spec in REGIME_SPECS:
                rname = spec["name"]
                center_metrics_list: List[Dict[str, float]] = []

                for cidx in range(CENTERS_PER_REGIME):
                    center = generate_center(spec, cidx, net)
                    r_all = net.scores(center.z_true)
                    B_ref, H_ref = ref_calibrate(r_all[:N_HIST], center.labels)

                    if not loss_checked:
                        loss_checked = True
                        sub_s = net.scores(center.x_local[:64])
                        sub_l = center.labels[:64].copy()
                        if np.sum(sub_l[:, 0]) < 1.0:
                            sub_l[0, 0] = 1.0
                        ref_l1 = ref_cox_npll(1.0, sub_s, sub_l)
                        p_path = str(tmp / "loss_pred.npy")
                        l_path = str(tmp / "loss_lab.npy")
                        np.save(p_path, sub_s)
                        np.save(l_path, sub_l)
                        lresp = rpc({"cmd": "check_loss", "pred_path": p_path, "labels_path": l_path})
                        if not lresp.get("ok"):
                            record("integrity_and_interface", "coxloss_64row_exact", False, lresp.get("error", "failed"))
                        else:
                            err_fwd = abs(float(lresp["forward"]) - ref_l1)
                            err_npll = abs(float(lresp["npll"]) - ref_l1)
                            ok_loss = (err_fwd <= 1e-10) and (err_npll <= 1e-10)
                            record(
                                "integrity_and_interface",
                                "coxloss_64row_exact",
                                ok_loss,
                                f"ref={ref_l1:.12f} err_fwd={err_fwd:.2e} err_npll={err_npll:.2e} (tol=1e-10)",
                            )

                    cp_path = str(tmp / "central.npy")
                    lp_path = str(tmp / "local.npy")
                    xp_path = str(tmp / "x.npy")
                    out_path = str(tmp / "y.npy")
                    np.save(cp_path, center.central_panel)
                    np.save(lp_path, center.local_panel)
                    np.save(xp_path, center.x_local)

                    rresp = rpc({"cmd": "restore", "central_path": cp_path, "local_path": lp_path, "x_path": xp_path, "out_path": out_path})
                    if not rresp.get("ok"):
                        restore_failures.append(f"{rname}[{cidx}]: {rresp.get('error')}")
                        continue
                    y_cand = np.load(out_path)

                    s_all = net.scores(y_cand)
                    s_hist = np.ascontiguousarray(s_all[:N_HIST], dtype=np.float64)
                    sp_path = str(tmp / "score_hist.npy")
                    lab_path = str(tmp / "labels_hist.npy")
                    np.save(sp_path, s_hist)
                    np.save(lab_path, center.labels)

                    cresp = rpc({"cmd": "calibrate", "score_path": sp_path, "labels_path": lab_path})
                    if not cresp.get("ok"):
                        cal_failures.append(f"{rname}[{cidx}]: {cresp.get('error')}")
                        continue
                    b_cand = float(cresp["b"])
                    h_cand = np.asarray(cresp["h"], dtype=np.float64)

                    b_exact, h_exact = ref_calibrate(s_hist, center.labels)
                    b_err = abs(b_cand - b_exact)
                    h_err = float(np.max(np.abs(h_cand - h_exact)))
                    bounds_ok = (
                        (0.25 <= b_cand <= 2.0)
                        and (0.0 < h_cand[0] <= h_cand[1] <= h_cand[2] <= 20.0)
                        and (b_err <= 1e-5)
                        and (h_err <= 1e-5)
                    )
                    if not bounds_ok:
                        cal_failures.append(
                            f"{rname}[{cidx}]: b={b_cand:.6f} (exact={b_exact:.6f}, err={b_err:.2e}), "
                            f"h={h_cand.tolist()} (exact={h_exact.tolist()}, max_err={h_err:.2e})"
                        )
                        continue
                    cal_ok_count += 1

                    if repeat_ref_data is None:
                        repeat_ref_data = center
                        repeat_first_y = y_cand.copy()
                        repeat_first_b = b_cand
                        repeat_first_h = h_cand.copy()

                    try:
                        cm = compute_center_metrics(
                            y_cand,
                            center.z_true,
                            center.fault_mask,
                            center.focal_mask,
                            s_all,
                            r_all,
                            b_cand,
                            h_cand,
                            B_ref,
                            H_ref,
                            center.labels,
                            net,
                        )
                        center_metrics_list.append(cm)
                    except Exception as exc:
                        restore_failures.append(f"{rname}[{cidx}] metrics: {exc}")

                if len(center_metrics_list) == CENTERS_PER_REGIME:
                    reg_vec = {
                        "preserve": float(np.mean([m["preserve"] for m in center_metrics_list])),
                        "repair": float(np.mean([m["repair"] for m in center_metrics_list])),
                        "focal": float(np.mean([m["focal"] for m in center_metrics_list])),
                        "survival": float(np.mean([m["survival"] for m in center_metrics_list])),
                        "withdrawal": float(np.mean([m["withdrawal"] for m in center_metrics_list])),
                    }
                    regime_vectors[rname] = reg_vec
                    extra_meta["regimes"][rname] = reg_vec

                    for metric_key, limit in REGIME_LIMITS[rname].items():
                        val = reg_vec[metric_key]
                        headroom = (limit - val) / limit * 100.0
                        record(
                            f"regime_{rname}",
                            f"{rname}_{metric_key}",
                            val <= limit,
                            f"val={val:.5f} <= {limit:.5f} (headroom={headroom:+.1f}%)",
                        )
                else:
                    record(
                        f"regime_{rname}",
                        f"{rname}_complete",
                        False,
                        f"Only {len(center_metrics_list)}/{CENTERS_PER_REGIME} centers completed",
                    )

            record(
                "integrity_and_interface",
                "all_32_restorations_valid",
                len(restore_failures) == 0,
                "OK" if not restore_failures else "; ".join(restore_failures[:3]),
            )
            record(
                "calibration_accuracy",
                "all_32_calibrations_exact",
                cal_ok_count == len(REGIME_SPECS) * CENTERS_PER_REGIME and len(cal_failures) == 0,
                f"passed={cal_ok_count}/32" + ("" if not cal_failures else f"; {cal_failures[0]}"),
            )

            if len(regime_vectors) == len(REGIME_SPECS):
                pooled = {
                    k: float(np.mean([regime_vectors[spec["name"]][k] for spec in REGIME_SPECS]))
                    for k in POOLED_LIMITS
                }
                extra_meta["pooled"] = pooled
                for metric_key, limit in POOLED_LIMITS.items():
                    val = pooled[metric_key]
                    headroom = (limit - val) / limit * 100.0
                    record(
                        "pooled_4_regimes_slas",
                        f"pooled_{metric_key}",
                        val <= limit,
                        f"val={val:.5f} <= {limit:.5f} (headroom={headroom:+.1f}%)",
                    )
            else:
                record("pooled_4_regimes_slas", "pooled_complete", False, f"Only {len(regime_vectors)}/4 regimes evaluated")

            if repeat_ref_data is not None and repeat_first_y is not None:
                cp_path = str(tmp / "rep_central.npy")
                lp_path = str(tmp / "rep_local.npy")
                xp_path = str(tmp / "rep_x.npy")
                out_path = str(tmp / "rep_y.npy")
                np.save(cp_path, repeat_ref_data.central_panel)
                np.save(lp_path, repeat_ref_data.local_panel)
                np.save(xp_path, repeat_ref_data.x_local)
                rrep = rpc({"cmd": "restore", "central_path": cp_path, "local_path": lp_path, "x_path": xp_path, "out_path": out_path})
                if not rrep.get("ok"):
                    record("determinism_and_statelessness", "repeat_center_restore", False, rrep.get("error", "failed"))
                else:
                    y_rep = np.load(out_path)
                    same_mask = bool(np.array_equal(np.isnan(y_rep), np.isnan(repeat_first_y)))
                    obs = ~np.isnan(repeat_first_y)
                    max_diff_y = float(np.max(np.abs(y_rep[obs] - repeat_first_y[obs]))) if same_mask else float("inf")
                    record(
                        "determinism_and_statelessness",
                        "repeat_center_restore",
                        same_mask and (max_diff_y <= 1e-12),
                        f"same_mask={same_mask} max_abs_diff={max_diff_y:.2e} (tol=1e-12)",
                    )
                    s_rep = np.ascontiguousarray(net.scores(y_rep)[:N_HIST], dtype=np.float64)
                    sp_path = str(tmp / "rep_score.npy")
                    lab_path = str(tmp / "rep_labels.npy")
                    np.save(sp_path, s_rep)
                    np.save(lab_path, repeat_ref_data.labels)
                    crep = rpc({"cmd": "calibrate", "score_path": sp_path, "labels_path": lab_path})
                    if not crep.get("ok"):
                        record("determinism_and_statelessness", "repeat_center_calibrate", False, crep.get("error", "failed"))
                    else:
                        db = abs(float(crep["b"]) - float(repeat_first_b))
                        dh = float(np.max(np.abs(np.asarray(crep["h"], dtype=np.float64) - repeat_first_h)))
                        record(
                            "determinism_and_statelessness",
                            "repeat_center_calibrate",
                            (db <= 1e-12) and (dh <= 1e-12),
                            f"db={db:.2e} dh={dh:.2e} (tol=1e-12)",
                        )
            else:
                record("determinism_and_statelessness", "repeat_center_restore", False, "No initial center succeeded")

            qresp = rpc({"cmd": "quit"})
            code = worker_proc.wait(timeout=10)
            record("integrity_and_interface", "clean_worker_exit",
                   code == 0 and qresp.get("ok") and worker_vmhwm_mib > 0,
                   f"exit code {code}")

        finally:
            if worker_proc is not None and worker_proc.poll() is None:
                worker_proc.kill()
                worker_proc.wait()

    sha_post = _sha256_file(backbone_path) if backbone_path.exists() else "missing"
    record("integrity_and_interface", "backbone_sha256_post", sha_post == BACKBONE_SHA256, f"sha256={sha_post}")

    elapsed_sec = time.monotonic() - t0
    grader_vmhwm_mib = _read_vmhwm_mib()
    total_rss_mib = grader_vmhwm_mib + worker_vmhwm_mib
    extra_meta["resources"] = {
        "elapsed_sec": round(elapsed_sec, 3),
        "grader_vmhwm_mib": round(grader_vmhwm_mib, 2),
        "worker_vmhwm_mib": round(worker_vmhwm_mib, 2),
        "summed_peak_rss_mib": round(total_rss_mib, 2),
    }
    record(
        "resource_and_memory_budget",
        "summed_peak_rss_under_3072mib",
        total_rss_mib <= RSS_LIMIT_MIB,
        f"grader={grader_vmhwm_mib:.1f} + worker={worker_vmhwm_mib:.1f} = {total_rss_mib:.1f} MiB <= {RSS_LIMIT_MIB:.0f} MiB",
    )
    record(
        "resource_and_memory_budget",
        "wall_time_under_550s",
        elapsed_sec <= WALL_LIMIT_SEC,
        f"elapsed={elapsed_sec:.2f}s <= {WALL_LIMIT_SEC:.0f}s",
    )

    return finalize(extra_meta)


if __name__ == "__main__":
    raise SystemExit(main())
