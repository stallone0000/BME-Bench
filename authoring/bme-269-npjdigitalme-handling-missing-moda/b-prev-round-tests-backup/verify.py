"""Independent paired survival service audit."""
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

START = time.monotonic()

import numpy as np

from generator import (
    CENTERS_PER_REGIME,
    HORIZONS,
    LIMITS,
    REGIMES,
    exact_calibrate,
    exact_cox_nll,
    generate_center,
)
from worker import get_peak_rss_kib, recv_msg, send_msg

WORKSPACE = "/workspace"
BACKBONE_SHA256 = "479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59"
LOG_DIR = "/logs/verifier"
MAX_RSS_MIB = 3072.0
MAX_WALL_SEC = 550.0
SHUTDOWN_LIMIT_SEC = 10.0


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_backbone_learner(path: str):
    spec = importlib.util.spec_from_file_location("verified_backbone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MultimodalSurvivalLearner()


def compute_center_errors(center: dict, y: np.ndarray, b: float, h: np.ndarray, net) -> dict:
    z = center["z"]
    obs = ~center["miss_mask"]
    fault = center["fault_mask"] & obs
    focal = center["focal_mask"] & (~center["fault_mask"]) & obs
    clean = (~center["fault_mask"]) & (~center["focal_mask"]) & obs

    err = np.abs(y - z)
    preserve = float(np.mean(err[clean]))
    repair = float(np.mean(err[fault]))
    focal_err = float(np.mean(err[focal]))

    s_eval = net.scores(y[1024:].copy()).astype(np.float64, copy=False)
    r_all = center["r_all"]
    B, H = center["B_ref"], center["H_ref"]

    # Survival error on evaluation subjects (rows 1024..2559)
    r_eval = r_all[1024:]
    surv_s = np.exp(-h[None, :] * np.exp(b * s_eval[:, None]))
    surv_r = np.exp(-H[None, :] * np.exp(B * r_eval[:, None]))

    surv_valid = bool(
        np.all(np.isfinite(surv_s))
        and np.all(surv_s >= 0.0)
        and np.all(surv_s <= 1.0)
        and np.all(surv_s[:, 0] >= surv_s[:, 1])
        and np.all(surv_s[:, 1] >= surv_s[:, 2])
    )

    e = surv_s - surv_r
    w = np.array([1.0, 0.0, -1.0], dtype=np.float64)
    surv_err = float(np.mean(np.abs(e) + np.maximum(w[None, :] * e, 0.0)))

    # Withdrawal error on evaluation subjects
    y_eval = y[1024:]
    z_eval = center["z_masked"][1024:]
    obs_eval = obs[1024:]
    stream_means = []
    for m in range(3):
        in_m = np.any(obs_eval[:, m, :], axis=1)
        in_other = np.any(np.delete(obs_eval, m, axis=1), axis=(1, 2))
        elig = in_m & in_other
        ym = y_eval[elig].copy()
        zm = z_eval[elig].copy()
        ym[:, m, :] = np.nan
        zm[:, m, :] = np.nan
        s_m = net.scores(ym).astype(np.float64, copy=False)
        r_m = net.scores(zm).astype(np.float64, copy=False)
        stream_means.append(float(np.mean(np.abs(b * (s_eval[elig] - s_m) - B * (r_eval[elig] - r_m)))))
    withdraw_err = float(np.mean(stream_means))

    return dict(
        Preserve=preserve,
        Repair=repair,
        Focal=focal_err,
        Survival=surv_err,
        Withdrawal=withdraw_err,
        surv_valid=surv_valid,
    )


def write_outputs(cases, families, extra=None):
    os.makedirs(LOG_DIR, exist_ok=True)
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    all_ok = (n_total > 0 and n_fail == 0)

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    if extra:
        payload.update(extra)

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_ok else "0.0\n")
    return all_ok


def main():
    t_start = START
    cases = []
    families = {}

    def record(family: str, name: str, passed: bool, detail: str = ""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # 1. Integrity check on backbone.py and survival.py
    backbone_path = os.path.join(WORKSPACE, "backbone.py")
    survival_path = os.path.join(WORKSPACE, "survival.py")
    backbone_ok = os.path.isfile(backbone_path) and (file_sha256(backbone_path) == BACKBONE_SHA256)
    record(
        "integrity_and_interface",
        "backbone_byte_identical",
        backbone_ok,
        f"sha256={file_sha256(backbone_path) if os.path.isfile(backbone_path) else 'MISSING'}",
    )
    survival_exists = os.path.isfile(survival_path)
    record("integrity_and_interface", "survival_exists", survival_exists, survival_path)

    if not (backbone_ok and survival_exists):
        write_outputs(cases, families, {"abort_reason": "integrity_check_failed"})
        return 0

    net = load_backbone_learner(backbone_path)

    # 2. Spawn isolated candidate worker with dedicated OS pipes
    p_to_w_r, p_to_w_w = os.pipe()
    w_to_p_r, w_to_p_w = os.pipe()
    worker_log_f = tempfile.NamedTemporaryFile(prefix="bme_worker_", suffix=".log", delete=False)
    worker_log_path = worker_log_f.name

    proc = None
    worker_peak_rss_kib = 0
    worker_exit_ok = False
    worker_shutdown_sec = 0.0
    regime_results = {}
    pooled_results = {}
    setting_metrics = {}
    interface_mode = "unknown"

    try:
        worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        proc = subprocess.Popen(
            [sys.executable, worker_script, "--in-fd", str(p_to_w_r), "--out-fd", str(w_to_p_w), "--workspace", WORKSPACE],
            pass_fds=(p_to_w_r, w_to_p_w),
            stdin=subprocess.DEVNULL,
            stdout=worker_log_f,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
        )
        os.close(p_to_w_r)
        os.close(w_to_p_w)

        init_meta, _ = recv_msg(w_to_p_r)
        import_ok = bool(init_meta.get("ok")) and init_meta.get("mode") in ("joint", "single")
        interface_mode = init_meta.get("mode", "error")
        record(
            "integrity_and_interface",
            "worker_import_and_entrypoint",
            import_ok,
            f"mode={interface_mode}" if import_ok else init_meta.get("error", "missing entrypoint"),
        )
        if not import_ok:
            raise RuntimeError(init_meta.get("error", "worker import failed"))

        # 3. Generate center 0 first and verify CoxLoss.forward & neg_par_log_likelihood on 64-row uncorrected local subset
        first_center = generate_center(REGIMES[0], 0, net)
        sub64_scores = net.scores(first_center["x"][:64]).astype(np.float64, copy=False)
        sub64_labels = first_center["labels"][:64].copy()
        ref_nll_64 = exact_cox_nll(1.0, sub64_scores, sub64_labels)

        send_msg(p_to_w_w, {"cmd": "CHECK_COX"}, [sub64_scores, sub64_labels])
        cox_meta, _ = recv_msg(w_to_p_r)
        if cox_meta.get("ok"):
            fwd_diff = abs(float(cox_meta["forward_val"]) - ref_nll_64)
            nll_diff = abs(float(cox_meta["nll_val"]) - ref_nll_64)
            cox_ok = (fwd_diff <= 1e-10) and (nll_diff <= 1e-10)
            record(
                "integrity_and_interface",
                "coxloss_64row_exact",
                cox_ok,
                f"ref={ref_nll_64:.12f}, fwd_diff={fwd_diff:.3e}, nll_diff={nll_diff:.3e}",
            )
        else:
            record("integrity_and_interface", "coxloss_64row_exact", False, cox_meta.get("error", "CHECK_COX failed"))

        # 4. Run all 4 regimes x 8 centers = 32 centers
        repeat_target = ("Contamination", 5)
        repeat_center = None
        saved_repeat = None
        all_restore_iface_ok = True
        all_calib_ok = True
        all_surv_valid = True
        max_b_diff = 0.0
        max_h_diff = 0.0
        first_iface_err = ""
        first_calib_err = ""

        for reg in REGIMES:
            reg_center_metrics = []
            for ci in range(CENTERS_PER_REGIME):
                if time.monotonic() - t_start > MAX_WALL_SEC:
                    raise TimeoutError("Exceeded 550s wall-time budget during evaluation")

                center = first_center if (reg == REGIMES[0] and ci == 0) else generate_center(reg, ci, net)

                send_msg(p_to_w_w, {"cmd": "RESTORE"}, [center["central"], center["local"], center["x"]])
                r_meta, r_arrs = recv_msg(w_to_p_r)
                if not r_meta.get("ok"):
                    all_restore_iface_ok = False
                    if not first_iface_err:
                        first_iface_err = f"{reg}/{ci}: {r_meta.get('error', 'restore failed')}"
                    raise RuntimeError(first_iface_err)
                y = r_arrs[0]

                s_hist = net.scores(y[:1024].copy()).astype(np.float64, copy=False)
                send_msg(p_to_w_w, {"cmd": "CALIBRATE"}, [s_hist, center["labels"]])
                c_meta, c_arrs = recv_msg(w_to_p_r)
                if not c_meta.get("ok"):
                    all_calib_ok = False
                    if not first_calib_err:
                        first_calib_err = f"{reg}/{ci}: {c_meta.get('error', 'calibrate failed')}"
                    raise RuntimeError(first_calib_err)
                b_cand = float(c_meta["b"])
                h_cand = c_arrs[0]

                # Verify calibration accuracy & bounds against exact minimizer of candidate's s_hist
                b_exp, h_exp = exact_calibrate(s_hist, center["labels"])
                b_diff = abs(b_cand - b_exp)
                h_diff = float(np.max(np.abs(h_cand - h_exp)))
                max_b_diff = max(max_b_diff, b_diff)
                max_h_diff = max(max_h_diff, h_diff)
                bounds_ok = (
                    0.25 <= b_cand <= 2.0
                    and 0.0 < h_cand[0] <= h_cand[1] <= h_cand[2] <= 20.0
                )
                if not (b_diff <= 1e-5 and h_diff <= 1e-5 and bounds_ok):
                    all_calib_ok = False
                    if not first_calib_err:
                        first_calib_err = (
                            f"{reg}/{ci}: b_diff={b_diff:.3e}, h_diff={h_diff:.3e}, "
                            f"b={b_cand:.6f}, h={h_cand.tolist()}"
                        )

                metrics = compute_center_errors(center, y, b_cand, h_cand, net)
                if not metrics["surv_valid"]:
                    all_surv_valid = False
                reg_center_metrics.append(metrics)
                setting_metrics.setdefault(center["setting"], []).append(metrics)

                if (reg, ci) == repeat_target:
                    repeat_center = center
                    saved_repeat = (y.copy(), b_cand, h_cand.copy())

            avg_reg = {
                k: float(np.mean([m[k] for m in reg_center_metrics]))
                for k in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal")
            }
            regime_results[reg] = avg_reg

        record(
            "integrity_and_interface",
            "restore_interface_and_mask_all_32",
            all_restore_iface_ok,
            "all 32 centers valid" if all_restore_iface_ok else first_iface_err,
        )
        record(
            "calibration_validity",
            "calibration_exact_and_bounds_all_32",
            all_calib_ok,
            f"max_b_diff={max_b_diff:.3e}, max_h_diff={max_h_diff:.3e}" if all_calib_ok else first_calib_err,
        )
        record(
            "calibration_validity",
            "survival_curves_valid_monotone_all_32",
            all_surv_valid,
            "all evaluation survival curves finite, in [0,1], nonincreasing" if all_surv_valid else "invalid survival curve detected",
        )

        # 5. Determinism / statelessness check: repeat hard Setting-2 center AFTER all 32 centers!
        send_msg(p_to_w_w, {"cmd": "RESTORE"}, [repeat_center["central"], repeat_center["local"], repeat_center["x"]])
        rep_r_meta, rep_r_arrs = recv_msg(w_to_p_r)
        if not rep_r_meta.get("ok"):
            record("determinism_statelessness", "repeat_center_restore_1e-12", False, rep_r_meta.get("error", "repeat restore failed"))
            record("determinism_statelessness", "repeat_center_calibrate_1e-12", False, "skipped after restore error")
        else:
            y_rep = rep_r_arrs[0]
            y_orig, b_orig, h_orig = saved_repeat
            mask_same = bool(np.array_equal(np.isnan(y_rep), np.isnan(y_orig)))
            obs0 = ~np.isnan(y_orig)
            y_max_diff = float(np.max(np.abs(y_rep[obs0] - y_orig[obs0]))) if mask_same else float("inf")
            record(
                "determinism_statelessness",
                "repeat_center_restore_1e-12",
                mask_same and (y_max_diff <= 1e-12),
                f"target={repeat_target}, mask_same={mask_same}, max_abs_diff={y_max_diff:.3e}",
            )

            s_hist_rep = net.scores(y_rep[:1024].copy()).astype(np.float64, copy=False)
            send_msg(p_to_w_w, {"cmd": "CALIBRATE"}, [s_hist_rep, repeat_center["labels"]])
            rep_c_meta, rep_c_arrs = recv_msg(w_to_p_r)
            if not rep_c_meta.get("ok"):
                record("determinism_statelessness", "repeat_center_calibrate_1e-12", False, rep_c_meta.get("error", "repeat calibrate failed"))
            else:
                b_rep = float(rep_c_meta["b"])
                h_rep = rep_c_arrs[0]
                b_rdiff = abs(b_rep - b_orig)
                h_rdiff = float(np.max(np.abs(h_rep - h_orig)))
                record(
                    "determinism_statelessness",
                    "repeat_center_calibrate_1e-12",
                    (b_rdiff <= 1e-12) and (h_rdiff <= 1e-12),
                    f"target={repeat_target}, b_diff={b_rdiff:.3e}, h_diff={h_rdiff:.3e}",
                )

        # 6. Score the 4 regime families & Pooled family against exact CONTRACT limits
        for reg in REGIMES:
            fam_name = f"regime_{reg}"
            for metric in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal"):
                val = regime_results[reg][metric]
                lim = LIMITS[reg][metric]
                hr = (1.0 - val / lim) * 100.0
                record(
                    fam_name,
                    f"{reg}_{metric}",
                    val <= lim,
                    f"val={val:.6f} <= lim={lim:.5f} (headroom={hr:+.2f}%)",
                )

        pooled_results = {
            metric: float(np.mean([regime_results[r][metric] for r in REGIMES]))
            for metric in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal")
        }
        for metric in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal"):
            val = pooled_results[metric]
            lim = LIMITS["Pooled"][metric]
            hr = (1.0 - val / lim) * 100.0
            record(
                "pooled_and_resources",
                f"Pooled_{metric}",
                val <= lim,
                f"val={val:.6f} <= lim={lim:.5f} (headroom={hr:+.2f}%)",
            )

        # 7. Clean worker shutdown within 10s + peak RSS + wall time check
        t_shut = time.monotonic()
        send_msg(p_to_w_w, {"cmd": "SHUTDOWN"})
        s_meta, _ = recv_msg(w_to_p_r)
        worker_peak_rss_kib = int(s_meta.get("peak_rss_kib", 0))
        try:
            rc = proc.wait(timeout=SHUTDOWN_LIMIT_SEC)
            worker_shutdown_sec = time.monotonic() - t_shut
            worker_exit_ok = (rc == 0) and (worker_shutdown_sec <= SHUTDOWN_LIMIT_SEC)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            worker_shutdown_sec = time.monotonic() - t_shut
            worker_exit_ok = False

    except Exception as exc:
        record("integrity_and_interface", "execution_completed", False, f"{type(exc).__name__}: {exc}")
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
    finally:
        for fd in (p_to_w_w, w_to_p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        worker_log_f.close()
        try:
            os.unlink(worker_log_path)
        except OSError:
            pass

    record("integrity_and_interface", "backbone_after_worker",
           os.path.isfile(backbone_path) and file_sha256(backbone_path) == BACKBONE_SHA256,
           "post-execution digest")
    wall_sec = time.monotonic() - t_start
    grader_peak_rss_kib = get_peak_rss_kib()
    # Also capture RUSAGE_CHILDREN as fallback if worker exited abruptly
    child_ru_kib = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    eff_worker_rss_kib = max(worker_peak_rss_kib, child_ru_kib)
    total_rss_mib = (grader_peak_rss_kib + eff_worker_rss_kib) / 1024.0

    record(
        "pooled_and_resources",
        "worker_clean_shutdown_10s",
        worker_exit_ok,
        f"shutdown_sec={worker_shutdown_sec:.3f}",
    )
    record(
        "pooled_and_resources",
        "peak_rss_le_3072_mib",
        total_rss_mib <= MAX_RSS_MIB,
        f"total={total_rss_mib:.1f} MiB (grader={grader_peak_rss_kib/1024:.1f}, worker={eff_worker_rss_kib/1024:.1f})",
    )
    record(
        "pooled_and_resources",
        "wall_time_le_550s",
        wall_sec <= MAX_WALL_SEC,
        f"wall_sec={wall_sec:.2f}",
    )

    setting_summary = {}
    for st_name, mlist in setting_metrics.items():
        if mlist:
            setting_summary[st_name] = {
                k: float(np.mean([m[k] for m in mlist]))
                for k in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal")
            }

    all_ok = write_outputs(
        cases,
        families,
        extra={
            "interface_mode": interface_mode,
            "metrics": {"Pooled": pooled_results, **regime_results},
            "acquisition_settings": setting_summary,
            "resources": {
                "wall_sec": round(wall_sec, 3),
                "worker_shutdown_sec": round(worker_shutdown_sec, 3),
                "grader_peak_rss_mib": round(grader_peak_rss_kib / 1024.0, 2),
                "worker_peak_rss_mib": round(eff_worker_rss_kib / 1024.0, 2),
                "total_peak_rss_mib": round(total_rss_mib, 2),
            },
        },
    )

    # Concise console summary
    print(f"Verifier complete: {'PASS (1.0)' if all_ok else 'FAIL (0.0)'} | mode={interface_mode} | wall={wall_sec:.2f}s | rss={total_rss_mib:.1f} MiB")
    if pooled_results:
        print(f"{'Row':14s} | {'Preserve':>17s} | {'Repair':>17s} | {'Focal':>17s} | {'Survival':>17s} | {'Withdrawal':>17s}")
        print("-" * 113)
        for row in ("Pooled",) + REGIMES:
            src = pooled_results if row == "Pooled" else regime_results[row]
            parts = []
            for m in ("Preserve", "Repair", "Focal", "Survival", "Withdrawal"):
                val = src[m]
                lim = LIMITS[row][m]
                hr = (1.0 - val / lim) * 100.0
                mark = " " if val <= lim else "!"
                parts.append(f"{val:.5f} ({hr:+5.1f}%){mark}")
            print(f"{row:14s} | " + " | ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
