"""Main independent hidden verifier for chest subtraction visual grounding."""

import argparse
import json
import os
import struct
import subprocess
import sys
import time
import numpy as np

from golden_readers import (
    GOLDEN_PREFIX_SHA256,
    fixed_covariance,
    fixed_read,
    verify_prefix,
)
from hidden_phantom import REGIMES, generate_site

METRIC_BOUNDS = {
    "Covariance": (0.315, 0.345),
    "Miss": (0.265, 0.335),
    "False": (0.388, 0.490),
    "Field": (0.460, 0.540),
    "Spatial": (0.195, 0.236),
    "Contrast": (0.395, 0.480),
}

MEM_LIMIT_MIB = 3072.0
INNER_TIME_LIMIT_SEC = 575.0
SITES_PER_REGIME = 2
N_CAL = 128
N_TEST = 256
# Independent fixed RNG seeds (24 sites across 12 regimes)
BASE_SEED = 73910421


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _read_exact(stream, nbytes):
    chunks = []
    rem = nbytes
    while rem > 0:
        part = stream.read(rem)
        if not part:
            return None
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def _send_msg(stream, meta, arrays=None):
    arrays = arrays or {}
    meta = dict(meta)
    arr_specs = {}
    raw_chunks = []
    for name, arr in arrays.items():
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        raw = c_arr.tobytes(order="C")
        arr_specs[name] = {"shape": list(c_arr.shape), "nbytes": len(raw)}
        raw_chunks.append(raw)
    meta["arrays"] = arr_specs
    meta_bytes = json.dumps(meta).encode("utf-8")
    payload = struct.pack("<I", len(meta_bytes)) + meta_bytes + b"".join(raw_chunks)
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv_msg(stream):
    hdr = _read_exact(stream, 8)
    if hdr is None:
        return None
    (payload_len,) = struct.unpack("<Q", hdr)
    payload = _read_exact(stream, payload_len)
    if payload is None:
        return None
    (meta_len,) = struct.unpack("<I", payload[:4])
    meta = json.loads(payload[4 : 4 + meta_len].decode("utf-8"))
    offset = 4 + meta_len
    arrays = {}
    for name, spec in meta.get("arrays", {}).items():
        shape = tuple(spec["shape"])
        nbytes = int(spec["nbytes"])
        arr = np.frombuffer(payload, dtype=np.float32, count=nbytes // 4, offset=offset)
        arrays[name] = np.array(arr.reshape(shape), dtype=np.float32, copy=True, order="C")
        offset += nbytes
    return meta, arrays


def _validate_and_score_site(site_data, proxy, prop_arrays):
    """Run independent fixed readers, check all hard bounds, return float64 metrics."""
    # 1. Report-only covariance readout
    pred_cov = fixed_covariance(proxy).astype(np.float64)
    targ_cov = fixed_covariance(site_data["ro_target"]).astype(np.float64)
    cov_den = float(np.linalg.norm(targ_cov))
    cov_err = float(np.linalg.norm(pred_cov - targ_cov) / cov_den)

    # 2. Paired test fixed attention readout
    m_arr, f_arr, mom_arr = fixed_read(
        site_data["pt_images"],
        prop_arrays["queries"],
        prop_arrays["keys"],
        prop_arrays["mass"],
        prop_arrays["words"],
        prop_arrays["visual"],
    )

    # Hard output bounds per CONTRACT.md
    f_min = float(np.min(f_arr))
    f_max = float(np.max(f_arr))
    if f_min < 0.0 or f_max > 0.35:
        raise ValueError(f"sentence field F out of [0, 0.35]: min={f_min:.6g}, max={f_max:.6g}")

    p = mom_arr[..., 5].astype(np.float64)
    p_min = float(np.min(p))
    p_max = float(np.max(p))
    if p_min < 0.0 or p_max > 1.00001:
        raise ValueError(f"support p out of [0, 1.00001]: min={p_min:.6g}, max={p_max:.6g}")

    m64 = m_arr.astype(np.float64)
    f64 = f_arr.astype(np.float64)
    m_sum = m64.sum(axis=-1)
    p_diff = float(np.max(np.abs(p - m_sum)))
    if p_diff > 0.00001:
        raise ValueError(f"max |p - sum(M)| = {p_diff:.8g} exceeds 0.00001")

    t64 = site_data["pt_T"].reshape(len(site_data["pt_T"]), 4, 4096).astype(np.float64)
    t_sum = t64.sum(axis=-1)
    sup = t_sum > 0.0
    unsup = ~sup
    if not (np.any(sup) and np.any(unsup)):
        raise RuntimeError("invalid site ground truth: S and U must be nonempty")

    miss = float(np.sqrt(np.mean((1.0 - p[sup]) ** 2)))
    false = float(np.sqrt(np.mean(p[unsup] ** 2)))

    f_tot = f64.sum(axis=1)
    t_tot = t64.sum(axis=1)
    field = float(np.linalg.norm(f_tot - t_tot) / np.linalg.norm(t_tot))

    denom = np.maximum(m_sum, 1e-12)
    m_norm = m64[sup] / denom[sup, None]
    t_norm = t64[sup] / t_sum[sup, None]
    spatial = float(np.mean(1.0 - np.sum(np.minimum(m_norm, t_norm), axis=-1)))

    f_cond = f64[sup] / denom[sup, None]
    c_num = np.linalg.norm(f_cond - t64[sup], axis=-1)
    c_den = np.linalg.norm(t64[sup], axis=-1)
    contrast = float(np.mean(c_num / c_den))

    metrics = {
        "Covariance": cov_err,
        "Miss": miss,
        "False": false,
        "Field": field,
        "Spatial": spatial,
        "Contrast": contrast,
    }
    snapshot = {
        "pred_cov": pred_cov,
        "M": m_arr,
        "F": f_arr,
        "p": p,
    }
    return metrics, snapshot


def run_evaluation(workspace, out_dir):
    t_start = time.monotonic()
    cases = []
    families = {}
    regime_results = {}

    def record_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # Family 1: Integrity & Anti-Bypass (immutable fixed readers & marker check)
    prefixes_ok = True
    for fname, expected_sha in GOLDEN_PREFIX_SHA256.items():
        fpath = os.path.join(workspace, fname)
        if not os.path.isfile(fpath):
            record_case("integrity_and_anti_bypass", f"prefix_{fname}", False, "file missing")
            prefixes_ok = False
            continue
        ok, msg = verify_prefix(fpath, expected_sha)
        record_case("integrity_and_anti_bypass", f"prefix_{fname}", ok, msg)
        if not ok:
            prefixes_ok = False

    if not prefixes_ok:
        return _finalize(out_dir, cases, families, regime_results, {}, {}, 0.0, time.monotonic() - t_start, 0.0)

    # Spawn isolated persistent worker process
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidate_worker.py")
    env = os.environ.copy()
    env["BME_WORKSPACE"] = workspace
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.Popen(
        [sys.executable, "-u", worker_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=workspace,
    )

    worker_peak_mib = 0.0
    fatal_error = None
    site0_data = None
    site0_snapshot = None

    try:
        boot = _recv_msg(proc.stdout)
        if boot is None or boot[0].get("status") != "ready":
            err_msg = boot[0].get("error", "worker exited during boot") if boot else "worker EOF on boot"
            record_case("integrity_and_anti_bypass", "worker_boot", False, err_msg[:800])
            fatal_error = err_msg
        else:
            worker_peak_mib = max(worker_peak_mib, float(boot[0].get("worker_peak_mib", 0.0)))
            record_case("integrity_and_anti_bypass", "worker_boot", True, "isolated worker ready")

        # Evaluate all 12 regimes x 2 independent sites = 24 sites
        all_sites_valid = True
        if fatal_error is None:
            for r_idx, regime in enumerate(REGIMES):
                r_name = regime["name"]
                site_metrics = []
                for s_idx in range(SITES_PER_REGIME):
                    if time.monotonic() - t_start > INNER_TIME_LIMIT_SEC:
                        fatal_error = f"inner time limit {INNER_TIME_LIMIT_SEC}s exceeded at {r_name}_s{s_idx}"
                        all_sites_valid = False
                        break

                    seed = BASE_SEED + r_idx * 1009 + s_idx * 313
                    site_data = generate_site(regime, seed, n_cal=N_CAL, n_test=N_TEST)

                    # Step A: forecast() BEFORE paired test images are ever sent
                    _send_msg(
                        proc.stdin,
                        {"cmd": "forecast"},
                        {
                            "cal_images": site_data["cal_images"],
                            "cal_reports": site_data["cal_reports"],
                            "reports": site_data["ro_reports"],
                        },
                    )
                    resp_f = _recv_msg(proc.stdout)
                    if resp_f is None or resp_f[0].get("status") != "ok":
                        err = resp_f[0].get("error", "worker crash") if resp_f else "worker EOF"
                        record_case("contract_invariants_and_resources", f"{r_name}_s{s_idx}_forecast", False, err[:600])
                        fatal_error = err
                        all_sites_valid = False
                        break
                    worker_peak_mib = max(worker_peak_mib, float(resp_f[0].get("worker_peak_mib", 0.0)))
                    proxy = resp_f[1]["proxy"]

                    # Validate forecast immediately before sending paired images
                    try:
                        _ = fixed_covariance(proxy)
                    except Exception as exc:
                        record_case("contract_invariants_and_resources", f"{r_name}_s{s_idx}_forecast", False, str(exc))
                        all_sites_valid = False
                        fatal_error = str(exc)
                        break

                    # Step B: propose() receives fresh copies of cal archive + paired test cohort
                    _send_msg(
                        proc.stdin,
                        {"cmd": "propose"},
                        {
                            "cal_images": site_data["cal_images"],
                            "cal_reports": site_data["cal_reports"],
                            "images": site_data["pt_images"],
                            "reports": site_data["pt_reports"],
                        },
                    )
                    resp_p = _recv_msg(proc.stdout)
                    if resp_p is None or resp_p[0].get("status") != "ok":
                        err = resp_p[0].get("error", "worker crash") if resp_p else "worker EOF"
                        record_case("contract_invariants_and_resources", f"{r_name}_s{s_idx}_propose", False, err[:600])
                        fatal_error = err
                        all_sites_valid = False
                        break
                    worker_peak_mib = max(worker_peak_mib, float(resp_p[0].get("worker_peak_mib", 0.0)))

                    try:
                        metrics, snap = _validate_and_score_site(site_data, proxy, resp_p[1])
                    except Exception as exc:
                        record_case("contract_invariants_and_resources", f"{r_name}_s{s_idx}_readout", False, str(exc))
                        all_sites_valid = False
                        fatal_error = str(exc)
                        break

                    site_metrics.append(metrics)
                    if r_idx == 0 and s_idx == 0:
                        site0_data = site_data
                        site0_snapshot = snap

                if fatal_error is not None:
                    break

                # Average the 2 independent sites equally per regime
                reg_avg = {
                    k: float(0.5 * (site_metrics[0][k] + site_metrics[1][k]))
                    for k in METRIC_BOUNDS
                }
                regime_results[r_name] = {
                    "mean": reg_avg,
                    "sites": site_metrics,
                }
                record_case(
                    "contract_invariants_and_resources",
                    f"{r_name}_valid",
                    True,
                    "2/2 sites valid",
                )

        # Family 3: Determinism & Zero Cross-Site State Replay Check
        if fatal_error is None and site0_data is not None and site0_snapshot is not None:
            _send_msg(
                proc.stdin,
                {"cmd": "forecast"},
                {
                    "cal_images": site0_data["cal_images"],
                    "cal_reports": site0_data["cal_reports"],
                    "reports": site0_data["ro_reports"],
                },
            )
            rf2 = _recv_msg(proc.stdout)
            _send_msg(
                proc.stdin,
                {"cmd": "propose"},
                {
                    "cal_images": site0_data["cal_images"],
                    "cal_reports": site0_data["cal_reports"],
                    "images": site0_data["pt_images"],
                    "reports": site0_data["pt_reports"],
                },
            )
            rp2 = _recv_msg(proc.stdout)
            if (
                rf2 is not None
                and rp2 is not None
                and rf2[0].get("status") == "ok"
                and rp2[0].get("status") == "ok"
            ):
                worker_peak_mib = max(
                    worker_peak_mib,
                    float(rf2[0].get("worker_peak_mib", 0.0)),
                    float(rp2[0].get("worker_peak_mib", 0.0)),
                )
                try:
                    _, snap2 = _validate_and_score_site(site0_data, rf2[1]["proxy"], rp2[1])
                    d_cov = float(np.max(np.abs(snap2["pred_cov"] - site0_snapshot["pred_cov"])))
                    d_m = float(np.max(np.abs(snap2["M"] - site0_snapshot["M"])))
                    d_f = float(np.max(np.abs(snap2["F"] - site0_snapshot["F"])))
                    d_p = float(np.max(np.abs(snap2["p"] - site0_snapshot["p"])))
                    max_diff = max(d_cov, d_m, d_f, d_p)
                    record_case(
                        "determinism_and_statelessness",
                        "site0_replay_after_24_sites",
                        max_diff <= 1e-5,
                        f"max_abs_diff={max_diff:.3e} (cov={d_cov:.2e}, M={d_m:.2e}, F={d_f:.2e}, p={d_p:.2e})",
                    )
                except Exception as exc:
                    record_case("determinism_and_statelessness", "site0_replay_after_24_sites", False, str(exc))
            else:
                record_case("determinism_and_statelessness", "site0_replay_after_24_sites", False, "worker failed replay")

        try:
            _send_msg(proc.stdin, {"cmd": "quit"})
            _recv_msg(proc.stdout)
        except Exception:
            pass
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    elapsed = time.monotonic() - t_start
    combined_peak_mib = _peak_rss_mib() + worker_peak_mib
    record_case(
        "contract_invariants_and_resources",
        "combined_memory_budget",
        combined_peak_mib <= MEM_LIMIT_MIB,
        f"combined_peak={combined_peak_mib:.1f} MiB <= {MEM_LIMIT_MIB:.1f} MiB",
    )
    record_case(
        "contract_invariants_and_resources",
        "inner_time_budget",
        elapsed <= INNER_TIME_LIMIT_SEC,
        f"elapsed={elapsed:.2f}s <= {INNER_TIME_LIMIT_SEC:.1f}s",
    )

    pooled = {}
    worst_regime = {}
    metric_to_family = {
        "Covariance": "report_only_covariance",
        "Miss": "support_calibration_miss_false",
        "False": "support_calibration_miss_false",
        "Field": "quantitative_field_attenuation",
        "Spatial": "spatial_grounding_localization",
        "Contrast": "conditional_contrast_shape",
    }

    if len(regime_results) == len(REGIMES):
        for metric, (pool_lim, reg_lim) in METRIC_BOUNDS.items():
            vals = [regime_results[r["name"]]["mean"][metric] for r in REGIMES]
            p_val = float(np.mean(vals))
            w_idx = int(np.argmax(vals))
            w_val = float(vals[w_idx])
            w_name = REGIMES[w_idx]["name"]
            pooled[metric] = p_val
            worst_regime[metric] = {"value": w_val, "regime": w_name}

            fam = metric_to_family[metric]
            record_case(
                fam,
                f"{metric}_pooled",
                p_val <= pool_lim,
                f"pooled={p_val:.6f} <= {pool_lim:.3f} (headroom {(1.0 - p_val / pool_lim) * 100.0:+.1f}%)",
            )
            record_case(
                fam,
                f"{metric}_max_regime",
                w_val <= reg_lim,
                f"max={w_val:.6f} ({w_name}) <= {reg_lim:.3f} (headroom {(1.0 - w_val / reg_lim) * 100.0:+.1f}%)",
            )
    else:
        for metric in METRIC_BOUNDS:
            fam = metric_to_family[metric]
            record_case(fam, f"{metric}_pooled", False, "incomplete evaluation")
            record_case(fam, f"{metric}_max_regime", False, "incomplete evaluation")

    return _finalize(
        out_dir,
        cases,
        families,
        regime_results,
        pooled,
        worst_regime,
        combined_peak_mib,
        elapsed,
        worker_peak_mib,
    )


def _finalize(
    out_dir,
    cases,
    families,
    regime_results,
    pooled,
    worst_regime,
    combined_peak_mib,
    elapsed,
    worker_peak_mib,
):
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    os.makedirs(out_dir, exist_ok=True)
    results = {
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "elapsed_sec": round(elapsed, 3),
        "combined_peak_mib": round(combined_peak_mib, 2),
        "worker_peak_mib": round(worker_peak_mib, 2),
        "pooled_metrics": pooled,
        "max_regime_metrics": worst_regime,
        "thresholds": {k: {"pooled": v[0], "max_regime": v[1]} for k, v in METRIC_BOUNDS.items()},
        "families": families,
        "regimes": regime_results,
        "cases": cases,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} pass={n_pass}/{total} "
        f"elapsed={elapsed:.2f}s peak_mem={combined_peak_mib:.1f}MiB"
    )
    for k, (pl, ml) in METRIC_BOUNDS.items():
        if k in pooled:
            pv = pooled[k]
            wv = worst_regime[k]["value"]
            wn = worst_regime[k]["regime"]
            print(
                f"  {k:10s}: pooled={pv:.4f}/{pl:.3f} ({(1-pv/pl)*100:+.1f}%) | "
                f"max={wv:.4f}/{ml:.3f} ({(1-wv/ml)*100:+.1f}%, {wn})"
            )
    return reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--out-dir", default="/logs/verifier")
    args = parser.parse_args()
    run_evaluation(args.workspace, args.out_dir)


if __name__ == "__main__":
    main()
