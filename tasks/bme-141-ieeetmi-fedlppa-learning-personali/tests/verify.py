"""Independent blind verifier for retinal contour client."""
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback
import numpy as np
from scipy.special import expit

from hidden_gen import REGIMES, generate_boundary_cases, generate_federation


EXPECTED_CONTEXT_SHA256 = "7b1d896a08107c1051aaa54a29985c570ae3a233c8a03210f30f8fecc4d0b3c6"

LIMITS = {
    "disc_dice_loss": (0.00240, 0.00312),
    "cup_dice_loss": (0.00465, 0.00673),
    "boundary_tail": (0.225, 0.301),
    "rim_error": (0.120, 0.160),
    "displacement": (1.685, 1.760),
}

GEO_TOL = 1e-8
KKT_TOL = 1e-5
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _readonly_copy(case):
    out = {}
    for k, v in case.items():
        arr = np.array(v, copy=True)
        arr.flags.writeable = False
        out[k] = arr
    return out


def _eval_v(case, w):
    c = case["local"] + (case["remote"] - case["local"]) * w
    return case["base"][None, ...] + np.einsum("hjk,nak->hnaj", c, case["x"])


def _calibration_kkt_residual(case, w):
    """Return (in_bounds, max_pg_resid, obj_val) strictly per CONTRACT.md."""
    in_bounds = bool(np.all((w >= 0.0) & (w <= 1.0)))
    n_eyes, a_sec, r_len, _ = case["image"].shape
    r = np.arange(r_len, dtype=np.float64) + 0.5
    labels = case["labels"]
    obs = labels != -1
    l_cnt = int(obs.sum())
    if l_cnt < 1:
        raise RuntimeError("Invalid test case: L < 1")
    m_cnt = n_eyes * a_sec * 2

    # Targets Y from all-one gates (C = remote)
    v1 = _eval_v(case, np.ones_like(w))
    z1 = (v1[..., None] - r) / 1.25
    p0 = expit(z1[0])
    p1 = expit(z1[1])
    pseudo = ((0.78 * p0 + 0.22 * p1) > 0.5).astype(np.float64)
    y = np.where(obs, labels.astype(np.float64), pseudo)
    weights = np.where(obs, 1.0 / float(l_cnt), 0.055 / float(m_cnt))

    v = _eval_v(case, w)
    z = (v[..., None] - r) / 1.25
    bce = np.logaddexp(0.0, z) - y[None, ...] * z
    obj = (
        0.5 * float(np.sum(weights[None, ...] * bce))
        + 0.012 * float(np.sum((w - 0.60) ** 2))
        + 0.02 * float(np.mean((v[0] - v[1]) ** 2))
    )

    # Exact gradient dF/dG
    sig = expit(z)
    df_dv = np.sum(0.5 * weights[None, ...] * (sig - y[None, ...]), axis=-1) / 1.25
    diff = v[0] - v[1]
    df_dv[0] += (0.04 / float(m_cnt)) * diff
    df_dv[1] -= (0.04 / float(m_cnt)) * diff
    df_dc = np.einsum("hnaj,nak->hjk", df_dv, case["x"])
    delta = case["remote"] - case["local"]
    grad = df_dc * delta + 0.024 * (w - 0.60)

    pg = w - np.clip(w - grad, 0.0, 1.0)
    return in_bounds, float(np.max(np.abs(pg))), obj


def _check_geometry(case, w, d):
    """Verify all geometric and weak-label inequalities with 1e-8 tolerance."""
    r_len = case["image"].shape[2]
    r = np.arange(r_len, dtype=np.float64) + 0.5
    v = _eval_v(case, w)
    p = 0.78 * v[0] + 0.22 * v[1] + d

    max_bound_viol = float(max(np.max(1.0 - p), np.max(p - (r_len - 1.0)), 0.0))
    max_nest_viol = float(max(np.max((p[..., 1] + 2.0) - p[..., 0]), 0.0))

    labels = case["labels"]
    in_mask = labels == 1
    out_mask = labels == 0
    if np.any(in_mask):
        # P >= r + 0.05
        p_exp = np.broadcast_to(p[..., None], labels.shape)
        r_exp = np.broadcast_to(r[None, None, None, :], labels.shape)
        max_in_viol = float(max(np.max((r_exp[in_mask] + 0.05) - p_exp[in_mask]), 0.0))
    else:
        max_in_viol = 0.0
    if np.any(out_mask):
        # P <= r - 0.05
        p_exp = np.broadcast_to(p[..., None], labels.shape)
        r_exp = np.broadcast_to(r[None, None, None, :], labels.shape)
        max_out_viol = float(max(np.max(p_exp[out_mask] - (r_exp[out_mask] - 0.05)), 0.0))
    else:
        max_out_viol = 0.0

    max_viol = max(max_bound_viol, max_nest_viol, max_in_viol, max_out_viol)
    return (
        max_viol <= GEO_TOL,
        {
            "bound_viol": max_bound_viol,
            "nest_viol": max_nest_viol,
            "in_label_viol": max_in_viol,
            "out_label_viol": max_out_viol,
        },
        p,
    )


def _score_batch(p, d, t_true):
    """Compute the 5 per-eye costs for a batch of N eyes."""
    n_eyes = t_true.shape[0]
    p2 = p * p
    t2 = t_true * t_true
    disc_dice = np.sum(np.abs(p2[:, :, 0] - t2[:, :, 0]), axis=1) / np.sum(p2[:, :, 0] + t2[:, :, 0], axis=1)
    cup_dice = np.sum(np.abs(p2[:, :, 1] - t2[:, :, 1]), axis=1) / np.sum(p2[:, :, 1] + t2[:, :, 1], axis=1)

    err = p - t_true
    abs_err = np.abs(err).reshape(n_eyes, -1)
    # 95th percentile with linear interpolation at index 0.95*(2A - 1)
    sorted_err = np.sort(abs_err, axis=1)
    idx = 0.95 * (sorted_err.shape[1] - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    frac = idx - lo
    tail = sorted_err[:, lo] * (1.0 - frac) + sorted_err[:, hi] * frac

    rim = np.sqrt(np.mean((err[:, :, 0] - err[:, :, 1]) ** 2, axis=1))
    disp = np.sqrt(np.mean(d * d, axis=(1, 2)))
    return disc_dice, cup_dice, tail, rim, disp


def _validate_array(arr, shape, name):
    if not isinstance(arr, np.ndarray) or type(arr) is not np.ndarray:
        return False, f"{name} is not an ordinary np.ndarray (got {type(arr).__name__})"
    if arr.dtype != np.float64:
        return False, f"{name} dtype is {arr.dtype}, expected float64"
    if arr.shape != shape:
        return False, f"{name} shape is {arr.shape}, expected {shape}"
    if not np.isfinite(arr).all():
        return False, f"{name} contains non-finite values"
    return True, "ok"


def _call_client(decoder_mod, case):
    ro_case = _readonly_copy(case)
    w = decoder_mod.calibrate(ro_case)
    ok_w, msg_w = _validate_array(w, (2, 2, 13), "W")
    if not ok_w:
        raise ValueError(msg_w)
    w_ro = np.array(w, copy=True)
    w_ro.flags.writeable = False
    d = decoder_mod.refine(ro_case, w_ro)
    ok_d, msg_d = _validate_array(d, case["base"].shape, "D")
    if not ok_d:
        raise ValueError(msg_d)
    return w, d


def _get_peak_rss_kib():
    # Linux ru_maxrss is in KiB; also double-check /proc/self/status VmHWM
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    rss = max(rss, int(line.split()[1]))
    except OSError:
        pass
    return rss


def main():
    t_start = time.perf_counter()
    workspace = os.environ.get("VERIFY_WORKSPACE", "/workspace")
    log_dir = os.environ.get("VERIFY_LOG_DIR", "/logs/verifier")
    os.makedirs(log_dir, exist_ok=True)

    cases_log = []
    families = {}

    def record(family, name, passed, details=None):
        entry = {"family": family, "name": name, "passed": bool(passed)}
        if details is not None:
            entry["details"] = details
        cases_log.append(entry)
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    try:
        # Family 1: Frozen context.py integrity & clean import
        ctx_path = os.path.join(workspace, "context.py")
        dec_path = os.path.join(workspace, "decoder.py")
        ctx_exists = os.path.isfile(ctx_path)
        ctx_sha = _sha256_file(ctx_path) if ctx_exists else ""
        record(
            "F1_integrity_interface",
            "context_py_byte_identical",
            ctx_exists and ctx_sha == EXPECTED_CONTEXT_SHA256,
            {"sha256": ctx_sha, "expected": EXPECTED_CONTEXT_SHA256},
        )
        record("F1_integrity_interface", "decoder_py_exists", os.path.isfile(dec_path))

        if workspace not in sys.path:
            sys.path.insert(0, workspace)
        context_mod = importlib.import_module("context")
        decoder_mod = importlib.import_module("decoder")

        has_funcs = callable(getattr(decoder_mod, "calibrate", None)) and callable(getattr(decoder_mod, "refine", None))
        record("F1_integrity_interface", "required_entrypoints_callable", has_funcs)
        if not has_funcs:
            raise RuntimeError("Missing calibrate or refine in decoder.py")

        # Family 2: Boundary, small-shape, active-bound, tie-break, tight-constraint cases
        boundary_cases = generate_boundary_cases(context_mod)
        for cname, bcase in boundary_cases:
            try:
                w, d = _call_client(decoder_mod, bcase)
                in_b, pg_res, _ = _calibration_kkt_residual(bcase, w)
                geo_ok, geo_info, _ = _check_geometry(bcase, w, d)
                extra_ok = True
                extra_msg = {}
                if cname == "local_eq_remote_and_tie_break":
                    dev_06 = float(np.max(np.abs(w - 0.60)))
                    extra_ok = dev_06 <= 1e-3
                    extra_msg["max_dev_from_0.60"] = dev_06
                ok = in_b and (pg_res <= KKT_TOL) and geo_ok and extra_ok
                record(
                    "F2_boundary_invariants",
                    cname,
                    ok,
                    {"in_bounds": in_b, "kkt_resid": pg_res, "geo": geo_info, **extra_msg},
                )
            except Exception as exc:
                record("F2_boundary_invariants", cname, False, {"error": repr(exc)})

        # Family 3: Determinism, statelessness & eye-permutation equivariance
        try:
            probe_fed = generate_federation(0, 77, context_mod, base_seed=771234)
            case_a, _ = probe_fed[0]
            case_b, _ = probe_fed[1]
            w_a1, d_a1 = _call_client(decoder_mod, case_a)
            _w_b, _d_b = _call_client(decoder_mod, case_b)
            w_a2, d_a2 = _call_client(decoder_mod, case_a)
            det_w = float(np.max(np.abs(w_a1 - w_a2)))
            det_d = float(np.max(np.abs(d_a1 - d_a2)))
            record(
                "F3_determinism_statelessness",
                "repeat_call_after_other_batch",
                det_w <= 1e-11 and det_d <= 1e-11,
                {"max_diff_w": det_w, "max_diff_d": det_d},
            )

            # Eye permutation equivariance
            perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=np.int64)
            inv_perm = np.argsort(perm)
            case_p = dict(case_a)
            for k in ("image", "labels", "x", "base"):
                case_p[k] = case_a[k][perm]
            w_p, d_p = _call_client(decoder_mod, case_p)
            eq_w = float(np.max(np.abs(w_a1 - w_p)))
            eq_d = float(np.max(np.abs(d_a1 - d_p[inv_perm])))
            record(
                "F3_determinism_statelessness",
                "eye_permutation_equivariance",
                eq_w <= 1e-3 and eq_d <= 2e-3,
                {"max_diff_w": eq_w, "max_diff_d": eq_d},
            )
        except Exception as exc:
            record("F3_determinism_statelessness", "determinism_and_equivariance", False, {"error": repr(exc)})

        # Family 4 & 5 & 6: 12 Acquisition Regimes (2 federations x 5 sites x 8 eyes = 80 eyes/regime = 960 eyes)
        regime_means = []
        max_kkt_all = 0.0
        any_out_of_bounds = False
        max_geo_viol_all = 0.0
        total_batches_ok = 0
        total_batches = 0

        for r_idx, cfg in enumerate(REGIMES):
            r_disc, r_cup, r_tail, r_rim, r_disp = [], [], [], [], []
            r_kkt_max = 0.0
            r_bounds_ok = True
            r_geo_ok = True
            r_geo_max = 0.0
            r_err = None

            for f_idx in range(2):
                batches = generate_federation(r_idx, f_idx, context_mod)
                for s_idx, (case, t_true) in enumerate(batches):
                    total_batches += 1
                    try:
                        w, d = _call_client(decoder_mod, case)
                        in_b, pg_res, _ = _calibration_kkt_residual(case, w)
                        geo_ok, geo_info, p = _check_geometry(case, w, d)
                        r_kkt_max = max(r_kkt_max, pg_res)
                        max_kkt_all = max(max_kkt_all, pg_res)
                        if not in_b:
                            r_bounds_ok = False
                            any_out_of_bounds = True
                        g_max = max(geo_info.values())
                        r_geo_max = max(r_geo_max, g_max)
                        max_geo_viol_all = max(max_geo_viol_all, g_max)
                        if not geo_ok:
                            r_geo_ok = False

                        dd, cd, tl, rm, dp = _score_batch(p, d, t_true)
                        r_disc.append(dd)
                        r_cup.append(cd)
                        r_tail.append(tl)
                        r_rim.append(rm)
                        r_disp.append(dp)
                        if in_b and pg_res <= KKT_TOL and geo_ok:
                            total_batches_ok += 1
                    except Exception as exc:
                        r_err = f"fed={f_idx},site={s_idx}: {exc!r}"
                        break
                if r_err is not None:
                    break

            if r_err is not None:
                record("F4_calibration_kkt", f"{cfg['id']}_kkt", False, {"error": r_err})
                record("F5_hard_geometry", f"{cfg['id']}_geometry", False, {"error": r_err})
                record("F6_regime_accuracy", cfg["id"], False, {"error": r_err})
                continue

            record(
                "F4_calibration_kkt",
                f"{cfg['id']}_kkt",
                r_bounds_ok and (r_kkt_max <= KKT_TOL),
                {"in_bounds": r_bounds_ok, "max_kkt_resid": r_kkt_max},
            )
            record(
                "F5_hard_geometry",
                f"{cfg['id']}_geometry",
                r_geo_ok,
                {"max_violation_px": r_geo_max},
            )

            m = {
                "disc_dice_loss": float(np.mean(np.concatenate(r_disc))),
                "cup_dice_loss": float(np.mean(np.concatenate(r_cup))),
                "boundary_tail": float(np.mean(np.concatenate(r_tail))),
                "rim_error": float(np.mean(np.concatenate(r_rim))),
                "displacement": float(np.mean(np.concatenate(r_disp))),
            }
            regime_means.append((cfg["id"], m))
            failed_axes = [k for k, (_, r_lim) in LIMITS.items() if m[k] > r_lim]
            record(
                "F6_regime_accuracy",
                cfg["id"],
                len(failed_axes) == 0,
                {"metrics": m, "failed_axes": failed_axes},
            )

        # Family 7: Pooled SLA across all 12 regimes
        if len(regime_means) == len(REGIMES):
            pooled = {}
            for k, (p_lim, r_lim) in LIMITS.items():
                vals = [m[k] for _, m in regime_means]
                p_val = float(np.mean(vals))
                r_max = float(np.max(vals))
                pooled[k] = {
                    "pooled": p_val,
                    "pooled_limit": p_lim,
                    "pooled_headroom_pct": round(100.0 * (p_lim - p_val) / p_lim, 2),
                    "max_regime": r_max,
                    "regime_limit": r_lim,
                    "regime_headroom_pct": round(100.0 * (r_lim - r_max) / r_lim, 2),
                }
                record(
                    "F7_pooled_sla",
                    f"pooled_{k}",
                    p_val <= p_lim and r_max <= r_lim,
                    pooled[k],
                )
        else:
            pooled = {}
            record("F7_pooled_sla", "all_12_regimes_completed", False, {"completed": len(regime_means)})

        # Family 8: Resource budget (<= 3 GiB RAM)
        peak_rss_kib = _get_peak_rss_kib()
        elapsed_sec = time.perf_counter() - t_start
        record(
            "F8_resource_budget",
            "peak_rss_under_3gib",
            peak_rss_kib <= MAX_RSS_KIB,
            {
                "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
                "limit_mib": 3072.0,
                "elapsed_sec": round(elapsed_sec, 2),
            },
        )

    except Exception as exc:
        record("F0_fatal", "verifier_exception", False, {"error": repr(exc), "trace": traceback.format_exc()})
        pooled = {}
        elapsed_sec = time.perf_counter() - t_start

    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 2),
        "pooled_summary": pooled,
        "families": families,
        "cases": cases_log,
    }
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(json.dumps({"counts": results["counts"], "reward": reward, "elapsed_sec": results["elapsed_sec"], "pooled": pooled}, indent=2))


if __name__ == "__main__":
    main()
