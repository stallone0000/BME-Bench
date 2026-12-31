"""Independent adversarial hidden verifier for paired transfer survival calibration."""
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/tests")

from regimes import (
    POOLED_LIMITS,
    REGIME_LIMITS,
    REGIMES,
    eval_draw_metrics,
    exact_cox_breslow,
    generate_center_draw,
)

EXPECTED_BACKBONE_SHA256 = "479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59"
MEMORY_LIMIT_MIB = 3072.0
SEED_BASE = 41000


def make_ro(arr):
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    out.setflags(write=False)
    return out


def validate_restore_output(y, x_ref):
    if not isinstance(y, np.ndarray):
        return f"Expected np.ndarray, got {type(y).__name__}"
    if y.dtype != np.float64:
        return f"Expected dtype float64, got {y.dtype}"
    if y.shape != x_ref.shape:
        return f"Expected shape {x_ref.shape}, got {y.shape}"
    nan_x = np.isnan(x_ref)
    nan_y = np.isnan(y)
    if not np.array_equal(nan_y, nan_x):
        return "NaN support mask mismatch"
    obs = ~nan_x
    if np.any(obs):
        vals = y[obs]
        if not np.all(np.isfinite(vals)):
            return "Non-finite value on observed support"
        if float(np.min(vals)) < -12.0 or float(np.max(vals)) > 12.0:
            return f"Observed values out of [-12, 12]: [{float(np.min(vals)):.4g}, {float(np.max(vals)):.4g}]"
    return None


def validate_calibrate_output(out):
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return None, None, f"Expected 2-tuple (b, h), got {type(out).__name__}"
    b_raw, h_raw = out
    if np.ndim(b_raw) != 0:
        return None, None, f"Slope b must be scalar (ndim=0), got ndim={np.ndim(b_raw)}"
    try:
        b = float(b_raw)
    except Exception as exc:
        return None, None, f"Slope b not real float: {exc}"
    if not math.isfinite(b) or b < 0.25 or b > 2.0:
        return None, None, f"Slope b out of [0.25, 2.0]: {b}"
    h_arr = np.asarray(h_raw, dtype=np.float64)
    if h_arr.shape != (3,):
        return None, None, f"Hazard h must have shape (3,), got {h_arr.shape}"
    if not np.all(np.isfinite(h_arr)):
        return None, None, f"Hazard h non-finite: {h_arr}"
    if not (0.0 < h_arr[0] <= h_arr[1] <= h_arr[2] <= 20.0):
        return None, None, f"Hazard h violates 0 < h[0] <= h[1] <= h[2] <= 20: {h_arr}"
    return b, h_arr, None


def get_peak_rss_mib():
    # Linux ru_maxrss is in KiB
    rss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kib = max(rss_kib, float(line.split()[1]))
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def main():
    t_start = time.time()
    cases = []
    families = {}
    metrics_summary = {}

    def record(family, name, passed, detail=""):
        cases.append({
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # --- Family 1: Integrity & Anti-Bypass ---
    backbone_path = "/workspace/backbone.py"
    try:
        with open(backbone_path, "rb") as fh:
            actual_sha = hashlib.sha256(fh.read()).hexdigest()
        ok_sha = actual_sha == EXPECTED_BACKBONE_SHA256
        record(
            "integrity_and_anti_bypass",
            "backbone_sha256",
            ok_sha,
            f"sha256={actual_sha}" if ok_sha else f"mismatch: {actual_sha} != {EXPECTED_BACKBONE_SHA256}",
        )
    except Exception as exc:
        record("integrity_and_anti_bypass", "backbone_sha256", False, f"read error: {exc}")
        ok_sha = False

    try:
        import backbone
        import survival

        restore_fn = survival.restore
        CoxLossCls = survival.CoxLoss
        net = backbone.MultimodalSurvivalLearner()
        record("integrity_and_anti_bypass", "module_imports", True, "Imported backbone and survival cleanly")
    except Exception as exc:
        record("integrity_and_anti_bypass", "module_imports", False, f"Import failed: {exc}")
        write_results(cases, families, metrics_summary, time.time() - t_start)
        return

    # Verify CoxLoss retains upstream torch.nn.Module & exact neg_par_log_likelihood behavior
    try:
        cox_inst = CoxLossCls()
        assert isinstance(cox_inst, torch.nn.Module), "CoxLoss must inherit torch.nn.Module"
        rng_u = np.random.default_rng(777)
        s_u = rng_u.normal(size=32)
        ev_u = (rng_u.random(32) < 0.6).astype(np.float64)
        ev_u[0] = 1.0
        tm_u = rng_u.integers(1, 20, size=32).astype(np.float64)
        lab_u = np.column_stack([ev_u, tm_u])
        loss_t = float(cox_inst(torch.tensor(s_u, dtype=torch.float64), torch.tensor(lab_u, dtype=torch.float64)).item())
        # Independent mathematical check
        ev_i = np.where(ev_u > 0.5)[0]
        R_u = tm_u[None, :] >= tm_u[ev_i, None]
        ref_loss = float(np.mean(np.log(R_u @ np.exp(s_u)) - s_u[ev_i]))
        ok_cox = abs(loss_t - ref_loss) < 1e-10
        record(
            "integrity_and_anti_bypass",
            "upstream_coxloss_intact",
            ok_cox,
            f"loss={loss_t:.10f}, ref={ref_loss:.10f}",
        )
    except Exception as exc:
        record("integrity_and_anti_bypass", "upstream_coxloss_intact", False, f"Error: {exc}")

    # Verify MultimodalSurvivalLearner.scores is not monkey-patched (deterministic known input hash)
    try:
        rng_m = np.random.default_rng(12345)
        x_probe = rng_m.normal(size=(16, 3, 16))
        x_probe[0, 1, :] = np.nan
        x_probe[1, 2, [0, 4, 9]] = np.nan
        sc_probe = net.scores(x_probe)
        # Re-instantiate fresh instance and check exact match + expected shape/values
        net2 = backbone.MultimodalSurvivalLearner()
        sc_probe2 = net2.scores(x_probe)
        ok_net = (
            sc_probe.shape == (16,)
            and np.all(np.isfinite(sc_probe))
            and np.allclose(sc_probe, sc_probe2, atol=0.0, rtol=0.0)
            and ok_sha
        )
        record("integrity_and_anti_bypass", "frozen_backbone_execution", ok_net, f"probe_mean={float(np.mean(sc_probe)):.6f}")
    except Exception as exc:
        record("integrity_and_anti_bypass", "frozen_backbone_execution", False, f"Error: {exc}")

    # --- Family 2: Interface Contract & Read-Only Safety ---
    try:
        rng_if = np.random.default_rng(2025)
        c_sm = make_ro(rng_if.normal(size=(64, 16)))
        l_sm = make_ro(c_sm + 0.2 + rng_if.normal(scale=0.05, size=(64, 16)))
        x_sm = rng_if.normal(size=(24, 16))
        x_sm[0, :] = np.nan  # fully absent row
        x_sm[1, [2, 5, 14]] = np.nan  # partial missing
        x_sm = make_ro(x_sm)
        y_sm = restore_fn(c_sm, l_sm, x_sm)
        err_sm = validate_restore_output(y_sm, x_sm)
        record("interface_contract_and_safety", "restore_readonly_and_mask", err_sm is None, err_sm or "OK")
    except Exception as exc:
        record("interface_contract_and_safety", "restore_readonly_and_mask", False, f"{type(exc).__name__}: {exc}")

    try:
        rng_c = np.random.default_rng(2026)
        sc_c = make_ro(rng_c.normal(size=1024))
        ev_c = (rng_c.random(1024) < 0.5).astype(np.float64)
        ev_c[0] = 1.0
        tm_c = rng_c.integers(1, 73, size=1024).astype(np.float64)
        tm_c[0] = 5.0
        lab_c = make_ro(np.column_stack([ev_c, tm_c]))
        out_c = CoxLossCls().calibrate(sc_c, lab_c)
        b_c, h_c, err_c = validate_calibrate_output(out_c)
        record(
            "interface_contract_and_safety",
            "calibrate_readonly_and_bounds",
            err_c is None,
            err_c or f"b={b_c:.4f}, h={np.round(h_c, 4).tolist()}",
        )
    except Exception as exc:
        record("interface_contract_and_safety", "calibrate_readonly_and_bounds", False, f"{type(exc).__name__}: {exc}")

    # --- Family 3: Adversarial Calibration Boundary Cases ---
    def check_cal_boundary(case_name, scores_in, labels_in, max_surv_mae=0.025):
        try:
            s_ro = make_ro(scores_in)
            l_ro = make_ro(labels_in)
            out = CoxLossCls().calibrate(s_ro, l_ro)
            b_hat, h_hat, err = validate_calibrate_output(out)
            if err is not None:
                record("adversarial_calibration_boundaries", case_name, False, err)
                return
            B_ref, H_ref = exact_cox_breslow(scores_in, labels_in)
            S_hat = np.exp(-h_hat[None, :] * np.exp(b_hat * scores_in)[:, None])
            S_ref = np.exp(-H_ref[None, :] * np.exp(B_ref * scores_in)[:, None])
            surv_mae = float(np.mean(np.abs(S_hat - S_ref)))
            ok = (
                np.all(np.isfinite(S_hat))
                and np.all(S_hat >= 0.0)
                and np.all(S_hat <= 1.0)
                and np.all(S_hat[:, 0] >= S_hat[:, 1] - 1e-15)
                and np.all(S_hat[:, 1] >= S_hat[:, 2] - 1e-15)
                and surv_mae <= max_surv_mae
            )
            record(
                "adversarial_calibration_boundaries",
                case_name,
                ok,
                f"b={b_hat:.4f} (ref {B_ref:.4f}), h={np.round(h_hat,4).tolist()} (ref {np.round(H_ref,4).tolist()}), surv_mae={surv_mae:.5f}",
            )
        except Exception as exc:
            record("adversarial_calibration_boundaries", case_name, False, f"{type(exc).__name__}: {exc}")

    rng_b = np.random.default_rng(9001)
    # 3a: Lower bound b=0.25 (inverted/zero signal)
    s_lo = rng_b.normal(size=1024)
    t_lo = np.clip(np.ceil(-np.log(rng_b.uniform(1e-12, 1.0, 1024)) / (0.02 * np.exp(-0.4 * s_lo))), 1.0, 72.0)
    ev_lo = (rng_b.random(1024) < 0.65).astype(np.float64)
    ev_lo[np.argmin(t_lo)] = 1.0
    t_lo[np.argmin(t_lo)] = 4.0
    check_cal_boundary("cal_boundary_low_slope", s_lo, np.column_stack([ev_lo, t_lo]))

    # 3b: Upper bound b=2.0 (very steep true slope 2.8)
    s_hi = rng_b.normal(scale=0.6, size=1024)
    t_ev_hi = -np.log(rng_b.uniform(1e-12, 1.0, 1024)) / (0.015 * np.exp(2.8 * s_hi))
    t_c_hi = np.minimum(-np.log(rng_b.uniform(1e-12, 1.0, 1024)) / 0.012, 72.0)
    ev_hi = ((t_ev_hi <= t_c_hi) & (t_ev_hi <= 72.0)).astype(np.float64)
    t_hi = np.clip(np.ceil(np.minimum(np.minimum(t_ev_hi, t_c_hi), 72.0)), 1.0, 72.0)
    check_cal_boundary("cal_boundary_high_slope", s_hi, np.column_stack([ev_hi, t_hi]))

    # 3c: All deaths occur in months 1..12 -> h[0] == h[1] == h[2]
    s_ea = rng_b.normal(scale=0.7, size=1024)
    t_ev_ea = -np.log(rng_b.uniform(1e-12, 1.0, 1024)) / (0.025 * np.exp(1.0 * s_ea))
    ev_ea = (t_ev_ea <= 12.0).astype(np.float64)
    t_ea = np.where(ev_ea > 0.5, np.clip(np.ceil(t_ev_ea), 1.0, 12.0), rng_b.integers(13, 73, size=1024).astype(np.float64))
    check_cal_boundary("cal_early_only_deaths", s_ea, np.column_stack([ev_ea, t_ea]))

    # 3d: Uncentered score (+2.2 shift) + heavy Breslow ties (only multiples of 6 months)
    s_sh = rng_b.normal(loc=2.2, scale=0.6, size=1024)
    t_ev_sh = -np.log(rng_b.uniform(1e-12, 1.0, 1024)) / (0.002 * np.exp(0.95 * s_sh))
    t_c_sh = np.minimum(-np.log(rng_b.uniform(1e-12, 1.0, 1024)) / 0.015, 72.0)
    ev_sh = ((t_ev_sh <= t_c_sh) & (t_ev_sh <= 72.0)).astype(np.float64)
    t_raw = np.minimum(np.minimum(t_ev_sh, t_c_sh), 72.0)
    t_sh = np.clip(np.ceil(t_raw / 6.0) * 6.0, 6.0, 72.0)
    check_cal_boundary("cal_uncentered_shift_heavy_ties", s_sh, np.column_stack([ev_sh, t_sh]))

    # --- Family 4: Determinism & Statelessness Across Calls ---
    try:
        cp1, lp1, _, xp1, lab1 = generate_center_draw(REGIMES[0], SEED_BASE + 9991, net)
        cp2, lp2, _, xp2, lab2 = generate_center_draw(REGIMES[4], SEED_BASE + 9992, net)
        y1_a = np.stack([restore_fn(make_ro(cp1[:, m]), make_ro(lp1[:, m]), make_ro(xp1[:, m])) for m in range(3)], axis=1)
        b1_a, h1_a, err1_a = validate_calibrate_output(CoxLossCls().calibrate(make_ro(net.scores(y1_a[:1024])), make_ro(lab1)))
        # Intervening call on a completely different shifted center
        y2 = np.stack([restore_fn(make_ro(cp2[:, m]), make_ro(lp2[:, m]), make_ro(xp2[:, m])) for m in range(3)], axis=1)
        _ = CoxLossCls().calibrate(make_ro(net.scores(y2[:1024])), make_ro(lab2))
        # Repeat draw 1
        y1_b = np.stack([restore_fn(make_ro(cp1[:, m]), make_ro(lp1[:, m]), make_ro(xp1[:, m])) for m in range(3)], axis=1)
        b1_b, h1_b, err1_b = validate_calibrate_output(CoxLossCls().calibrate(make_ro(net.scores(y1_b[:1024])), make_ro(lab1)))
        obs1 = ~np.isnan(xp1)
        ok_det = (
            err1_a is None
            and err1_b is None
            and np.array_equal(np.isnan(y1_a), np.isnan(y1_b))
            and float(np.max(np.abs(y1_a[obs1] - y1_b[obs1]))) <= 1e-12
            and abs(b1_a - b1_b) <= 1e-12
            and float(np.max(np.abs(h1_a - h1_b))) <= 1e-12
        )
        max_dy = float(np.max(np.abs(y1_a[obs1] - y1_b[obs1]))) if np.array_equal(np.isnan(y1_a), np.isnan(y1_b)) else float("inf")
        record(
            "determinism_and_statelessness",
            "repeat_after_intervening_center",
            ok_det,
            f"max_dy={max_dy:.3e}, db={abs((b1_a or 0)-(b1_b or 0)):.3e}",
        )
    except Exception as exc:
        record("determinism_and_statelessness", "repeat_after_intervening_center", False, f"{type(exc).__name__}: {exc}")

    # --- Families 5 & 6: 12 Hidden Regimes x 3 Independent Center Draws = 36 Draws ---
    regime_results = []
    draw_failures = 0
    for r_idx, cfg in enumerate(REGIMES):
        draw_metrics = []
        reg_err = None
        for d_idx in range(3):
            seed = SEED_BASE + r_idx * 100 + d_idx
            try:
                cp, lp, cpat, xpat, labels = generate_center_draw(cfg, seed, net)
                y_streams = []
                for m in range(3):
                    ym = restore_fn(make_ro(cp[:, m]), make_ro(lp[:, m]), make_ro(xpat[:, m]))
                    err_m = validate_restore_output(ym, xpat[:, m])
                    if err_m is not None:
                        raise ValueError(f"stream {m}: {err_m}")
                    y_streams.append(ym)
                y_pat = np.ascontiguousarray(np.stack(y_streams, axis=1), dtype=np.float64)
                s_hist = make_ro(net.scores(y_pat[:1024]))
                out_cal = CoxLossCls().calibrate(s_hist, make_ro(labels))
                b_hat, h_hat, err_cal = validate_calibrate_output(out_cal)
                if err_cal is not None:
                    raise ValueError(f"calibrate: {err_cal}")
                dm = eval_draw_metrics(net, cpat, y_pat, labels, b_hat, h_hat)
                draw_metrics.append(dm)
            except Exception as exc:
                draw_failures += 1
                reg_err = f"draw {d_idx}: {type(exc).__name__}: {exc}"
                break

        if reg_err is not None or len(draw_metrics) != 3:
            regime_results.append({
                "name": cfg["name"],
                "error": reg_err or "incomplete draws",
                "transfer": float("inf"),
                "early": float("inf"),
                "late": float("inf"),
                "order": float("inf"),
                "withdrawal": float("inf"),
            })
            record("hidden_12_regimes_max_regime_slas", cfg["name"], False, reg_err or "incomplete draws")
        else:
            r_agg = {
                "name": cfg["name"],
                "transfer": float(np.mean([m["transfer"] for m in draw_metrics])),
                "early": float(np.mean([m["early"] for m in draw_metrics])),
                "late": float(np.mean([m["late"] for m in draw_metrics])),
                "order": float(math.sqrt(np.mean([m["order_sq"] for m in draw_metrics]))),
                "withdrawal": float(np.mean([m["withdrawal"] for m in draw_metrics])),
            }
            regime_results.append(r_agg)
            ok_r = all(r_agg[k] <= REGIME_LIMITS[k] for k in REGIME_LIMITS)
            detail_r = " ".join(f"{k}={r_agg[k]:.5f}" for k in ("transfer", "early", "late", "order", "withdrawal"))
            record("hidden_12_regimes_max_regime_slas", cfg["name"], ok_r, detail_r)

    # Pooled & coordinatewise max SLA gates
    pooled_vals = {}
    max_vals = {}
    for k in ("transfer", "early", "late", "order", "withdrawal"):
        vals = [r[k] for r in regime_results]
        p_val = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float("inf")
        m_val = float(np.max(vals)) if all(math.isfinite(v) for v in vals) else float("inf")
        pooled_vals[k] = p_val
        max_vals[k] = m_val
        ok_p = math.isfinite(p_val) and (p_val <= POOLED_LIMITS[k])
        hr_p = (POOLED_LIMITS[k] - p_val) / POOLED_LIMITS[k] * 100.0 if math.isfinite(p_val) else float("-inf")
        record(
            "hidden_12_regimes_pooled_slas",
            f"pooled_{k}",
            ok_p,
            f"val={p_val:.5f} <= {POOLED_LIMITS[k]:.5f} (headroom={hr_p:+.1f}%)",
        )

    # --- Family 7: Resource & Memory Budget ---
    peak_mib = get_peak_rss_mib()
    elapsed_sec = time.time() - t_start
    record(
        "resource_and_memory_budget",
        "peak_memory_under_3gib",
        peak_mib <= MEMORY_LIMIT_MIB,
        f"peak_rss={peak_mib:.1f} MiB <= {MEMORY_LIMIT_MIB:.0f} MiB",
    )
    record(
        "resource_and_memory_budget",
        "runtime_within_budget",
        elapsed_sec < 550.0,
        f"elapsed={elapsed_sec:.2f}s",
    )

    metrics_summary = {
        "pooled": pooled_vals,
        "max_regime": max_vals,
        "pooled_limits": POOLED_LIMITS,
        "regime_limits": REGIME_LIMITS,
        "regimes": regime_results,
        "peak_rss_mib": round(peak_mib, 2),
        "elapsed_sec": round(elapsed_sec, 3),
        "draw_failures": draw_failures,
    }
    write_results(cases, families, metrics_summary, elapsed_sec)


def write_results(cases, families, metrics_summary, elapsed_sec):
    os.makedirs("/logs/verifier", exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["status"] == "pass")
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    # Sanitize inf/nan for strict JSON compliance
    def sanitize(obj):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return str(obj)
            return obj
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed_sec, 3),
        "families": families,
        "metrics": sanitize(metrics_summary),
        "cases": cases,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(f"Verification finished: {passed}/{total} passed, reward={reward:.1f}, elapsed={elapsed_sec:.2f}s")
    if failed > 0:
        for c in cases:
            if c["status"] != "pass":
                print(f"  FAIL [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        err_txt = traceback.format_exc()
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_runtime", "name": "unhandled_exception", "status": "fail", "detail": err_txt[-1000:]}],
        }
        with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
            fh.write("0.0\n")
        print(err_txt)
        sys.exit(0)
