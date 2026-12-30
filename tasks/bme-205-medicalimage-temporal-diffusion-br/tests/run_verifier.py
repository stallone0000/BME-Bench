"""Independent hidden verifier for bme-205-medicalimage-temporal-diffusion-br.

Strictly enforces CONTRACT.md:
- Protected code byte-for-byte integrity and runtime forward-operator agreement <= 1e-12
- Anti-bypass: fit callable dynamically verified on every case (no import-time caching)
- Input immutability, smoke validity, determinism, and cross-case independence <= 1e-9
- Exact inclusive physical state bounds (zero tolerance) and strict parent->child arrival
- 12 independent hidden regimes x 5 studies = 60 graded studies rebuilt with protected render
- Exact 5 quantitative error metrics, pooled & worst-regime ceilings (unrounded float64)
- Resource budgets: peak RSS <= 3 GiB, elapsed time <= 600 s
"""
import copy
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback
import numpy as np

# Ensure /tests and /workspace are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.environ.get("BME_WORKSPACE", "/workspace")
sys.path.insert(0, WORKSPACE)

import ref_ops
import synth_regimes

LOG_DIR = os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier")
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 600.0
STUDIES_PER_REGIME = 5

CEILINGS = {
    "anatomy_rmse": {"pooled": 0.08, "worst": 0.1164},
    "vessel_density": {"pooled": 0.014, "worst": 0.018},
    "temporal_change": {"pooled": 0.0378, "worst": 0.0494},
    "distal_enhancement": {"pooled": 0.0258, "worst": 0.0398},
    "mask_dice_loss": {"pooled": 0.0084, "worst": 0.0112},
}


def _snapshot_case(case):
    snap = {}
    for k, v in case.items():
        arr = np.asarray(v)
        snap[k] = (arr.shape, str(arr.dtype), hashlib.sha256(arr.tobytes()).hexdigest())
    return snap


def _check_case_unmutated(case, snap_before):
    if set(case.keys()) != set(snap_before.keys()):
        return False, f"Case keys mutated: {set(case.keys())} != {set(snap_before.keys())}"
    for k, (sh, dt, h) in snap_before.items():
        arr = np.asarray(case[k])
        if arr.shape != sh or str(arr.dtype) != dt:
            return False, f"Key {k} shape/dtype mutated"
        if hashlib.sha256(arr.tobytes()).hexdigest() != h:
            return False, f"Key {k} values mutated in-place"
    return True, "ok"


def _check_protected_files():
    errors = []
    for fname, (plen, expected_sha) in ref_ops.PROTECTED_PREFIXES.items():
        fpath = os.path.join(WORKSPACE, fname)
        if not os.path.isfile(fpath):
            errors.append(f"Missing required file {fname}")
            continue
        raw = open(fpath, "rb").read()
        if len(raw) < plen:
            errors.append(f"{fname} shorter than protected prefix ({len(raw)} < {plen})")
            continue
        prefix = raw[:plen]
        actual_sha = hashlib.sha256(prefix).hexdigest()
        if actual_sha != expected_sha:
            errors.append(f"{fname} protected header modified (sha mismatch)")
            continue
        # Ensure marker ends the line cleanly
        if len(raw) > plen and raw[plen : plen + 1] not in (b"\n", b"\r"):
            errors.append(f"{fname} marker line modified after '# === extension ==='")
    return errors


def _check_protected_operators(flow_mod, inf_mod, test_case):
    errors = []
    for sym in ("GammaVariate", "VesselNode", "compute_contrast_dynamics", "propagate"):
        if not hasattr(flow_mod, sym):
            errors.append(f"bolus_simulation.{sym} missing at runtime")
    for sym in ("_residual_from_pair", "response", "fields", "render", "predict_sequence"):
        if not hasattr(inf_mod, sym):
            errors.append(f"inference.{sym} missing at runtime")
    if errors:
        return errors

    T, H, W = test_case["cine"].shape
    G = int(test_case["group"].max()) + 1
    rng = np.random.default_rng(9991)
    q = np.concatenate([rng.uniform(0.6, 1.5, size=G), [0.05, 0.11, 11.5]]).astype(np.float64)
    warp = rng.uniform(-1.5, 1.5, size=(T, 2, 5)).astype(np.float64)
    shift = rng.uniform(-2.0, 2.0, size=(T, 2)).astype(np.float64)

    # Compare propagate
    t0_c, u_c = flow_mod.propagate(test_case, q)
    t0_r, u_r = ref_ops.propagate(test_case, q)
    if max(float(np.max(np.abs(t0_c - t0_r))), float(np.max(np.abs(u_c - u_r)))) > 1e-12:
        errors.append("bolus_simulation.propagate deviates > 1e-12 from reference")

    # Compare response
    R_c = inf_mod.response(test_case).toarray()
    R_r = ref_ops.response(test_case).toarray()
    if float(np.max(np.abs(R_c - R_r))) > 1e-12:
        errors.append("inference.response deviates > 1e-12 from reference")

    # Compare fields
    p_c, b_c = inf_mod.fields(test_case)
    p_r, b_r = ref_ops.fields(test_case)
    if max(float(np.max(np.abs(p_c - p_r))), float(np.max(np.abs(b_c - b_r)))) > 1e-12:
        errors.append("inference.fields deviates > 1e-12 from reference")

    # Compare render
    bg_c, v_c, u2_c = inf_mod.render(test_case, q, warp, shift)
    bg_r, v_r, u2_r = ref_ops.render(test_case, q, warp, shift)
    max_diff = max(
        float(np.max(np.abs(bg_c - bg_r))),
        float(np.max(np.abs(v_c - v_r))),
        float(np.max(np.abs(u2_c - u2_r))),
    )
    if max_diff > 1e-12:
        errors.append(f"inference.render deviates {max_diff:.3e} > 1e-12 from reference")

    return errors


def _validate_prediction(case, out):
    """Validate shapes, dtypes, finiteness, exact physical bounds, and render agreement."""
    T, H, W = case["cine"].shape
    N = len(case["tree"])
    G = int(case["group"].max()) + 1

    if not isinstance(out, tuple) or len(out) != 6:
        return None, f"predict_sequence must return a 6-tuple, got {type(out).__name__}"

    q, warp, shift, B_ret, V_ret, U_ret = out
    expected = [
        ("q", q, (G + 3,)),
        ("warp", warp, (T, 2, 5)),
        ("shift", shift, (T, 2)),
        ("B", B_ret, (T, H, W)),
        ("V", V_ret, (T, H, W)),
        ("U", U_ret, (T, N)),
    ]
    for name, arr, shp in expected:
        if not isinstance(arr, np.ndarray):
            return None, f"{name} is not a NumPy ndarray"
        if arr.dtype != np.float64:
            return None, f"{name} dtype is {arr.dtype}, expected float64"
        if arr.shape != shp:
            return None, f"{name} shape is {arr.shape}, expected {shp}"
        if not np.all(np.isfinite(arr)):
            return None, f"{name} contains non-finite values"

    # Strict inclusive physical bounds (NO tolerance!)
    if np.any(q[:G] < 0.4) or np.any(q[:G] > 2.0):
        return None, f"q[:G] out of [0.4, 2.0]: [{q[:G].min()}, {q[:G].max()}]"
    if q[-3] < -0.03 or q[-3] > 0.23:
        return None, f"q[-3] (start) out of [-0.03, 0.23]: {q[-3]}"
    if q[-2] < 0.055 or q[-2] > 0.21:
        return None, f"q[-2] (beta) out of [0.055, 0.21]: {q[-2]}"
    if q[-1] < 5.0 or q[-1] > 16.0:
        return None, f"q[-1] (gain) out of [5.0, 16.0]: {q[-1]}"
    if np.any(warp < -5.0) or np.any(warp > 5.0):
        return None, f"warp out of [-5.0, 5.0]: [{warp.min()}, {warp.max()}]"
    if np.any(shift < -6.0) or np.any(shift > 6.0):
        return None, f"shift out of [-6.0, 6.0]: [{shift.min()}, {shift.max()}]"

    # Rebuild using protected reference operators
    t0_ref, U_ref = ref_ops.propagate(case, q)
    if not np.all(np.isfinite(t0_ref)):
        return None, "Non-finite arrival times t0"
    parent = case["parent"]
    if np.any(t0_ref[1:] <= t0_ref[parent]):
        return None, "Child arrival time does not strictly follow parent arrival"
    if np.any(U_ref < 0.0) or np.any(U_ref > 1.0 + 1e-10):
        return None, f"U out of [0, 1+1e-10]: [{U_ref.min()}, {U_ref.max()}]"

    B_ref, V_ref, U_ref2 = ref_ops.render(case, q, warp, shift)
    if np.any(B_ref < 0.0) or np.any(B_ref > 255.0):
        return None, f"B out of [0, 255]: [{B_ref.min()}, {B_ref.max()}]"
    if np.any(V_ref < 0.0) or np.any(V_ref > 255.0):
        return None, f"V out of [0, 255]: [{V_ref.min()}, {V_ref.max()}]"

    # Check returned arrays match protected render within 1e-9
    for name, ret, ref in (("B", B_ret, B_ref), ("V", V_ret, V_ref), ("U", U_ret, U_ref2)):
        err = float(np.max(np.abs(ret - ref)))
        if err > 1e-9:
            return None, f"Returned {name} differs from protected render by {err:.3e} > 1e-9"

    return (q.copy(), warp.copy(), shift.copy(), B_ref, V_ref, U_ref2), "ok"


def _rel_l2(X, x):
    return float(np.sqrt(np.sum((X - x) ** 2) / max(float(np.sum(x ** 2)), 1e-12)))


def _compute_metrics(case, B, V, U, truth):
    b, v, u = truth["B"], truth["V"], truth["U"]
    anatomy_rmse = float(np.sqrt(np.mean((B - b) ** 2)))
    vessel_density = _rel_l2(V, v)
    temporal_change = _rel_l2(np.diff(V, axis=0), np.diff(v, axis=0))

    N = len(case["tree"])
    leaves = sorted(set(range(N)) - set(case["parent"].tolist()))
    distal_enhancement = _rel_l2(U[:, leaves], u[:, leaves])

    M = V > 20.0
    m = v > 20.0
    denom = int(np.count_nonzero(M) + np.count_nonzero(m))
    if denom == 0:
        mask_dice_loss = 0.0
    else:
        mask_dice_loss = float(np.count_nonzero(np.logical_xor(M, m)) / denom)

    return {
        "anatomy_rmse": anatomy_rmse,
        "vessel_density": vessel_density,
        "temporal_change": temporal_change,
        "distal_enhancement": distal_enhancement,
        "mask_dice_loss": mask_dice_loss,
    }


def _write_outputs(results, reward):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t_start = time.perf_counter()
    cases_log = []
    families = {}

    def record(case_id, family, passed, detail="", metrics=None):
        entry = {
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Protected file integrity check
    file_errs = _check_protected_files()
    record(
        "protected_headers_byte_match",
        "F_integrity",
        len(file_errs) == 0,
        "ok" if not file_errs else "; ".join(file_errs),
    )

    # 2. Import candidate modules
    try:
        flow_mod = importlib.import_module("bolus_simulation")
        inf_mod = importlib.import_module("inference")
    except Exception as exc:
        record("module_import", "F_integrity", False, f"Import failed: {exc}")
        _finalize(cases_log, families, t_start, summary={"error": str(exc)})
        return

    # 3. Generate smoke case and all 60 graded studies
    smoke_case = synth_regimes.make_smoke_case()
    studies = []
    for r_idx in range(len(synth_regimes.REGIME_SPECS)):
        for s_idx in range(STUDIES_PER_REGIME):
            studies.append(synth_regimes.generate_study(r_idx, s_idx))

    # 4. Protected runtime forward operators check (<= 1e-12)
    op_errs = _check_protected_operators(flow_mod, inf_mod, studies[0][0])
    record(
        "protected_forward_operators",
        "F_integrity",
        len(op_errs) == 0,
        "ok" if not op_errs else "; ".join(op_errs),
    )

    # 5. Dynamic fit-callable spy (catches never-called fit AND import-time caching!)
    orig_fit = flow_mod.fit
    fit_counter = {"n": 0}

    def spy_fit(*args, **kwargs):
        fit_counter["n"] += 1
        return orig_fit(*args, **kwargs)

    flow_mod.fit = spy_fit
    # Also ensure inference.flow points to the same module's updated fit
    if hasattr(inf_mod, "flow"):
        inf_mod.flow.fit = spy_fit

    # 6. Smoke case check (via predict_sequence AND direct estimate with custom spy)
    try:
        snap = _snapshot_case(smoke_case)
        fit_counter["n"] = 0
        out_smoke = inf_mod.predict_sequence(smoke_case)
        unmut, mut_msg = _check_case_unmutated(smoke_case, snap)
        val_smoke, val_msg = _validate_prediction(smoke_case, out_smoke)
        fit_used = fit_counter["n"] >= 1
        ok_smoke = (val_smoke is not None) and unmut and fit_used
        detail = "ok"
        if not ok_smoke:
            detail = f"val={val_msg}; unmut={mut_msg}; fit_calls={fit_counter['n']}"
        record("smoke_predict_sequence", "F_api_antibypass", ok_smoke, detail)

        # Direct estimate(case, custom_spy) test on smoke case
        direct_calls = {"n": 0}

        def direct_spy(*args, **kwargs):
            direct_calls["n"] += 1
            return orig_fit(*args, **kwargs)

        est_res = inf_mod.estimate(smoke_case, direct_spy)
        est_ok = (
            isinstance(est_res, tuple)
            and len(est_res) == 3
            and direct_calls["n"] >= 1
        )
        record(
            "smoke_estimate_direct_fit_spy",
            "F_api_antibypass",
            est_ok,
            "ok" if est_ok else f"direct_fit_calls={direct_calls['n']}",
        )
    except Exception as exc:
        record("smoke_predict_sequence", "F_api_antibypass", False, f"Exception: {exc}")
        record("smoke_estimate_direct_fit_spy", "F_api_antibypass", False, "Skipped due to smoke crash")

    # 7. Run all 60 hidden studies across 12 regimes
    regime_metrics = {spec["name"]: [] for spec in synth_regimes.REGIME_SPECS}
    saved_first_state = None
    study0_case = studies[0][0]
    all_fit_called = True
    all_unmutated = True
    all_bounds_ok = True
    determinism_immediate_ok = False
    determinism_cross_case_ok = False

    for idx, (case, truth) in enumerate(studies):
        sid = truth["study_id"]
        rname = truth["regime"]
        snap = _snapshot_case(case)
        fit_counter["n"] = 0
        try:
            out = inf_mod.predict_sequence(case)
            unmut, mut_msg = _check_case_unmutated(case, snap)
            val, val_msg = _validate_prediction(case, out)
            fit_used = fit_counter["n"] >= 1
        except Exception as exc:
            unmut, mut_msg = False, f"Exception: {exc}"
            val, val_msg = None, f"Exception: {exc}"
            fit_used = False

        if not fit_used:
            all_fit_called = False
        if not unmut:
            all_unmutated = False
        if val is None:
            all_bounds_ok = False
            record(sid, rname, False, f"val={val_msg}; unmut={mut_msg}; fit_calls={fit_counter['n']}")
            continue

        q_p, warp_p, shift_p, B_p, V_p, U_p = val
        m = _compute_metrics(case, B_p, V_p, U_p, truth)
        regime_metrics[rname].append(m)
        ok_case = unmut and fit_used
        record(
            sid,
            rname,
            ok_case,
            "ok" if ok_case else f"unmut={mut_msg}; fit_calls={fit_counter['n']}",
            metrics=m,
        )

        # Determinism check (immediate repeat on study 0)
        if idx == 0:
            saved_first_state = (q_p.copy(), warp_p.copy(), shift_p.copy())
            try:
                out_rep = inf_mod.predict_sequence(study0_case)
                val_rep, _ = _validate_prediction(study0_case, out_rep)
                if val_rep is not None:
                    diff_imm = max(
                        float(np.max(np.abs(val_rep[0] - saved_first_state[0]))),
                        float(np.max(np.abs(val_rep[1] - saved_first_state[1]))),
                        float(np.max(np.abs(val_rep[2] - saved_first_state[2]))),
                    )
                    determinism_immediate_ok = diff_imm <= 1e-9
            except Exception:
                determinism_immediate_ok = False

            # Direct estimate(study0, custom_spy) anti-bypass test on a graded study
            d_calls = {"n": 0}

            def graded_spy(*args, **kwargs):
                d_calls["n"] += 1
                return orig_fit(*args, **kwargs)

            try:
                est_g = inf_mod.estimate(study0_case, graded_spy)
                ok_g = isinstance(est_g, tuple) and len(est_g) == 3 and d_calls["n"] >= 1
            except Exception:
                ok_g = False
            record(
                "graded_estimate_direct_fit_spy",
                "F_api_antibypass",
                ok_g,
                "ok" if ok_g else f"direct_fit_calls={d_calls['n']}",
            )

        # Cross-case independence check after 6 distinct studies
        if idx == 5 and saved_first_state is not None:
            try:
                out_ind = inf_mod.predict_sequence(study0_case)
                val_ind, _ = _validate_prediction(study0_case, out_ind)
                if val_ind is not None:
                    diff_ind = max(
                        float(np.max(np.abs(val_ind[0] - saved_first_state[0]))),
                        float(np.max(np.abs(val_ind[1] - saved_first_state[1]))),
                        float(np.max(np.abs(val_ind[2] - saved_first_state[2]))),
                    )
                    determinism_cross_case_ok = diff_ind <= 1e-9
            except Exception:
                determinism_cross_case_ok = False

    record(
        "fit_called_every_study",
        "F_api_antibypass",
        all_fit_called,
        "ok" if all_fit_called else "fit callable was not invoked on at least one study",
    )
    record(
        "inputs_unmutated_every_study",
        "F_api_antibypass",
        all_unmutated,
        "ok" if all_unmutated else "Input dictionary/array was mutated on at least one study",
    )
    record(
        "physical_bounds_every_study",
        "F_physical_bounds",
        all_bounds_ok,
        "ok" if all_bounds_ok else "Physical bounds or render consistency failed on at least one study",
    )
    record(
        "determinism_immediate_repeat",
        "F_determinism_independence",
        determinism_immediate_ok,
        "ok" if determinism_immediate_ok else "Immediate repeat differed > 1e-9 or failed",
    )
    record(
        "independence_after_other_studies",
        "F_determinism_independence",
        determinism_cross_case_ok,
        "ok" if determinism_cross_case_ok else "Cross-case repeat differed > 1e-9 or failed",
    )

    # 8. Aggregate 12 regimes -> pooled & worst ceilings (exact unrounded float64)
    per_regime_means = {}
    complete_regimes = True
    for spec in synth_regimes.REGIME_SPECS:
        rname = spec["name"]
        mlist = regime_metrics[rname]
        if len(mlist) != STUDIES_PER_REGIME:
            complete_regimes = False
            continue
        per_regime_means[rname] = {
            axis: float(np.mean([m[axis] for m in mlist]))
            for axis in CEILINGS
        }

    sla_summary = {}
    if complete_regimes:
        ordered_names = [spec["name"] for spec in synth_regimes.REGIME_SPECS]
        for axis, lims in CEILINGS.items():
            vals = [per_regime_means[rn][axis] for rn in ordered_names]
            pooled = float(np.mean(vals))
            worst_idx = int(np.argmax(vals))  # First index on ties
            worst = float(vals[worst_idx])
            worst_regime = ordered_names[worst_idx]

            p_ok = pooled <= lims["pooled"]
            w_ok = worst <= lims["worst"]
            sla_summary[axis] = {
                "pooled": pooled,
                "pooled_ceiling": lims["pooled"],
                "pooled_headroom_pct": 100.0 * (lims["pooled"] - pooled) / lims["pooled"],
                "pooled_pass": p_ok,
                "worst": worst,
                "worst_regime": worst_regime,
                "worst_ceiling": lims["worst"],
                "worst_headroom_pct": 100.0 * (lims["worst"] - worst) / lims["worst"],
                "worst_pass": w_ok,
            }
            record(
                f"sla_{axis}_pooled",
                "F_quantitative_slas",
                p_ok,
                f"{pooled:.6f} <= {lims['pooled']} (headroom {sla_summary[axis]['pooled_headroom_pct']:.1f}%)",
            )
            record(
                f"sla_{axis}_worst",
                "F_quantitative_slas",
                w_ok,
                f"{worst:.6f} ({worst_regime}) <= {lims['worst']} (headroom {sla_summary[axis]['worst_headroom_pct']:.1f}%)",
            )
    else:
        for axis in CEILINGS:
            record(f"sla_{axis}_pooled", "F_quantitative_slas", False, "Incomplete studies")
            record(f"sla_{axis}_worst", "F_quantitative_slas", False, "Incomplete studies")

    # 9. Resource & runtime checks
    elapsed = time.perf_counter() - t_start
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    record(
        "peak_rss_under_3gib",
        "F_resources",
        rss_kib <= MAX_RSS_KIB,
        f"{rss_kib / (1024 * 1024):.3f} GiB <= 3.000 GiB",
    )
    record(
        "wall_time_under_600s",
        "F_resources",
        elapsed <= MAX_WALL_SEC,
        f"{elapsed:.2f} s <= {MAX_WALL_SEC:.1f} s",
    )

    _finalize(
        cases_log,
        families,
        t_start,
        summary={
            "elapsed_sec": elapsed,
            "peak_rss_gib": rss_kib / (1024.0 * 1024.0),
            "sla": sla_summary,
            "per_regime_means": per_regime_means,
        },
    )


def _finalize(cases_log, families, t_start, summary=None):
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases_log,
        "summary": summary or {},
    }
    _write_outputs(results, reward)
    print(f"Verifier complete: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={time.perf_counter()-t_start:.2f}s")
    if summary and "sla" in summary and summary["sla"]:
        for axis, st in summary["sla"].items():
            print(
                f"  {axis:20s}: pooled={st['pooled']:.5f}/{st['pooled_ceiling']} "
                f"({st['pooled_headroom_pct']:+5.1f}%) | "
                f"worst={st['worst']:.5f}/{st['worst_ceiling']} "
                f"({st['worst_headroom_pct']:+5.1f}%, {st['worst_regime']})"
            )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"F_crash": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "verifier_crash", "family": "F_crash", "passed": False, "detail": tb}],
            "summary": {"error": str(exc)},
        }
        _write_outputs(fallback, 0.0)
        print(f"Verifier crashed cleanly: {exc}", file=sys.stderr)
