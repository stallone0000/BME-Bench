"""Coupled acquisition and target verifier for Longitudinal Target Audit (CONTRACT.md)."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Ensure /workspace is on sys.path for importing candidate pipeline
WORKSPACE = Path(os.environ.get("BM_WORKSPACE", "/workspace")).resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from b_metrics import compute_coverage, evaluate_pair_metrics, mass_reference, oriented_cells
from b_phantom_gen import REGIMES, generate_phantom_case, generate_planning_unit_cases


# Exact SHA-256 hashes from PUBLIC-HANDOFF.md
IMMUTABLE_HASHES = {
    "pipeline.py": "19329b112fcb527835eb8ad9420c9aea3584795147fd47147df687d68cb7f749",
    "evaluation/metrics.py": "ca3aed164936847016e240a9e8d6021d35e17572e5a399a2c0e215261d0e711c",
    "evaluation/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "preprocessing/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

STARTER_MODIFIABLE_HASHES = {
    "preprocessing/norm_ss_coregistration.py": "86eed9d965cc64965a8dbec6e518f7a91de4433b4489e2b2eb5795f69ee77897",
    "evaluation/evaluate.py": "cee21a17ca958d9fd6e9e159b5027a0ab97de576fe40f723fdecf191fbf1ea55",
}

# Exact CONTRACT.md thresholds (inclusive)
AXES = ("disp_mm", "target_disp_mm", "log_vol", "rec_transport")
CAPS = {
    "pooled": (0.171, 0.198, 0.0175, 0.0478),
    "motion": (0.13, 0.139, 0.014, 0.04),
    "distortion": (0.186, 0.191, 0.019, 0.049),
    "resection": (0.158, 0.204, 0.016, 0.0455),
    "compound": (0.226, 0.277, 0.0223, 0.059),
}
POOLED_LIMITS = dict(zip(AXES, CAPS["pooled"]))

SAFEGUARD_MAX_ABS_DISP = 25.0
SAFEGUARD_MIN_J = 0.45
SAFEGUARD_MAX_J = 2.25
SAFEGUARD_MAX_RT_RMS = 0.045
SAFEGUARD_MAX_COV_DIFF = 0.045
SAFEGUARD_COV_TOL = 1e-7
MEMORY_LIMIT_MIB = 3072.0
TIME_LIMIT_SEC = 600.0
CASES_PER_REGIME = 40
MASTER_SEED = 912873641


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    out.setflags(write=False)
    return out


def _peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kib = max(rss_kib, int(line.split()[1]))
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def _is_binary_mask(arr: np.ndarray) -> bool:
    if arr.dtype == np.bool_:
        return True
    if arr.dtype.kind not in "iuf":
        return False
    if not np.all(np.isfinite(arr)):
        return False
    return bool(np.all((arr == 0) | (arr == 1)))


def run_verification(log_dir: Path) -> int:
    t0 = time.monotonic()
    cases_log: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity & Anti-Bypass (files, symbols, hooks)
    # ------------------------------------------------------------------
    for rel, expected_sha in IMMUTABLE_HASHES.items():
        p = WORKSPACE / rel
        if not p.is_file():
            record_case("integrity_and_antibypass", f"immutable_{rel}", False, "missing file")
        else:
            got = _sha256(p)
            ok = got == expected_sha
            record_case("integrity_and_antibypass", f"immutable_{rel}", ok, "" if ok else f"sha mismatch: {got}")

    for rel, starter_sha in STARTER_MODIFIABLE_HASHES.items():
        p = WORKSPACE / rel
        if not p.is_file():
            record_case("integrity_and_antibypass", f"modified_{rel}", False, "missing file")
        else:
            got = _sha256(p)
            ok = got != starter_sha
            record_case("integrity_and_antibypass", f"modified_{rel}", ok, "" if ok else "file unmodified from starter")

    # Import modules and validate required ordinary Python functions
    try:
        import pipeline
        import preprocessing.norm_ss_coregistration as reg_mod
        import evaluation.evaluate as eval_mod
    except Exception as exc:
        record_case("integrity_and_antibypass", "import_modules", False, f"import error: {exc}")
        return _finalize(log_dir, cases_log, families, t0)

    required_funcs = [
        (reg_mod, "register_recurrence", "preprocessing.norm_ss_coregistration"),
        (reg_mod, "affine_pre_to_post_mm", "preprocessing.norm_ss_coregistration"),
        (eval_mod, "evaluate_tumor_model", "evaluation.evaluate"),
        (eval_mod, "create_standard_plan", "evaluation.evaluate"),
        (eval_mod, "topk_plan", "evaluation.evaluate"),
    ]
    for mod, fname, expected_mod in required_funcs:
        fn = getattr(mod, fname, None)
        ok = inspect.isfunction(fn) and getattr(fn, "__module__", None) == expected_mod
        record_case(
            "integrity_and_antibypass",
            f"symbol_{expected_mod}.{fname}",
            ok,
            "" if ok else f"expected ordinary Python function in {expected_mod}, got {type(fn)} ({getattr(fn, '__module__', None)})",
        )

    # Install call-observation wrappers on module globals
    call_counts = {
        "register_recurrence": 0,
        "affine_pre_to_post_mm": 0,
        "evaluate_tumor_model": 0,
        "create_standard_plan": 0,
        "topk_plan": 0,
    }

    def _wrap(orig, key):
        def _wrapped(*args, **kwargs):
            call_counts[key] += 1
            if key != "evaluate_tumor_model":
                return orig(*args, **kwargs)
            before = call_counts.copy()
            plans, coverage = orig(*args, **kwargs)
            for hook in ("create_standard_plan", "topk_plan"):
                if call_counts[hook] <= before[hook]:
                    raise ValueError(f"missing {hook} in evaluation")
            if (not isinstance(plans, np.ndarray) or not _is_binary_mask(plans)
                    or not isinstance(coverage, np.ndarray) or coverage.shape != (2,2)
                    or coverage.dtype.kind not in "iuf" or not np.all(np.isfinite(coverage))):
                raise ValueError("invalid evaluation arrays")
            return plans, coverage
        _wrapped.__name__ = orig.__name__
        _wrapped.__module__ = orig.__module__
        return _wrapped

    orig_reg = pipeline.register_recurrence
    orig_aff = reg_mod.affine_pre_to_post_mm
    orig_eval = pipeline.evaluate_tumor_model
    orig_std = eval_mod.create_standard_plan
    orig_topk = eval_mod.topk_plan

    wrapped_reg = _wrap(orig_reg, "register_recurrence")
    wrapped_aff = _wrap(orig_aff, "affine_pre_to_post_mm")
    wrapped_eval = _wrap(orig_eval, "evaluate_tumor_model")
    wrapped_std = _wrap(orig_std, "create_standard_plan")
    wrapped_topk = _wrap(orig_topk, "topk_plan")

    pipeline.register_recurrence = wrapped_reg
    reg_mod.register_recurrence = wrapped_reg
    reg_mod.affine_pre_to_post_mm = wrapped_aff
    pipeline.evaluate_tumor_model = wrapped_eval
    eval_mod.evaluate_tumor_model = wrapped_eval
    eval_mod.create_standard_plan = wrapped_std
    eval_mod.topk_plan = wrapped_topk

    # ------------------------------------------------------------------
    # Family 2: Planning Geometry Edge Cases (anisotropic 15mm, ties, fade D, zero rec)
    # ------------------------------------------------------------------
    for uc in generate_planning_unit_cases():
        uname = uc["name"]
        try:
            c_before = dict(call_counts)
            if uc["zero_rec"]:
                tr = [np.zeros(uc["brain"].shape, dtype=np.float64), np.zeros(uc["brain"].shape, dtype=np.float64)]
            else:
                tr = [uc["core"].astype(np.float64), uc["core"].astype(np.float64)]
            plans, cov = eval_mod.evaluate_tumor_model(
                _readonly(uc["core"]),
                _readonly(uc["brain"]),
                _readonly(uc["scores"]),
                _readonly(uc["spacing"]),
                [_readonly(t) for t in tr],
            )
            hooks_ok = (
                call_counts["create_standard_plan"] > c_before["create_standard_plan"]
                and call_counts["topk_plan"] > c_before["topk_plan"]
            )
            shape_ok = (
                isinstance(plans, np.ndarray)
                and plans.shape == (2,) + uc["brain"].shape
                and _is_binary_mask(plans)
                and isinstance(cov, np.ndarray)
                and cov.shape == (2, 2)
                and cov.dtype.kind in "iuf"
                and np.all(np.isfinite(cov))
            )
            if not shape_ok:
                record_case("planning_geometry_unit_edge_cases", uname, False, f"invalid plans/cov shape or dtype")
                continue
            p0 = plans[0].astype(bool)
            p1 = plans[1].astype(bool)
            p0_ok = bool(np.array_equal(p0, uc["plan0_true"]))
            p1_ok = bool(np.array_equal(p1, uc["plan1_true"]))
            expected_cov = compute_coverage((uc["plan0_true"], uc["plan1_true"]), (tr[0], tr[1]))
            cov_ok = bool(np.max(np.abs(np.asarray(cov, dtype=np.float64) - expected_cov)) <= SAFEGUARD_COV_TOL)
            ok = hooks_ok and p0_ok and p1_ok and cov_ok
            detail = ""
            if not ok:
                detail = f"hooks={hooks_ok} p0_exact={p0_ok} (diff={int(np.sum(p0 != uc['plan0_true']))}) p1_exact={p1_ok} (diff={int(np.sum(p1 != uc['plan1_true']))}) cov_ok={cov_ok}"
            record_case("planning_geometry_unit_edge_cases", uname, ok, detail)
        except Exception as exc:
            record_case("planning_geometry_unit_edge_cases", uname, False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Generate and evaluate all acquisition strata
    # ------------------------------------------------------------------
    regime_metrics: dict[str, list[dict]] = {r.name: [] for r in REGIMES}
    all_metrics: list[dict] = []
    cached_cases_for_causality: list[tuple[dict, dict]] = []

    for r_idx, spec in enumerate(REGIMES):
        print(spec.name, round(time.monotonic()-t0,2), flush=True)
        for c_idx in range(CASES_PER_REGIME):
            case_seed = MASTER_SEED + r_idx * 1009 + c_idx * 97
            case = generate_phantom_case(spec, c_idx, case_seed)
            cid = case["case_id"]
            c_before = dict(call_counts)

            try:
                out = pipeline.evaluate(
                    _readonly(case["pre"]),
                    _readonly(case["post"]),
                    _readonly(case["spacing"]),
                    _readonly(case["parameters"]),
                    _readonly(case["centre"]),
                    _readonly(case["baseline"]),
                    _readonly(case["follow"]),
                    _readonly(case["brain"]),
                    _readonly(case["scores"]),
                )
            except Exception as exc:
                record_case("per_pair_safeguards_and_exact_plans", cid, False, f"runtime exception: {exc}")
                continue

            # Check all 5 hooks fired on this case
            missing_hooks = [k for k in call_counts if call_counts[k] <= c_before[k]]
            if missing_hooks:
                record_case("per_pair_safeguards_and_exact_plans", cid, False, f"missing module-global calls: {missing_hooks}")
                continue

            # Validate output schema, shapes, dtypes, finiteness
            if not isinstance(out, dict) or not {"f", "g", "plans", "coverage"}.issubset(out.keys()):
                record_case("per_pair_safeguards_and_exact_plans", cid, False, "missing required output dict keys")
                continue

            f_out, g_out, plans_out, cov_out = out["f"], out["g"], out["plans"], out["coverage"]
            S = case["brain"].shape
            schema_errs = []
            for label, arr in (("f", f_out), ("g", g_out)):
                if not isinstance(arr, np.ndarray) or arr.shape != S + (3,):
                    schema_errs.append(f"{label} bad shape {getattr(arr, 'shape', None)}")
                elif arr.dtype not in (np.float32, np.float64):
                    schema_errs.append(f"{label} bad dtype {arr.dtype}")
                elif not np.all(np.isfinite(arr)):
                    schema_errs.append(f"{label} nonfinite")
            if not isinstance(plans_out, np.ndarray) or plans_out.shape != (2,) + S or not _is_binary_mask(plans_out):
                schema_errs.append("plans invalid shape/binary")
            if (
                not isinstance(cov_out, np.ndarray)
                or cov_out.shape != (2, 2)
                or cov_out.dtype.kind not in "iuf"
                or not np.all(np.isfinite(cov_out))
            ):
                schema_errs.append("coverage invalid shape/dtype/finite")

            for key, shape in (("mass", (2,)+S), ("volume_coverage", (2,2))):
                v = out.get(key)
                if (not isinstance(v, np.ndarray) or v.shape != shape or
                        v.dtype.kind not in "iuf" or not np.all(np.isfinite(v))):
                    schema_errs.append(f"{key} invalid")
            if schema_errs:
                record_case("per_pair_safeguards_and_exact_plans", cid, False, "; ".join(schema_errs))
                continue

            # Exact plan mask verification
            p0 = plans_out[0].astype(bool)
            p1 = plans_out[1].astype(bool)
            p0_exact = bool(np.array_equal(p0, case["plan0_true"]))
            p1_exact = bool(np.array_equal(p1, case["plan1_true"]))

            # Compute all registration & transport metrics
            m = evaluate_pair_metrics(
                f_out,
                g_out,
                case["f_star"],
                case["g_star"],
                case["spacing"],
                case["brain"],
                case["post"][0],
                case["follow"],
                case["plan0_true"],
                case["plan1_true"],
            )

            # Check submitted coverage matches recomputed coverage from submitted f
            cov_recomp_err = float(np.max(np.abs(np.asarray(cov_out, dtype=np.float64) - m["cov_from_f"])))

            safeguard_errs = []
            if not all(oriented_cells(u, case["spacing"]) for u in (f_out, g_out)):
                safeguard_errs.append("inverted or collapsed tetrahedron")
            mass = mass_reference(case["follow"], g_out, case["spacing"])
            truth = mass_reference(case["follow"], case["g_star"], case["spacing"])
            plans = (case["plan0_true"], case["plan1_true"])
            v_cov = compute_coverage(plans, mass)
            expected = np.array([(case["follow"] == 3).sum(), np.isin(case["follow"], [1,3]).sum()])
            if (np.min(out["mass"]) < 0 or np.max(np.abs(out["mass"]-mass)) > 1e-9
                    or np.max(np.abs(out["mass"].sum(axis=(1,2,3))-expected)) > 1e-9):
                safeguard_errs.append("nonconservative volume transfer")
            if np.max(np.abs(out["volume_coverage"]-v_cov)) > SAFEGUARD_COV_TOL:
                safeguard_errs.append("volume coverage mismatch vs g")
            m["cov_max_diff"] = max(m["cov_max_diff"], float(np.max(np.abs(v_cov-compute_coverage(plans, truth)))))
            push = (np.abs(mass-truth).sum(axis=(1,2,3))/expected).mean()
            m["rec_transport"] = .5*(m["rec_transport"]+push)
            if not p0_exact:
                safeguard_errs.append(f"plan0 mismatch ({int(np.sum(p0 != case['plan0_true']))} vox)")
            if not p1_exact:
                safeguard_errs.append(f"plan1 mismatch ({int(np.sum(p1 != case['plan1_true']))} vox)")
            if cov_recomp_err > SAFEGUARD_COV_TOL:
                safeguard_errs.append(f"coverage mismatch vs f: {cov_recomp_err:.3e}")
            if m["max_abs_disp_mm"] > SAFEGUARD_MAX_ABS_DISP:
                safeguard_errs.append(f"max|u|={m['max_abs_disp_mm']:.3f} > {SAFEGUARD_MAX_ABS_DISP}")
            if m["min_j"] < SAFEGUARD_MIN_J or m["max_j"] > SAFEGUARD_MAX_J:
                safeguard_errs.append(f"J range [{m['min_j']:.4f}, {m['max_j']:.4f}] outside [{SAFEGUARD_MIN_J}, {SAFEGUARD_MAX_J}]")
            if m["round_trip_mm"] > SAFEGUARD_MAX_RT_RMS:
                safeguard_errs.append(f"round_trip={m['round_trip_mm']:.4f} > {SAFEGUARD_MAX_RT_RMS}")
            if m["cov_max_diff"] > SAFEGUARD_MAX_COV_DIFF:
                safeguard_errs.append(f"cov_err={m['cov_max_diff']:.4f} > {SAFEGUARD_MAX_COV_DIFF}")

            pair_ok = len(safeguard_errs) == 0
            compact_m = {
                "disp_mm": round(m["disp_mm"], 6),
                "target_disp_mm": round(m["target_disp_mm"], 6),
                "log_vol": round(m["log_vol"], 6),
                "rec_transport": round(m["rec_transport"], 6),
                "round_trip_mm": round(m["round_trip_mm"], 6),
                "min_j": round(m["min_j"], 5),
                "max_j": round(m["max_j"], 5),
                "max_abs_disp_mm": round(m["max_abs_disp_mm"], 4),
                "cov_max_diff": round(m["cov_max_diff"], 6),
            }
            record_case("per_pair_safeguards_and_exact_plans", cid, pair_ok, "; ".join(safeguard_errs), compact_m)

            regime_metrics[spec.name].append(m)
            all_metrics.append(m)

            if r_idx in (0, 3) and c_idx == 0:
                cached_cases_for_causality.append((case, {"f": f_out.copy(), "g": g_out.copy(), "plans": plans_out.copy(), "coverage": cov_out.copy()}))

    # ------------------------------------------------------------------
    # Causality (Zero Follow-up Leakage) & Determinism/Statelessness
    # ------------------------------------------------------------------
    for case, prev_out in cached_cases_for_causality:
        cid = case["case_id"]
        # 3a. Determinism / statelessness re-run after all cases
        try:
            out_rep = pipeline.evaluate(
                _readonly(case["pre"]),
                _readonly(case["post"]),
                _readonly(case["spacing"]),
                _readonly(case["parameters"]),
                _readonly(case["centre"]),
                _readonly(case["baseline"]),
                _readonly(case["follow"]),
                _readonly(case["brain"]),
                _readonly(case["scores"]),
            )
            det_plans = bool(np.array_equal(out_rep["plans"].astype(bool), prev_out["plans"].astype(bool)))
            det_f = float(np.max(np.abs(np.asarray(out_rep["f"], float) - np.asarray(prev_out["f"], float))))
            det_g = float(np.max(np.abs(np.asarray(out_rep["g"], float) - np.asarray(prev_out["g"], float))))
            det_ok = det_plans and det_f <= 1e-6 and det_g <= 1e-6
            record_case(
                "causality_determinism_statelessness",
                f"determinism_{cid}",
                det_ok,
                "" if det_ok else f"plans_eq={det_plans} max_df={det_f:.3e} max_dg={det_g:.3e}",
            )
        except Exception as exc:
            record_case("causality_determinism_statelessness", f"determinism_{cid}", False, f"exception: {exc}")

        # 3b. Zero follow-up leakage into target selection
        try:
            rng_c = np.random.default_rng(777)
            post_alt = np.clip(case["post"] * 0.7 + rng_c.uniform(0.0, 0.2, size=case["post"].shape).astype(np.float32), 0.0, 1.0)
            post_alt[:, case["post"][0] == 0] = 0.0
            follow_alt = np.roll(case["follow"], shift=3, axis=0)
            params_alt = case["parameters"].copy()
            params_alt[9:] += np.array([2.5, -2.0, 1.5])
            out_alt = pipeline.evaluate(
                _readonly(case["pre"]),
                _readonly(post_alt),
                _readonly(case["spacing"]),
                _readonly(params_alt),
                _readonly(case["centre"]),
                _readonly(case["baseline"]),
                _readonly(follow_alt),
                _readonly(case["brain"]),
                _readonly(case["scores"]),
            )
            causal_ok = bool(np.array_equal(out_alt["plans"].astype(bool), prev_out["plans"].astype(bool)))
            record_case(
                "causality_determinism_statelessness",
                f"no_followup_leak_{cid}",
                causal_ok,
                "" if causal_ok else "plans changed when follow-up inputs were modified",
            )
        except Exception as exc:
            record_case("causality_determinism_statelessness", f"no_followup_leak_{cid}", False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 4: Pooled Registration & Transport SLAs (over all pairs)
    # ------------------------------------------------------------------
    expected_total = len(REGIMES) * CASES_PER_REGIME
    if len(all_metrics) == expected_total:
        for key, limit in POOLED_LIMITS.items():
            val = float(np.mean([m[key] for m in all_metrics]))
            ok = val <= limit
            record_case(
                "pooled_registration_and_transport_slas",
                f"pooled_{key}",
                ok,
                f"mean={val:.6f}, limit={limit}",
                {"mean": val, "limit": limit, "headroom_pct": round(100.0 * (limit - val) / limit, 2)},
            )
    else:
        for key, limit in POOLED_LIMITS.items():
            record_case(
                "pooled_registration_and_transport_slas",
                f"pooled_{key}",
                False,
                f"incomplete pairs: {len(all_metrics)}/{expected_total}",
            )

    # ------------------------------------------------------------------
    # Family 5: Per-regime SLAs
    # ------------------------------------------------------------------
    for spec in REGIMES:
        fam = "regime_" + spec.name
        limits = dict(zip(AXES, CAPS[spec.name]))
        rm = regime_metrics[spec.name]
        if len(rm) != CASES_PER_REGIME:
            for key in limits:
                record_case(fam, f"{spec.name}_{key}", False, f"incomplete regime pairs: {len(rm)}/{CASES_PER_REGIME}")
            continue
        for key, limit in limits.items():
            val = float(np.mean([m[key] for m in rm]))
            ok = val <= limit
            record_case(
                fam,
                f"{spec.name}_{key}",
                ok,
                f"mean={val:.6f}, limit={limit}",
                {"mean": val, "limit": limit, "headroom_pct": round(100.0 * (limit - val) / limit, 2)},
            )

    # ------------------------------------------------------------------
    # Family 6: Resource & Runtime Budget Checks
    # ------------------------------------------------------------------
    elapsed = time.monotonic() - t0
    peak_mib = _peak_rss_mib()
    record_case(
        "resource_and_budget_checks",
        "peak_memory_le_3gib",
        peak_mib <= MEMORY_LIMIT_MIB,
        f"peak_rss={peak_mib:.1f} MiB <= {MEMORY_LIMIT_MIB:.1f} MiB",
        {"peak_rss_mib": round(peak_mib, 2), "limit_mib": MEMORY_LIMIT_MIB},
    )
    record_case(
        "resource_and_budget_checks",
        "runtime_le_600s",
        elapsed <= TIME_LIMIT_SEC,
        f"elapsed={elapsed:.2f}s <= {TIME_LIMIT_SEC:.1f}s",
        {"elapsed_sec": round(elapsed, 3), "limit_sec": TIME_LIMIT_SEC},
    )

    return _finalize(log_dir, cases_log, families, t0)


def _finalize(log_dir: Path, cases_log: list[dict], families: dict[str, dict], t0: float) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "reward": reward,
        "families": families,
        "cases": cases_log,
    }
    (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    # Concise summary to stdout
    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={results['elapsed_sec']}s")
    for fam_name, fstats in families.items():
        print(f"  [{fam_name}] {fstats['pass']}/{fstats['total']} passed (fail={fstats['fail']})")
    if failed > 0:
        print("FIRST FAILURES:")
        for c in [x for x in cases_log if not x["pass"]][:12]:
            print(f"  FAIL {c['family']}::{c['name']} -> {c['detail']}")
    return 0


if __name__ == "__main__":
    out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    try:
        sys.exit(run_verification(out_dir))
    except Exception:
        out_dir.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "name": "grader_crash", "pass": False, "detail": tb[-1200:]}],
        }
        (out_dir / "results.json").write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(tb, file=sys.stderr)
        sys.exit(0)
