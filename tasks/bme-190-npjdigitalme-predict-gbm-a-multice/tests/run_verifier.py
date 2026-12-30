"""Main blind independent verifier for longitudinal brain MRI and target coverage.

Executes 8 hidden test families strictly derived from CONTRACT.md:
  F1_integrity_and_contract
  F2_direct_evaluator_unit
  F3_regime_motion (40 pairs)
  F4_regime_distortion (40 pairs)
  F5_regime_resection (40 pairs)
  F6_regime_compound (40 pairs)
  F7_pooled_cohort_and_safeguards
  F8_determinism_and_causal_invariance
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Ensure /tests is importable and /workspace is on sys.path
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE = Path("/workspace")
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE))

from metrics_verifier import CEILINGS, ref_coverage, ref_plans, score_pair
from phantom_gen import REGIMES, generate_case

PRESERVED_SHA256 = {
    "pipeline.py": "19329b112fcb527835eb8ad9420c9aea3584795147fd47147df687d68cb7f749",
    "evaluation/metrics.py": "ca3aed164936847016e240a9e8d6021d35e17572e5a399a2c0e215261d0e711c",
    "preprocessing/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "evaluation/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

STARTER_SHA256 = {
    "preprocessing/norm_ss_coregistration.py": "86eed9d965cc64965a8dbec6e518f7a91de4433b4489e2b2eb5795f69ee77897",
    "evaluation/evaluate.py": "cee21a17ca958d9fd6e9e159b5027a0ab97de576fe40f723fdecf191fbf1ea55",
}

PAIRS_PER_REGIME = 40
MAX_RSS_MIB = 3072.0
WALL_BUDGET_SEC = 585.0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def array_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def peak_rss_mib() -> float:
    # Prefer VmHWM from /proc/self/status; fallback to ru_maxrss (KiB on Linux)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def make_readonly(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.setflags(write=False)


def run_all() -> dict:
    t_start = time.monotonic()
    cases_log = []
    families = {}

    def record(name: str, family: str, passed: bool, details: dict | None = None):
        cases_log.append(
            {
                "name": name,
                "family": family,
                "passed": bool(passed),
                "details": details or {},
            }
        )

    # =========================================================================
    # F1: File integrity, required edits, function types, and call hooks
    # =========================================================================
    f1_errors = []
    for rel, expected in PRESERVED_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            f1_errors.append(f"missing_preserved:{rel}")
        else:
            got = file_sha256(p)
            if got != expected:
                f1_errors.append(f"modified_preserved:{rel}")

    for rel, starter_hash in STARTER_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            f1_errors.append(f"missing_editable:{rel}")
        else:
            got = file_sha256(p)
            if got == starter_hash:
                f1_errors.append(f"unmodified_editable:{rel}")

    # Import candidate modules
    pipeline_mod = None
    reg_mod = None
    eval_mod = None
    try:
        import evaluation.evaluate as eval_mod
        import pipeline as pipeline_mod
        import preprocessing.norm_ss_coregistration as reg_mod
    except Exception as exc:
        f1_errors.append(f"import_failed:{type(exc).__name__}:{exc}")

    if reg_mod is not None and eval_mod is not None:
        checks = [
            (reg_mod, "register_recurrence", "preprocessing.norm_ss_coregistration"),
            (reg_mod, "affine_pre_to_post_mm", "preprocessing.norm_ss_coregistration"),
            (eval_mod, "evaluate_tumor_model", "evaluation.evaluate"),
            (eval_mod, "create_standard_plan", "evaluation.evaluate"),
            (eval_mod, "topk_plan", "evaluation.evaluate"),
        ]
        for mod, fn_name, mod_name in checks:
            fn = getattr(mod, fn_name, None)
            if not inspect.isfunction(fn):
                f1_errors.append(f"not_python_function:{mod_name}.{fn_name}")
            elif getattr(fn, "__module__", None) != mod_name:
                f1_errors.append(f"wrong_module:{mod_name}.{fn_name}:{getattr(fn, '__module__', None)}")

    record("F1_files_and_symbols", "F1_integrity_and_contract", len(f1_errors) == 0, {"errors": f1_errors})
    families["F1_integrity_and_contract"] = {"passed": len(f1_errors) == 0, "errors": f1_errors}

    if pipeline_mod is None or reg_mod is None or eval_mod is None:
        return finalize_report(families, cases_log, t_start)

    # Guard against external processes during evaluation calls
    subproc_violations = []

    def _blocked_proc(*args, **kwargs):
        subproc_violations.append(str(args[:1]))
        raise RuntimeError("External processes are forbidden during verification")

    subprocess.Popen = _blocked_proc
    os.system = _blocked_proc
    os.popen = _blocked_proc

    # Wrap module globals to observe required function calls on every case
    call_counts = {
        "register_recurrence": 0,
        "affine_pre_to_post_mm": 0,
        "evaluate_tumor_model": 0,
        "create_standard_plan": 0,
        "topk_plan": 0,
    }

    orig_affine = reg_mod.affine_pre_to_post_mm
    orig_reg = reg_mod.register_recurrence
    orig_std = eval_mod.create_standard_plan
    orig_topk = eval_mod.topk_plan
    orig_eval = eval_mod.evaluate_tumor_model

    def wrapped_affine(*a, **kw):
        call_counts["affine_pre_to_post_mm"] += 1
        return orig_affine(*a, **kw)

    def wrapped_reg(*a, **kw):
        call_counts["register_recurrence"] += 1
        return orig_reg(*a, **kw)

    def wrapped_std(*a, **kw):
        call_counts["create_standard_plan"] += 1
        return orig_std(*a, **kw)

    def wrapped_topk(*a, **kw):
        call_counts["topk_plan"] += 1
        return orig_topk(*a, **kw)

    def wrapped_eval(*a, **kw):
        call_counts["evaluate_tumor_model"] += 1
        return orig_eval(*a, **kw)

    reg_mod.affine_pre_to_post_mm = wrapped_affine
    reg_mod.register_recurrence = wrapped_reg
    pipeline_mod.register_recurrence = wrapped_reg
    eval_mod.create_standard_plan = wrapped_std
    eval_mod.topk_plan = wrapped_topk
    eval_mod.evaluate_tumor_model = wrapped_eval
    pipeline_mod.evaluate_tumor_model = wrapped_eval

    def reset_counts():
        for k in call_counts:
            call_counts[k] = 0

    # =========================================================================
    # F2: Direct evaluator unit tests (physical margin, ties, sparse, empty)
    # =========================================================================
    f2_errors = []

    def run_direct_eval_case(name, core, brain, scores, spacing, transported):
        core_c = np.array(core, dtype=bool, copy=True)
        brain_c = np.array(brain, dtype=bool, copy=True)
        scores_c = np.array(scores, dtype=np.float32, copy=True)
        spacing_c = np.array(spacing, dtype=np.float64, copy=True)
        trans_c = [np.array(w, dtype=np.float64, copy=True) for w in transported]
        make_readonly(core_c, brain_c, scores_c, spacing_c, *trans_c)
        digests_before = [array_digest(x) for x in (core_c, brain_c, scores_c, spacing_c, *trans_c)]

        reset_counts()
        try:
            plans, cov = eval_mod.evaluate_tumor_model(core_c, brain_c, scores_c, spacing_c, trans_c)
        except Exception as exc:
            err = f"{name}:exception:{type(exc).__name__}:{exc}"
            f2_errors.append(err)
            record(f"F2_{name}", "F2_direct_evaluator_unit", False, {"error": err})
            return

        digests_after = [array_digest(x) for x in (core_c, brain_c, scores_c, spacing_c, *trans_c)]
        errs = []
        if digests_before != digests_after:
            errs.append("mutated_inputs")
        if call_counts["create_standard_plan"] < 1 or call_counts["topk_plan"] < 1:
            errs.append(f"missing_helper_calls:{call_counts}")
        if not isinstance(plans, np.ndarray) or not isinstance(cov, np.ndarray):
            errs.append("non_ndarray_output")
        else:
            if plans.shape != (2,) + brain_c.shape or cov.shape != (2, 2):
                errs.append(f"bad_shape:{plans.shape},{cov.shape}")
            elif not np.all(np.isin(plans, [0, 1, False, True])):
                errs.append("plans_not_binary")
            else:
                p_ref = ref_plans(core_c, brain_c, scores_c, spacing_c)
                if not np.array_equal(plans.astype(bool), p_ref):
                    errs.append(
                        f"plans_mismatch:p0_diff={int((plans[0].astype(bool)!=p_ref[0]).sum())},"
                        f"p1_diff={int((plans[1].astype(bool)!=p_ref[1]).sum())}"
                    )
                cov_ref = np.array(
                    [[ref_coverage(p_ref[p], trans_c[c]) for c in range(2)] for p in range(2)]
                )
                if not np.all(np.isfinite(cov)) or float(np.max(np.abs(cov - cov_ref))) > 1e-7:
                    errs.append(f"cov_mismatch:{cov.tolist()}_vs_{cov_ref.tolist()}")
        if errs:
            f2_errors.extend([f"{name}:{e}" for e in errs])
        record(f"F2_{name}", "F2_direct_evaluator_unit", len(errs) == 0, {"errors": errs})

    # Case 2a: Strongly anisotropic physical 15 mm margin + unclipped mass weights (>1)
    S_u = (13, 11, 9)
    sp_u = np.array([2.3, 4.7, 6.2], dtype=np.float64)
    brain_u = np.ones(S_u, dtype=bool)
    brain_u[0, :, :] = False
    brain_u[:, -1, :] = False
    core_u = np.zeros(S_u, dtype=bool)
    core_u[6, 5, 4] = True
    rng_u = np.random.default_rng(101)
    scores_u = np.where(brain_u, rng_u.uniform(0.05, 0.9, size=S_u), 0.0).astype(np.float32)
    scores_u[core_u] = 1.0
    w0_u = rng_u.uniform(0.0, 0.8, size=S_u)
    w1_u = rng_u.uniform(0.0, 2.7, size=S_u)  # unclipped M > 1
    run_direct_eval_case("anisotropic_margin_and_mass", core_u, brain_u, scores_u, sp_u, [w0_u, w1_u])

    # Case 2b: Exact score ties -> larger C-order flat index wins
    S_t = (9, 9, 9)
    sp_t = np.array([4.1, 4.1, 4.1], dtype=np.float64)
    brain_t = np.ones(S_t, dtype=bool)
    core_t = np.zeros(S_t, dtype=bool)
    core_t[4, 4, 4] = True
    scores_t = np.full(S_t, 0.5, dtype=np.float32)  # massive ties!
    scores_t[core_t] = 1.0
    w_zero = np.zeros(S_t, dtype=np.float64)
    run_direct_eval_case("exact_score_ties_and_empty_recurrence", core_t, brain_t, scores_t, sp_t, [w_zero, w_zero])

    # Case 2c: Sparse scores (< K positive in-brain voxels) -> anisotropic float32(1-d/D) fallback + off-brain D
    S_s = (11, 13, 10)
    sp_s = np.array([3.3, 5.1, 4.4], dtype=np.float64)
    brain_s = np.zeros(S_s, dtype=bool)
    brain_s[2:9, 2:10, 2:8] = True  # off-brain corners make grid D > brain D!
    core_s = np.zeros(S_s, dtype=bool)
    core_s[5, 5, 5] = True
    scores_s = np.zeros(S_s, dtype=np.float32)
    scores_s[core_s] = 1.0
    scores_s[5, 6, 5] = 0.6  # only 2 positive voxels << K
    scores_s[0, 0, 0] = 0.9  # off-brain score must be ignored (Wait: contract says zero off brain, keep 0)
    scores_s[~brain_s] = 0.0
    w0_s = np.zeros(S_s, dtype=np.float64)
    w0_s[5, 5, 5] = 0.7
    w0_s[5, 7, 5] = 1.4
    w1_s = np.zeros(S_s, dtype=np.float64)  # one column empty, one nonempty
    run_direct_eval_case("sparse_fallback_anisotropic_and_ties", core_s, brain_s, scores_s, sp_s, [w0_s, w1_s])

    # Case 2d: Fully positive grid (no fallback, K < n_cand)
    S_p = (8, 8, 8)
    sp_p = np.array([5.2, 5.2, 5.2], dtype=np.float64)
    brain_p = np.ones(S_p, dtype=bool)
    core_p = np.zeros(S_p, dtype=bool)
    core_p[3, 3, 3] = True
    scores_p = np.full(S_p, 0.25, dtype=np.float32)
    scores_p[core_p] = 1.0
    w_p = np.ones(S_p, dtype=np.float64) * 0.3
    run_direct_eval_case("fully_positive_grid", core_p, brain_p, scores_p, sp_p, [w_p, w_p])

    families["F2_direct_evaluator_unit"] = {
        "passed": len(f2_errors) == 0,
        "errors": f2_errors,
    }

    # =========================================================================
    # F3..F6: 4 Regimes x 40 independent pairs = 160 graded pairs (interleaved)
    # =========================================================================
    # Interleave order deterministically so regime identity is private
    schedule = [(reg, idx) for idx in range(PAIRS_PER_REGIME) for reg in REGIMES]
    order_rng = np.random.default_rng(987654321)
    perm = order_rng.permutation(len(schedule))
    schedule = [schedule[i] for i in perm]

    regime_results = {reg: [] for reg in REGIMES}
    saved_for_replay = {}  # one case per regime
    hook_errors = []
    mut_errors = []
    budget_exceeded = False

    for step_num, (reg, idx) in enumerate(schedule):
        if time.monotonic() - t_start > WALL_BUDGET_SEC:
            budget_exceeded = True
            break

        case = generate_case(reg, idx)
        # Keep first seen pair of each regime for replay & invariance tests (F8)
        if reg not in saved_for_replay:
            saved_for_replay[reg] = {"case": case}

        # Prepare read-only inputs
        pre_in = case["pre"].copy()
        post_in = case["post"].copy()
        sp_in = case["spacing"].copy()
        par_in = case["parameters"].copy()
        cen_in = case["centre"].copy()
        base_in = case["baseline"].copy()
        fol_in = case["follow"].copy()
        br_in = case["brain"].copy()
        sc_in = case["scores"].copy()
        inputs = (pre_in, post_in, sp_in, par_in, cen_in, base_in, fol_in, br_in, sc_in)
        make_readonly(*inputs)
        digests_before = [array_digest(x) for x in inputs]

        reset_counts()
        try:
            out = pipeline_mod.evaluate(*inputs)
        except Exception as exc:
            res = {"ok": False, "failures": [f"exception:{type(exc).__name__}:{exc}"]}
            regime_results[reg].append(res)
            continue

        digests_after = [array_digest(x) for x in inputs]
        if digests_before != digests_after:
            mut_errors.append(f"{reg}#{idx}")

        # Verify mandatory hook counts on every single call
        if (
            call_counts["register_recurrence"] != 1
            or call_counts["affine_pre_to_post_mm"] < 1
            or call_counts["evaluate_tumor_model"] != 3
            or call_counts["create_standard_plan"] < 3
            or call_counts["topk_plan"] < 3
        ):
            hook_errors.append(f"{reg}#{idx}:{dict(call_counts)}")

        res = score_pair(out, case)
        if reg in saved_for_replay and "out" not in saved_for_replay[reg]:
            saved_for_replay[reg]["out"] = {
                "f": np.array(out["f"], dtype=np.float64, copy=True),
                "g": np.array(out["g"], dtype=np.float64, copy=True),
                "plans": np.array(out["plans"], dtype=bool, copy=True),
            }
        regime_results[reg].append(res)

    if hook_errors:
        families["F1_integrity_and_contract"]["passed"] = False
        families["F1_integrity_and_contract"]["hook_errors"] = hook_errors[:10]
        record("F1_runtime_call_hooks", "F1_integrity_and_contract", False, {"count": len(hook_errors), "sample": hook_errors[:5]})
    else:
        record("F1_runtime_call_hooks", "F1_integrity_and_contract", True, {"verified_calls": sum(len(v) for v in regime_results.values())})

    if mut_errors or subproc_violations:
        families["F1_integrity_and_contract"]["passed"] = False
        record("F1_immutability_and_no_subproc", "F1_integrity_and_contract", False, {"mut": mut_errors[:5], "subproc": subproc_violations[:5]})
    else:
        record("F1_immutability_and_no_subproc", "F1_integrity_and_contract", True, {})

    # Aggregate each regime (F3..F6)
    regime_fam_map = {
        "Motion": "F3_regime_motion",
        "Distortion": "F4_regime_distortion",
        "Resection": "F5_regime_resection",
        "Compound": "F6_regime_compound",
    }
    all_pair_results = []
    metric_keys = ("displacement", "target_displacement", "log_volume_change", "shape_strain", "two_way_transport")

    for reg in REGIMES:
        fam = regime_fam_map[reg]
        rlist = regime_results[reg]
        all_pair_results.extend(rlist)
        n_done = len(rlist)
        n_safe_pass = sum(1 for r in rlist if r["ok"])
        valid_metrics = [r["metrics"] for r in rlist if "metrics" in r]

        means = {}
        ceiling_checks = {}
        all_ceil_ok = (n_done == PAIRS_PER_REGIME) and (len(valid_metrics) == PAIRS_PER_REGIME)
        for mk in metric_keys:
            if len(valid_metrics) == PAIRS_PER_REGIME:
                val = float(np.mean([m[mk] for m in valid_metrics]))
                ceil = CEILINGS[reg][mk]
                ok = val <= ceil
                means[mk] = val
                ceiling_checks[mk] = {"mean": val, "ceiling": ceil, "passed": ok, "headroom_pct": 100.0 * (ceil - val) / ceil}
                if not ok:
                    all_ceil_ok = False
            else:
                means[mk] = None
                ceiling_checks[mk] = {"mean": None, "ceiling": CEILINGS[reg][mk], "passed": False}
                all_ceil_ok = False

        safe_fail_samples = [r["failures"] for r in rlist if not r["ok"]][:5]
        fam_passed = (n_done == PAIRS_PER_REGIME) and (n_safe_pass == PAIRS_PER_REGIME) and all_ceil_ok
        families[fam] = {
            "passed": fam_passed,
            "n_pairs": n_done,
            "n_safeguards_passed": n_safe_pass,
            "ceilings": ceiling_checks,
            "safeguard_failure_samples": safe_fail_samples,
        }
        record(
            f"{fam}_safeguards",
            fam,
            n_done == PAIRS_PER_REGIME and n_safe_pass == PAIRS_PER_REGIME,
            {"n_done": n_done, "n_safe_pass": n_safe_pass, "samples": safe_fail_samples},
        )
        for mk in metric_keys:
            c = ceiling_checks[mk]
            record(f"{fam}_{mk}", fam, c["passed"], c)

    # =========================================================================
    # F7: Pooled cohort ceilings, global safeguards, and resource budgets
    # =========================================================================
    total_expected = PAIRS_PER_REGIME * len(REGIMES)
    n_total_done = len(all_pair_results)
    n_total_safe = sum(1 for r in all_pair_results if r["ok"])
    all_valid_metrics = [r["metrics"] for r in all_pair_results if "metrics" in r]

    pooled_checks = {}
    pooled_ok = (n_total_done == total_expected) and (n_total_safe == total_expected) and (len(all_valid_metrics) == total_expected)
    for mk in metric_keys:
        if len(all_valid_metrics) == total_expected:
            val = float(np.mean([m[mk] for m in all_valid_metrics]))
            ceil = CEILINGS["Pooled"][mk]
            ok = val <= ceil
            pooled_checks[mk] = {"mean": val, "ceiling": ceil, "passed": ok, "headroom_pct": 100.0 * (ceil - val) / ceil}
            if not ok:
                pooled_ok = False
        else:
            pooled_checks[mk] = {"mean": None, "ceiling": CEILINGS["Pooled"][mk], "passed": False}
            pooled_ok = False

    # =========================================================================
    # F8: Replay determinism & causal invariance under follow-up perturbations
    # =========================================================================
    f8_errors = []
    if not budget_exceeded and len(saved_for_replay) == len(REGIMES):
        pert_rng = np.random.default_rng(2026999)
        for reg in REGIMES:
            item = saved_for_replay[reg]
            if "out" not in item:
                f8_errors.append(f"replay_missing_baseline:{reg}")
                continue
            case = item["case"]
            ref_out = item["out"]

            # 8a: Exact replay
            inputs = (
                case["pre"].copy(),
                case["post"].copy(),
                case["spacing"].copy(),
                case["parameters"].copy(),
                case["centre"].copy(),
                case["baseline"].copy(),
                case["follow"].copy(),
                case["brain"].copy(),
                case["scores"].copy(),
            )
            make_readonly(*inputs)
            try:
                out_rep = pipeline_mod.evaluate(*inputs)
                p_same = np.array_equal(np.asarray(out_rep["plans"], dtype=bool), ref_out["plans"])
                f_diff = float(np.max(np.abs(np.asarray(out_rep["f"], dtype=np.float64) - ref_out["f"])))
                g_diff = float(np.max(np.abs(np.asarray(out_rep["g"], dtype=np.float64) - ref_out["g"])))
                rep_ok = p_same and f_diff <= 1e-6 and g_diff <= 1e-6
                if not rep_ok:
                    f8_errors.append(f"replay_nondeterministic:{reg}:p={p_same},df={f_diff:.3e},dg={g_diff:.3e}")
                record(
                    f"F8_replay_{reg}",
                    "F8_determinism_and_causal_invariance",
                    rep_ok,
                    {"plans_identical": p_same, "max_df": f_diff, "max_dg": g_diff},
                )
            except Exception as exc:
                f8_errors.append(f"replay_exception:{reg}:{exc}")
                record(f"F8_replay_{reg}", "F8_determinism_and_causal_invariance", False, {"error": str(exc)})

            # 8b: Perturbed follow-up intensities, labels, and affine translation -> plans MUST stay identical
            post_pert = case["post"].copy()
            sup = post_pert[0] > 0
            post_pert[0] = np.where(sup, np.clip(post_pert[0] * 0.72 + 0.15, 0.001, 1.0), 0.0).astype(np.float32)
            post_pert[1] = np.where(sup, np.clip(1.0 - post_pert[1], 0.0, 1.0), 0.0).astype(np.float32)
            fol_pert = case["follow"].copy()
            fol_pert[sup & (pert_rng.random(fol_pert.shape) < 0.08)] = 3
            par_pert = case["parameters"].copy()
            par_pert[9:] += np.array([2.5, -1.8, 2.2], dtype=np.float64)
            inputs_p = (
                case["pre"].copy(),
                post_pert,
                case["spacing"].copy(),
                par_pert,
                case["centre"].copy(),
                case["baseline"].copy(),
                fol_pert,
                case["brain"].copy(),
                case["scores"].copy(),
            )
            make_readonly(*inputs_p)
            try:
                out_pert = pipeline_mod.evaluate(*inputs_p)
                p_inv = np.array_equal(np.asarray(out_pert["plans"], dtype=bool), ref_out["plans"])
                if not p_inv:
                    f8_errors.append(f"plan_leaked_followup:{reg}")
                record(
                    f"F8_causal_invariance_{reg}",
                    "F8_determinism_and_causal_invariance",
                    p_inv,
                    {"plans_identical": p_inv},
                )
            except Exception as exc:
                f8_errors.append(f"perturb_exception:{reg}:{exc}")
                record(f"F8_causal_invariance_{reg}", "F8_determinism_and_causal_invariance", False, {"error": str(exc)})
    else:
        f8_errors.append("skipped_due_to_budget_or_prior_failure")
        record("F8_skipped", "F8_determinism_and_causal_invariance", False, {"budget_exceeded": budget_exceeded})

    families["F8_determinism_and_causal_invariance"] = {
        "passed": len(f8_errors) == 0,
        "errors": f8_errors,
    }

    # Finalize F7 resource & pooled checks
    wall_sec = time.monotonic() - t_start
    rss_mib = peak_rss_mib()
    res_ok = (not budget_exceeded) and (wall_sec <= WALL_BUDGET_SEC) and (rss_mib <= MAX_RSS_MIB)
    f7_passed = pooled_ok and res_ok

    families["F7_pooled_cohort_and_safeguards"] = {
        "passed": f7_passed,
        "n_pairs": n_total_done,
        "n_safeguards_passed": n_total_safe,
        "ceilings": pooled_checks,
        "wall_sec": wall_sec,
        "peak_rss_mib": rss_mib,
        "resource_ok": res_ok,
    }
    for mk in metric_keys:
        c = pooled_checks[mk]
        record(f"F7_pooled_{mk}", "F7_pooled_cohort_and_safeguards", c["passed"], c)
    record(
        "F7_resource_budget",
        "F7_pooled_cohort_and_safeguards",
        res_ok,
        {"wall_sec": wall_sec, "peak_rss_mib": rss_mib, "max_rss_mib": MAX_RSS_MIB, "budget_sec": WALL_BUDGET_SEC},
    )

    return finalize_report(families, cases_log, t_start)


def finalize_report(families: dict, cases_log: list, t_start: float) -> dict:
    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    all_fams_ok = len(families) == 8 and all(f.get("passed", False) for f in families.values())
    reward = 1.0 if (all_fams_ok and n_fail == 0 and total > 0) else 0.0
    return {
        "reward": reward,
        "wall_sec": time.monotonic() - t_start,
        "peak_rss_mib": peak_rss_mib(),
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases_log,
    }


def main() -> None:
    results_path = Path(sys.argv[1])
    reward_path = Path(sys.argv[2])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        report = run_all()
    except Exception as exc:
        report = {
            "reward": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"fatal": {"passed": False, "error": str(exc)}},
            "cases": [{"name": "fatal", "family": "fatal", "passed": False, "details": {"error": str(exc)}}],
        }

    with results_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with reward_path.open("w", encoding="utf-8") as fh:
        fh.write(f"{report['reward']:.1f}\n")


if __name__ == "__main__":
    main()
