"""Longitudinal target audit under coupled acquisition distortion."""
import hashlib
import inspect
import json
import os
import resource
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from b_metrics import (
    CEILINGS,
    TOL_COVERAGE_CONSISTENCY,
    TOL_REPLAY_FIELD_MM,
    evaluate_pair,
    reference_coverage_matrix,
    reference_plans,
)
from b_phantom_gen import (
    REGIME_NAMES,
    generate_case,
    make_evaluator_unit_cases,
    perturb_followup_case,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
MASTER_SEED = 1545331978
PAIRS_PER_REGIME = 40
MAX_RSS_MIB = 3072.0

IMMUTABLE_HASHES = {
    "pipeline.py": "19329b112fcb527835eb8ad9420c9aea3584795147fd47147df687d68cb7f749",
    "evaluation/metrics.py": "ca3aed164936847016e240a9e8d6021d35e17572e5a399a2c0e215261d0e711c",
    "evaluation/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "preprocessing/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

STARTER_MUTABLE_HASHES = {
    "preprocessing/norm_ss_coregistration.py": "86eed9d965cc64965a8dbec6e518f7a91de4433b4489e2b2eb5795f69ee77897",
    "evaluation/evaluate.py": "cee21a17ca958d9fd6e9e159b5027a0ab97de576fe40f723fdecf191fbf1ea55",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib() -> float:
    # Try /proc/self/status VmHWM first (exact Linux peak RSS in kB), fallback to ru_maxrss
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def set_readonly(arrays):
    if isinstance(arrays, dict):
        for v in arrays.values():
            if isinstance(v, np.ndarray):
                v.setflags(write=False)
    elif isinstance(arrays, (list, tuple)):
        for v in arrays:
            if isinstance(v, np.ndarray):
                v.setflags(write=False)


def write_outputs(results: dict, reward: float):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


def main() -> int:
    t_start = time.monotonic()
    cases_log = []
    families = {}
    runtime_violations = []

    def add_case(family: str, name: str, passed: bool, details: dict):
        cases_log.append({"family": family, "name": name, "passed": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    # -------------------------------------------------------------------------
    # Family 1: Static integrity, interface & anti-bypass setup
    # -------------------------------------------------------------------------
    integrity_errors = []
    for rel, expected_sha in IMMUTABLE_HASHES.items():
        p = WORKSPACE / rel
        if not p.exists():
            integrity_errors.append(f"missing immutable file: {rel}")
        else:
            actual = sha256_file(p)
            if actual != expected_sha:
                integrity_errors.append(f"modified immutable file: {rel} ({actual[:12]} != {expected_sha[:12]})")

    for rel, starter_sha in STARTER_MUTABLE_HASHES.items():
        p = WORKSPACE / rel
        if not p.exists():
            integrity_errors.append(f"missing required file: {rel}")
        else:
            actual = sha256_file(p)
            if actual == starter_sha:
                integrity_errors.append(f"unmodified starter file: {rel}")

    add_case(
        "integrity_and_antibypass",
        "file_hash_and_modification_check",
        len(integrity_errors) == 0,
        {"errors": integrity_errors},
    )

    # Import candidate modules from the original workspace.
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))

    # Guard against external processes or network access during candidate execution
    orig_popen = subprocess.Popen
    orig_system = os.system
    orig_connect = socket.socket.connect

    def _blocked_popen(*args, **kwargs):
        runtime_violations.append("forbidden subprocess.Popen call during evaluation")
        raise RuntimeError("External processes are forbidden during verification")

    def _blocked_system(*args, **kwargs):
        runtime_violations.append("forbidden os.system call during evaluation")
        raise RuntimeError("External processes are forbidden during verification")

    def _blocked_connect(*args, **kwargs):
        runtime_violations.append("forbidden socket.connect call during evaluation")
        raise RuntimeError("Network access is forbidden during verification")

    subprocess.Popen = _blocked_popen
    os.system = _blocked_system
    socket.socket.connect = _blocked_connect

    import_errors = []
    reg_mod = None
    eval_mod = None
    pipe_mod = None
    call_counts = {
        "affine_pre_to_post_mm": 0,
        "register_recurrence": 0,
        "create_standard_plan": 0,
        "topk_plan": 0,
        "evaluate_tumor_model": 0,
    }

    try:
        import preprocessing.norm_ss_coregistration as reg_mod
        import evaluation.evaluate as eval_mod

        fn_specs = [
            (reg_mod, "affine_pre_to_post_mm", "preprocessing.norm_ss_coregistration"),
            (reg_mod, "register_recurrence", "preprocessing.norm_ss_coregistration"),
            (eval_mod, "create_standard_plan", "evaluation.evaluate"),
            (eval_mod, "topk_plan", "evaluation.evaluate"),
            (eval_mod, "evaluate_tumor_model", "evaluation.evaluate"),
        ]
        for mod, fn_name, expected_mod in fn_specs:
            fn = getattr(mod, fn_name, None)
            if fn is None:
                import_errors.append(f"missing function {expected_mod}.{fn_name}")
            elif not inspect.isfunction(fn):
                import_errors.append(f"{expected_mod}.{fn_name} is not an ordinary Python function")
            elif getattr(fn, "__module__", None) != expected_mod:
                import_errors.append(
                    f"{expected_mod}.{fn_name} defined in wrong module {getattr(fn, '__module__', None)}"
                )

        if not import_errors:
            def _wrap(mod, fn_name):
                orig = getattr(mod, fn_name)
                def wrapped(*args, **kwargs):
                    call_counts[fn_name] += 1
                    if fn_name not in ("register_recurrence", "evaluate_tumor_model"):
                        return orig(*args, **kwargs)
                    required = (("affine_pre_to_post_mm",) if fn_name == "register_recurrence"
                                else ("create_standard_plan", "topk_plan"))
                    before = dict(call_counts)
                    result = orig(*args, **kwargs)
                    for op in required:
                        if call_counts[op] <= before[op]:
                            raise ValueError(f"{op} not invoked by {fn_name}")
                    return result
                wrapped.__name__ = orig.__name__
                wrapped.__module__ = orig.__module__
                setattr(mod, fn_name, wrapped)

            _wrap(reg_mod, "affine_pre_to_post_mm")
            _wrap(reg_mod, "register_recurrence")
            _wrap(eval_mod, "create_standard_plan")
            _wrap(eval_mod, "topk_plan")
            _wrap(eval_mod, "evaluate_tumor_model")

            # Import pipeline AFTER wrapping module globals so pipeline binds our wrappers
            import pipeline as pipe_mod
    except Exception as exc:
        import_errors.append(f"import failed: {exc}\n{traceback.format_exc(limit=4)}")

    add_case(
        "integrity_and_antibypass",
        "ordinary_python_functions_and_import",
        len(import_errors) == 0,
        {"errors": import_errors},
    )

    if pipe_mod is None or eval_mod is None or reg_mod is None:
        # Cannot continue execution; write fail report cleanly
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["passed"])
        results = {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families,
            "cases": cases_log,
            "summary": {"elapsed_sec": time.monotonic() - t_start, "peak_rss_mib": get_peak_rss_mib()},
        }
        write_outputs(results, 0.0)
        return 0

    def reset_counts():
        for k in call_counts:
            call_counts[k] = 0

    # -------------------------------------------------------------------------
    # Family 2: Direct evaluator unit tests
    # -------------------------------------------------------------------------
    for ucase in make_evaluator_unit_cases():
        name = ucase["name"]
        try:
            core = ucase["core"].copy()
            brain = ucase["brain"].copy()
            scores = ucase["scores"].copy()
            spacing = ucase["spacing"].copy()
            transported = [w.copy() for w in ucase["transported"]]
            set_readonly([core, brain, scores, spacing] + transported)

            reset_counts()
            plans_sub, cov_sub = eval_mod.evaluate_tumor_model(core, brain, scores, spacing, transported)
            counts_snap = dict(call_counts)

            errs = []
            if counts_snap["create_standard_plan"] < 1:
                errs.append("create_standard_plan not called via module global")
            if counts_snap["topk_plan"] < 1:
                errs.append("topk_plan not called via module global")
            if not isinstance(plans_sub, np.ndarray) or plans_sub.shape != (2,) + brain.shape or plans_sub.dtype.kind not in "fiub":
                errs.append(f"bad plans shape: {getattr(plans_sub, 'shape', type(plans_sub))}")
            if not isinstance(cov_sub, np.ndarray) or cov_sub.shape != (2, 2) or cov_sub.dtype.kind not in "fiu":
                errs.append(f"bad coverage shape: {getattr(cov_sub, 'shape', type(cov_sub))}")

            if not errs:
                if not np.all(np.isin(plans_sub, [0, 1, 0.0, 1.0, False, True])):
                    errs.append("plans not binary")
                if not np.all(np.isfinite(cov_sub)):
                    errs.append("coverage not finite")
                plans_ref = reference_plans(core, brain, scores, spacing)
                cov_ref = reference_coverage_matrix(plans_ref, transported)
                pb = plans_sub.astype(bool)
                if not np.array_equal(pb, plans_ref):
                    errs.append(
                        f"plans mismatch: p0_diff={int(np.sum(pb[0]!=plans_ref[0]))}, "
                        f"p1_diff={int(np.sum(pb[1]!=plans_ref[1]))}, "
                        f"k0={int(pb[0].sum())}, k1={int(pb[1].sum())}, k_ref={int(plans_ref[0].sum())}"
                    )
                cov_err = float(np.max(np.abs(np.asarray(cov_sub, dtype=np.float64) - cov_ref)))
                if cov_err > TOL_COVERAGE_CONSISTENCY:
                    errs.append(f"coverage err {cov_err:.3e} > {TOL_COVERAGE_CONSISTENCY}")

            add_case("evaluator_unit_tests", name, len(errs) == 0, {"errors": errs, "calls": counts_snap})
        except Exception as exc:
            add_case(
                "evaluator_unit_tests",
                name,
                False,
                {"errors": [f"exception: {exc}"], "trace": traceback.format_exc(limit=4)},
            )

    # -------------------------------------------------------------------------
    # Families 4-7: four cohorts of independent exams
    # -------------------------------------------------------------------------
    regime_metrics = {r: [] for r in REGIME_NAMES}
    all_metrics = []
    safeguard_failures = []
    call_hook_failures = []
    replay_candidates = []

    for r_idx, regime in enumerate(REGIME_NAMES):
        fam_name = f"regime_{regime.lower()}"
        for idx in range(PAIRS_PER_REGIME):
            case = generate_case(regime, idx, MASTER_SEED)
            cid = case["case_id"]
            if idx == 0:
                print("Cohort", regime, flush=True)
            inp = case["inputs"]
            tr = case["truth"]

            if idx == 0 and r_idx < 3:
                replay_candidates.append(case)

            try:
                set_readonly(inp)
                pristine = {k: v.copy() for k,v in inp.items()}
                reset_counts()
                out = pipe_mod.evaluate(
                    inp["pre"],
                    inp["post"],
                    inp["spacing"],
                    inp["parameters"],
                    inp["centre"],
                    inp["baseline"],
                    inp["follow"],
                    inp["brain"],
                    inp["scores"],
                )
                counts_snap = dict(call_counts)

                hook_errs = []
                for key, original in pristine.items():
                    if (inp[key].flags.writeable or original.dtype != inp[key].dtype
                            or not np.array_equal(original, inp[key])):
                        hook_errs.append(f"modified input {key}")
                if counts_snap["register_recurrence"] != 1:
                    hook_errs.append(f"register_recurrence calls={counts_snap['register_recurrence']} != 1")
                if counts_snap["affine_pre_to_post_mm"] < 1:
                    hook_errs.append("affine_pre_to_post_mm not called")
                if counts_snap["evaluate_tumor_model"] != 3:
                    hook_errs.append(f"evaluate_tumor_model calls={counts_snap['evaluate_tumor_model']} != 3")
                if counts_snap["create_standard_plan"] < 3:
                    hook_errs.append(f"create_standard_plan calls={counts_snap['create_standard_plan']} < 3")
                if counts_snap["topk_plan"] < 3:
                    hook_errs.append(f"topk_plan calls={counts_snap['topk_plan']} < 3")
                if hook_errs:
                    call_hook_failures.append({"case_id": cid, "errors": hook_errs})

                ev = evaluate_pair(
                    out,
                    tr["f_true"],
                    tr["g_true"],
                    tr["plans_true"],
                    inp["brain"],
                    tr["post0_pos"],
                    inp["follow"],
                    inp["spacing"],
                )
                if idx == 0 and r_idx < 3:
                    replay_candidates[-1]["first_out"] = {
                        "f": np.array(out["f"], dtype=np.float64, copy=True),
                        "g": np.array(out["g"], dtype=np.float64, copy=True),
                        "plans": np.array(out["plans"], dtype=bool, copy=True),
                    }

                pair_ok = ev["ok"] and len(hook_errs) == 0
                if not ev["ok"]:
                    safeguard_failures.append({"case_id": cid, "errors": ev["errors"]})
                if "metrics" in ev:
                    regime_metrics[regime].append(ev["metrics"])
                    all_metrics.append(ev["metrics"])

                add_case(
                    fam_name,
                    cid,
                    pair_ok,
                    {
                        "errors": ev["errors"] + hook_errs,
                        "metrics": ev.get("metrics"),
                        "safeguards": ev.get("safeguards"),
                    },
                )
            except Exception as exc:
                safeguard_failures.append({"case_id": cid, "errors": [f"exception: {exc}"]})
                add_case(
                    fam_name,
                    cid,
                    False,
                    {"errors": [f"exception: {exc}"], "trace": traceback.format_exc(limit=4)},
                )

    # -------------------------------------------------------------------------
    # Family 3: Determinism (replay) and Follow-up Perturbation Invariance
    # -------------------------------------------------------------------------
    for i, rc in enumerate(replay_candidates):
        cid = rc["case_id"]
        inp = rc["inputs"]
        # 3a. Exact replay
        try:
            set_readonly(inp)
            out2 = pipe_mod.evaluate(
                inp["pre"],
                inp["post"],
                inp["spacing"],
                inp["parameters"],
                inp["centre"],
                inp["baseline"],
                inp["follow"],
                inp["brain"],
                inp["scores"],
            )
            errs = []
            if "first_out" not in rc:
                errs.append("initial run failed")
            else:
                fo = rc["first_out"]
                p2 = np.asarray(out2["plans"], dtype=bool)
                if not np.array_equal(fo["plans"], p2):
                    errs.append("replayed plans differ")
                df = float(np.max(np.abs(np.asarray(out2["f"], dtype=np.float64) - fo["f"])))
                dg = float(np.max(np.abs(np.asarray(out2["g"], dtype=np.float64) - fo["g"])))
                if max(df, dg) > TOL_REPLAY_FIELD_MM:
                    errs.append(f"replay field diff max({df:.3e}, {dg:.3e}) > {TOL_REPLAY_FIELD_MM}")
            add_case("determinism_and_invariance", f"replay_{cid}", len(errs) == 0, {"errors": errs})
        except Exception as exc:
            add_case("determinism_and_invariance", f"replay_{cid}", False, {"errors": [f"exception: {exc}"]})

        # 3b. Perturbed follow-up intensities, labels, and affine translation -> unchanged plans
        try:
            pinp = perturb_followup_case(rc, seed=7700 + i)
            set_readonly(pinp)
            outp = pipe_mod.evaluate(
                pinp["pre"],
                pinp["post"],
                pinp["spacing"],
                pinp["parameters"],
                pinp["centre"],
                pinp["baseline"],
                pinp["follow"],
                pinp["brain"],
                pinp["scores"],
            )
            errs = []
            if "first_out" not in rc:
                errs.append("initial run failed")
            else:
                pp = np.asarray(outp["plans"], dtype=bool)
                if not np.array_equal(rc["first_out"]["plans"], pp):
                    errs.append("baseline plans changed under follow-up perturbation")
            add_case("determinism_and_invariance", f"invariance_{cid}", len(errs) == 0, {"errors": errs})
        except Exception as exc:
            add_case("determinism_and_invariance", f"invariance_{cid}", False, {"errors": [f"exception: {exc}"]})

    # Restore monkey-patched stdlib guards
    subprocess.Popen = orig_popen
    os.system = orig_system
    socket.socket.connect = orig_connect

    # -------------------------------------------------------------------------
    # Regime ceilings & Family 8: Pooled ceilings, safeguards & resource limits
    # -------------------------------------------------------------------------
    agg_table = {}
    for scope, mlist in [("Pooled", all_metrics)] + [(r, regime_metrics[r]) for r in REGIME_NAMES]:
        expected_n = 4 * PAIRS_PER_REGIME if scope == "Pooled" else PAIRS_PER_REGIME
        caps = CEILINGS[scope]
        scope_means = {}
        scope_headroom = {}
        for mkey, cap in caps.items():
            if len(mlist) == expected_n:
                val = float(np.mean([m[mkey] for m in mlist]))
                ok = bool(np.isfinite(val) and val <= cap)
                headroom_pct = float((cap - val) / cap * 100.0) if np.isfinite(val) else -999.0
            else:
                val = None
                ok = False
                headroom_pct = -999.0
            scope_means[mkey] = val
            scope_headroom[mkey] = headroom_pct
            fam = "pooled_and_safeguards" if scope == "Pooled" else f"regime_{scope.lower()}"
            add_case(
                fam,
                f"ceiling_{scope.lower()}_{mkey}",
                ok,
                {
                    "value": val,
                    "ceiling": cap,
                    "headroom_pct": round(headroom_pct, 2) if val is not None else None,
                    "n_pairs": len(mlist),
                    "expected_pairs": expected_n,
                },
            )
        agg_table[scope] = {"means": scope_means, "ceilings": caps, "headroom_pct": scope_headroom}

    add_case(
        "integrity_and_antibypass",
        "module_global_call_observation",
        len(call_hook_failures) == 0,
        {"n_failed": len(call_hook_failures), "sample": call_hook_failures[:5]},
    )
    add_case(
        "integrity_and_antibypass",
        "no_external_process_or_network",
        len(runtime_violations) == 0,
        {"violations": runtime_violations},
    )

    peak_rss_mib = get_peak_rss_mib()
    elapsed_sec = time.monotonic() - t_start
    add_case(
        "pooled_and_safeguards",
        "peak_rss_budget",
        peak_rss_mib <= MAX_RSS_MIB,
        {"peak_rss_mib": round(peak_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
    )
    add_case(
        "pooled_and_safeguards",
        "all_pairs_safeguards_summary",
        len(safeguard_failures) == 0 and len(all_metrics) == 4 * PAIRS_PER_REGIME,
        {"n_safeguard_failures": len(safeguard_failures), "sample": safeguard_failures[:5]},
    )

    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "aggregates": agg_table,
        "summary": {
            "reward": reward,
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "n_graded_pairs": len(all_metrics),
        },
        "cases": cases_log,
    }
    write_outputs(results, reward)
    print(
        f"VERIFIER DONE: reward={reward:.1f} pass={n_pass}/{total} fail={n_fail} "
        f"elapsed={elapsed_sec:.2f}s peak_rss={peak_rss_mib:.1f}MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
