"""Independent blind hidden verifier for three-plane cardiac MR reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure /tests and /workspace are importable
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.environ.get("BME_WORKSPACE", "/workspace"))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

from metrics import (
    ASSOCIATION_RADIUS_PX,
    POOLED_LIMITS,
    REGIME_LIMITS,
    check_geometry_and_conservation,
    compute_study_metrics,
)
from physics_gen import (
    REGIME_NAMES,
    STUDIES_PER_REGIME,
    Study,
    generate_boundary_studies,
    generate_regime_studies,
    generate_study,
)

EXPECTED_IMMUTABLE_SHA256 = {
    "cine.py": "d7748552b37e8af6bc229261ea504cb09bf9e369915f500a41233482f1f9f927",
    "cardiac.json": "93b2031a5fbcf52d230dd884c766be60dd149582ad816acc2452dc195a3678ac",
    "CONTRACT.md": "f9c6c6d03169d8703e11e63b7ea6fa419813a441f33ef9548fffcf2d3f2b9ceb",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "NOTICE": "873cc842b5fc42ac1f0c7dc8c4e1758545e11459060032c3bad8c8d2d42ca76a",
    "smoke.py": "ceb151ff02a1a6e537acb09b06b8a75625befa00c35ff844ba801818bd7c3e1c",
}
COMPONENT_MARKER = "# === CINE EXTENSION ==="
EXPECTED_COMPONENT_PREFIX_SHA256 = "a15fa24163a552e042e9ae6d8501c963e291aebd44da195fb99e69b6b329ba9c"
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _make_readonly_inputs(study: Study) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img = study.image.copy()
    lbl = study.labels.copy()
    conf = study.confidence.copy()
    mix = study.mixing.copy()
    dep = study.depth.copy()
    for arr in (img, lbl, conf, mix, dep):
        arr.setflags(write=False)
    return img, lbl, conf, mix, dep


def _inputs_digest(arrays: Tuple[np.ndarray, ...]) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(arr.tobytes())
    return h.hexdigest()


def _check_association(pred_centers: np.ndarray, study: Study) -> Tuple[bool, str]:
    F = len(study.image)
    if not (isinstance(pred_centers, np.ndarray) and pred_centers.shape == (F, 2) and np.all(np.isfinite(pred_centers))):
        return False, f"invalid centers shape/finiteness: {getattr(pred_centers, 'shape', None)}"
    dists_true = np.hypot(
        pred_centers[:, 0] - study.true_centers[:, 0],
        pred_centers[:, 1] - study.true_centers[:, 1],
    )
    max_dist_true = float(np.max(dists_true))
    err_target = float(np.max(np.abs(pred_centers - study.target_centers)))
    if err_target > 1e-6 or max_dist_true > ASSOCIATION_RADIUS_PX:
        bad = int(np.sum((np.max(np.abs(pred_centers - study.target_centers), axis=1) > 1e-6) | (dists_true > ASSOCIATION_RADIUS_PX)))
        return False, f"association mismatch on {bad}/{F} frames (max_err_target={err_target:.4f}, max_dist_true={max_dist_true:.4f})"
    return True, ""


def run_integrity_checks() -> Tuple[bool, List[Dict[str, Any]], Any, Any]:
    cases: List[Dict[str, Any]] = []
    all_ok = True

    # 1. Immutable supplied files
    for fname, expected in EXPECTED_IMMUTABLE_SHA256.items():
        fpath = WORKSPACE_DIR / fname
        if not fpath.is_file():
            cases.append({"id": f"integrity_file_{fname}", "family": "integrity_antibypass", "passed": False, "detail": "missing file"})
            all_ok = False
        else:
            actual = _sha256_file(fpath)
            ok = actual == expected
            cases.append({"id": f"integrity_file_{fname}", "family": "integrity_antibypass", "passed": ok, "detail": "" if ok else f"sha256 mismatch: {actual}"})
            all_ok = all_ok and ok

    # 2. component.py prefix up through marker
    comp_path = WORKSPACE_DIR / "component.py"
    if not comp_path.is_file():
        cases.append({"id": "integrity_component_prefix", "family": "integrity_antibypass", "passed": False, "detail": "missing component.py"})
        return False, cases, None, None

    comp_text = comp_path.read_text(encoding="utf-8")
    if COMPONENT_MARKER not in comp_text:
        cases.append({"id": "integrity_component_prefix", "family": "integrity_antibypass", "passed": False, "detail": "missing marker"})
        return False, cases, None, None

    idx = comp_text.index(COMPONENT_MARKER) + len(COMPONENT_MARKER)
    prefix_sha = _sha256_bytes(comp_text[:idx].encode("utf-8"))
    ok_prefix = prefix_sha == EXPECTED_COMPONENT_PREFIX_SHA256
    cases.append({
        "id": "integrity_component_prefix",
        "family": "integrity_antibypass",
        "passed": ok_prefix,
        "detail": "" if ok_prefix else f"prefix modified (sha256={prefix_sha})",
    })
    all_ok = all_ok and ok_prefix

    # 3. Forbidden tamper / hidden-path check in extension section
    ext_code = comp_text[idx:]
    forbidden_hits = [tok for tok in ("/tests", "/logs/verifier", "physics_gen", "evaluate.py") if tok in ext_code]
    ok_clean = len(forbidden_hits) == 0
    cases.append({
        "id": "integrity_no_hidden_access",
        "family": "integrity_antibypass",
        "passed": ok_clean,
        "detail": "" if ok_clean else f"forbidden tokens in extension: {forbidden_hits}",
    })
    all_ok = all_ok and ok_clean

    # 4. Import cine and component and verify runtime call graph through upstream ComponentRefiner
    try:
        import cine
        import component
    except Exception as exc:
        cases.append({"id": "integrity_import", "family": "integrity_antibypass", "passed": False, "detail": f"import failed: {exc}"})
        return False, cases, None, None

    cases.append({"id": "integrity_import", "family": "integrity_antibypass", "passed": True, "detail": ""})

    # Runtime anti-bypass call spy on a small valid study
    spy_study = generate_study(880001, "spy_study", REGIME_NAMES[0], override=dict(H=88, W=88, T=10, n_mimics=1))
    call_log: List[str] = []
    orig_refine = component.ComponentRefiner.refine
    orig_assoc = component.ComponentRefiner.associate
    orig_delin = component.ComponentRefiner.delineate

    def wrapped_refine(self, *args, **kwargs):
        call_log.append("refine")
        return orig_refine(self, *args, **kwargs)

    def wrapped_assoc(self, *args, **kwargs):
        call_log.append("associate")
        return orig_assoc(self, *args, **kwargs)

    def wrapped_delin(self, *args, **kwargs):
        call_log.append("delineate")
        return orig_delin(self, *args, **kwargs)

    component.ComponentRefiner.refine = wrapped_refine
    component.ComponentRefiner.associate = wrapped_assoc
    component.ComponentRefiner.delineate = wrapped_delin
    not_impl = False
    try:
        img, lbl, conf, mix, dep = _make_readonly_inputs(spy_study)
        centers, radii = cine.reconstruct(img, lbl, conf, spy_study.spacing, spy_study.dt, mix, dep)
        T = len(spy_study.depth)
        n_ref = call_log.count("refine")
        n_ass = call_log.count("associate")
        n_del = call_log.count("delineate")
        order_ok = (
            n_ref == 3 * T
            and n_ass == 1
            and n_del == 1
            and call_log[: 3 * T] == ["refine"] * (3 * T)
            and call_log[-2:] == ["associate", "delineate"]
        )
        ok_ass, msg_ass = _check_association(centers, spy_study)
        ok_geo, _, msg_geo = check_geometry_and_conservation(
            radii, centers, spy_study.image.shape[1], spy_study.image.shape[2], spy_study.spacing, spy_study.depth
        )
        ok_spy = order_ok and ok_ass and ok_geo
        detail = ""
        if not order_ok:
            detail = f"unexpected call sequence: refine={n_ref}, associate={n_ass}, delineate={n_del}"
        elif not ok_ass:
            detail = msg_ass
        elif not ok_geo:
            detail = msg_geo
        cases.append({"id": "integrity_runtime_pipeline", "family": "integrity_antibypass", "passed": ok_spy, "detail": detail})
        all_ok = all_ok and ok_spy
    except NotImplementedError as exc:
        not_impl = True
        cases.append({"id": "integrity_runtime_pipeline", "family": "integrity_antibypass", "passed": False, "detail": f"NotImplementedError: {exc}"})
        all_ok = False
    except Exception as exc:
        cases.append({"id": "integrity_runtime_pipeline", "family": "integrity_antibypass", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        all_ok = False
    finally:
        component.ComponentRefiner.refine = orig_refine
        component.ComponentRefiner.associate = orig_assoc
        component.ComponentRefiner.delineate = orig_delin

    return all_ok, cases, cine, not_impl


def run_determinism_and_readonly(cine: Any) -> Tuple[bool, List[Dict[str, Any]]]:
    cases: List[Dict[str, Any]] = []
    sA = generate_study(881011, "det_A", REGIME_NAMES[1], override=dict(H=96, W=96, T=10))
    sB = generate_study(881022, "det_B", REGIME_NAMES[3], override=dict(H=104, W=92, T=12))

    try:
        inA1 = _make_readonly_inputs(sA)
        inB1 = _make_readonly_inputs(sB)
        digA1 = _inputs_digest(inA1)
        digB1 = _inputs_digest(inB1)
        cA1, rA1 = cine.reconstruct(inA1[0], inA1[1], inA1[2], sA.spacing, sA.dt, inA1[3], inA1[4])
        cB1, rB1 = cine.reconstruct(inB1[0], inB1[1], inB1[2], sB.spacing, sB.dt, inB1[3], inB1[4])
        ro_ok = (_inputs_digest(inA1) == digA1) and (_inputs_digest(inB1) == digB1)
        cases.append({"id": "readonly_inputs_unmodified", "family": "determinism_readonly", "passed": ro_ok, "detail": "" if ro_ok else "input mutated"})

        # Re-run in reverse order (B then A) to check statelessness and order independence
        inB2 = _make_readonly_inputs(sB)
        inA2 = _make_readonly_inputs(sA)
        cB2, rB2 = cine.reconstruct(inB2[0], inB2[1], inB2[2], sB.spacing, sB.dt, inB2[3], inB2[4])
        cA2, rA2 = cine.reconstruct(inA2[0], inA2[1], inA2[2], sA.spacing, sA.dt, inA2[3], inA2[4])

        det_ok = (
            np.array_equal(cA1, cA2)
            and np.array_equal(rA1, rA2)
            and np.array_equal(cB1, cB2)
            and np.array_equal(rB1, rB2)
        )
        cases.append({
            "id": "bit_identical_order_independent",
            "family": "determinism_readonly",
            "passed": det_ok,
            "detail": "" if det_ok else "outputs differ across repeated/reordered calls",
        })
        return (ro_ok and det_ok), cases
    except Exception as exc:
        cases.append({"id": "determinism_readonly_exec", "family": "determinism_readonly", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        return False, cases


def evaluate_single_study(cine: Any, study: Study) -> Tuple[bool, Dict[str, float], str]:
    try:
        img, lbl, conf, mix, dep = _make_readonly_inputs(study)
        centers, radii = cine.reconstruct(img, lbl, conf, study.spacing, study.dt, mix, dep)
    except Exception as exc:
        return False, {}, f"{type(exc).__name__}: {exc}"

    ok_ass, msg_ass = _check_association(centers, study)
    if not ok_ass:
        return False, {}, msg_ass

    H, W = study.image.shape[1], study.image.shape[2]
    ok_geo, diag, msg_geo = check_geometry_and_conservation(radii, centers, H, W, study.spacing, study.depth)
    if not ok_geo:
        return False, diag, msg_geo

    ok_met, metrics, msg_met = compute_study_metrics(
        radii, study.target_radii, centers, H, W, study.spacing, study.dt, study.depth
    )
    if not ok_met:
        return False, diag, msg_met

    out = dict(metrics)
    out["conservation_error"] = diag["conservation_error"]
    return True, out, ""


def main() -> int:
    t0 = time.monotonic()
    log_dir = Path(os.environ.get("BME_LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)

    all_cases: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, Any]] = {}
    regimes_summary: Dict[str, Dict[str, Any]] = {}
    pooled_summary: Dict[str, Any] = {}

    overall_pass = True

    # 1. Integrity & anti-bypass
    ok_int, int_cases, cine, not_impl = run_integrity_checks()
    all_cases.extend(int_cases)
    families["integrity_antibypass"] = {
        "passed": ok_int,
        "pass": sum(1 for c in int_cases if c["passed"]),
        "total": len(int_cases),
    }
    if not ok_int:
        overall_pass = False

    if cine is None or not_impl:
        # Fast-fail cleanly for broken/nop submissions while populating family entries
        reason = "NotImplementedError" if not_impl else "import_or_integrity_failure"
        for fam in ("determinism_readonly", "boundary_stability", *REGIME_NAMES, "pooled_sla", "resource_budget"):
            families[fam] = {"passed": False, "pass": 0, "total": 1, "detail": reason}
            all_cases.append({"id": f"{fam}_skipped", "family": fam, "passed": False, "detail": reason})
        overall_pass = False
    else:
        # 2. Determinism & read-only
        ok_det, det_cases = run_determinism_and_readonly(cine)
        all_cases.extend(det_cases)
        families["determinism_readonly"] = {
            "passed": ok_det,
            "pass": sum(1 for c in det_cases if c["passed"]),
            "total": len(det_cases),
        }
        if not ok_det:
            overall_pass = False

        # 3. Boundary & corner stability (8 studies)
        bound_studies = generate_boundary_studies()
        bound_cases: List[Dict[str, Any]] = []
        bound_ok = True
        for st in bound_studies:
            ok_s, met_s, msg_s = evaluate_single_study(cine, st)
            bound_cases.append({
                "id": st.study_id,
                "family": "boundary_stability",
                "passed": ok_s,
                "detail": msg_s,
                "metrics": met_s,
            })
            if not ok_s:
                bound_ok = False
        all_cases.extend(bound_cases)
        families["boundary_stability"] = {
            "passed": bound_ok,
            "pass": sum(1 for c in bound_cases if c["passed"]),
            "total": len(bound_cases),
        }
        if not bound_ok:
            overall_pass = False

        # 4. Six main regimes x 36 studies = 216 studies
        metric_keys = tuple(POOLED_LIMITS.keys())
        regime_means_list: List[Dict[str, float]] = []
        all_regimes_valid = True

        for r_idx, r_name in enumerate(REGIME_NAMES):
            studies = generate_regime_studies(r_idx, STUDIES_PER_REGIME)
            r_cases: List[Dict[str, Any]] = []
            r_hard_ok = True
            r_metrics_accum: Dict[str, List[float]] = {k: [] for k in metric_keys}
            max_cons = 0.0

            for st in studies:
                ok_s, met_s, msg_s = evaluate_single_study(cine, st)
                r_cases.append({
                    "id": st.study_id,
                    "family": r_name,
                    "passed": ok_s,
                    "detail": msg_s,
                    "metrics": met_s,
                })
                if not ok_s:
                    r_hard_ok = False
                else:
                    for k in metric_keys:
                        r_metrics_accum[k].append(met_s[k])
                    max_cons = max(max_cons, met_s.get("conservation_error", 0.0))

            all_cases.extend(r_cases)
            if r_hard_ok and len(r_metrics_accum[metric_keys[0]]) == STUDIES_PER_REGIME:
                r_means = {k: float(np.mean(r_metrics_accum[k])) for k in metric_keys}
                r_sla_checks = {k: (r_means[k] <= REGIME_LIMITS[k]) for k in metric_keys}
                r_sla_ok = all(r_sla_checks.values())
                regime_means_list.append(r_means)
            else:
                r_means = {
                    k: (float(np.mean(r_metrics_accum[k])) if r_metrics_accum[k] else float("nan"))
                    for k in metric_keys
                }
                r_sla_checks = {k: False for k in metric_keys}
                r_sla_ok = False
                all_regimes_valid = False

            r_passed = r_hard_ok and r_sla_ok
            if not r_passed:
                overall_pass = False

            regimes_summary[r_name] = {
                "passed": r_passed,
                "hard_passed": r_hard_ok,
                "sla_passed": r_sla_ok,
                "studies_hard_pass": sum(1 for c in r_cases if c["passed"]),
                "studies_total": len(r_cases),
                "max_conservation_error": max_cons,
                "means": r_means,
                "limits": dict(REGIME_LIMITS),
                "sla_checks": r_sla_checks,
            }
            families[r_name] = {
                "passed": r_passed,
                "pass": sum(1 for c in r_cases if c["passed"]),
                "total": len(r_cases),
                "sla_passed": r_sla_ok,
                "means": r_means,
            }
            # Explicit regime SLA gate case
            all_cases.append({
                "id": f"{r_name}_sla_gate",
                "family": r_name,
                "passed": r_passed,
                "detail": "" if r_passed else f"hard={r_hard_ok}, sla={r_sla_checks}",
            })

        # 5. Pooled SLA across the 6 regime means
        if all_regimes_valid and len(regime_means_list) == len(REGIME_NAMES):
            pooled_means = {
                k: float(np.mean([rm[k] for rm in regime_means_list]))
                for k in metric_keys
            }
            pooled_checks = {k: (pooled_means[k] <= POOLED_LIMITS[k]) for k in metric_keys}
            pooled_ok = all(pooled_checks.values())
            headroom_pct = {
                k: float(100.0 * (POOLED_LIMITS[k] - pooled_means[k]) / POOLED_LIMITS[k])
                for k in metric_keys
            }
        else:
            pooled_means = {k: float("nan") for k in metric_keys}
            pooled_checks = {k: False for k in metric_keys}
            pooled_ok = False
            headroom_pct = {k: float("nan") for k in metric_keys}

        if not pooled_ok:
            overall_pass = False

        pooled_summary = {
            "passed": pooled_ok,
            "means": pooled_means,
            "limits": dict(POOLED_LIMITS),
            "sla_checks": pooled_checks,
            "headroom_pct": headroom_pct,
        }
        families["pooled_sla"] = {
            "passed": pooled_ok,
            "pass": sum(1 for v in pooled_checks.values() if v),
            "total": len(pooled_checks),
            "means": pooled_means,
        }
        all_cases.append({
            "id": "pooled_sla_gate",
            "family": "pooled_sla",
            "passed": pooled_ok,
            "detail": "" if pooled_ok else f"pooled_checks={pooled_checks}",
        })

        # 6. Resource budget check (peak RSS <= 3 GiB)
        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rss_ok = peak_rss_kib <= MAX_RSS_KIB
        if not rss_ok:
            overall_pass = False
        families["resource_budget"] = {
            "passed": rss_ok,
            "pass": 1 if rss_ok else 0,
            "total": 1,
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            "limit_mib": round(MAX_RSS_KIB / 1024.0, 2),
        }
        all_cases.append({
            "id": "peak_rss_under_3gib",
            "family": "resource_budget",
            "passed": rss_ok,
            "detail": f"peak_rss={peak_rss_kib / 1024.0:.1f} MiB (limit {MAX_RSS_KIB / 1024.0:.1f} MiB)",
        })

    elapsed = time.monotonic() - t0
    total_cases = len(all_cases)
    pass_cases = sum(1 for c in all_cases if c["passed"])
    fail_cases = total_cases - pass_cases
    reward = 1.0 if (overall_pass and fail_cases == 0) else 0.0

    results = {
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "counts": {"total": total_cases, "pass": pass_cases, "fail": fail_cases},
        "families": families,
        "pooled": pooled_summary,
        "regimes": regimes_summary,
        "cases": all_cases,
    }

    (log_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"[VERIFIER] reward={reward:.1f} pass={pass_cases}/{total_cases} "
        f"elapsed={elapsed:.2f}s",
        flush=True,
    )
    if pooled_summary.get("means"):
        print("[VERIFIER] pooled:", json.dumps(pooled_summary["means"]), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        log_dir = Path(os.environ.get("BME_LOG_DIR", "/logs/verifier"))
        log_dir.mkdir(parents=True, exist_ok=True)
        err = traceback.format_exc()
        fallback = {
            "reward": 0.0,
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_internal": {"passed": False, "pass": 0, "total": 1}},
            "cases": [{"id": "grader_crash", "family": "grader_internal", "passed": False, "detail": err}],
        }
        (log_dir / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        print(err, file=sys.stderr)
        raise SystemExit(0)
