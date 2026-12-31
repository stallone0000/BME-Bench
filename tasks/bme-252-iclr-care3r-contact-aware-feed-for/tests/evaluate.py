"""Independent hidden grader for surgical knife clearance reconstruction.

Verifies:
1. Byte-for-byte fixed prefix integrity of /workspace/prepare.py & anti-bypass
   execution through prepare.reconstruct -> prepare.restore ->
   prepare.distance_targets -> fusion.profile.
2. Zero stdout noise, zero mutation of read-only inputs, determinism & zero
   persistent clip state across clip orderings, and <= 3 GiB peak memory.
3. All per-frame hard physical/clinical bounds across all 12 x 14 = 168 clips.
4. All 5 pooled ceilings and all 60 per-regime ceilings from CONTRACT.md.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from phantom_gen import N_FRAMES, REGIME_SPECS, eval_frame_plane, generate_clip

EXPECTED_PREFIX_LEN = 4581
EXPECTED_PREFIX_SHA256 = "293864c8beb87616e8fef9ebb545cbd361d6d62b8401807a963db30815d4b33e"
CLIPS_PER_REGIME = 14
MAX_PEAK_MEM_MIB = 3072.0

POOLED_CEILINGS = {
    "near": 0.079,
    "far": 0.071,
    "shape": 0.048,
    "normal": 0.650,
    "motion": 0.061,
}
REGIME_CEILINGS = {
    "near": 0.099,
    "far": 0.089,
    "shape": 0.063,
    "normal": 0.710,
    "motion": 0.077,
}
METRIC_KEYS = ("near", "far", "shape", "normal", "motion")


def _peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _hash_inputs(c: dict) -> dict[str, str]:
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in c.items()}


def _check_prefix_and_imports(workspace: Path) -> tuple[bool, list[str], object, object]:
    errors: list[str] = []
    prep_path = workspace / "prepare.py"
    fusion_path = workspace / "fusion.py"
    if not prep_path.is_file():
        return False, ["Missing /workspace/prepare.py"], None, None
    if not fusion_path.is_file():
        return False, ["Missing /workspace/fusion.py"], None, None

    raw = prep_path.read_bytes()
    if len(raw) < EXPECTED_PREFIX_LEN:
        errors.append(f"prepare.py shorter than fixed prefix ({len(raw)} < {EXPECTED_PREFIX_LEN})")
    else:
        actual_sha = hashlib.sha256(raw[:EXPECTED_PREFIX_LEN]).hexdigest()
        if actual_sha != EXPECTED_PREFIX_SHA256:
            errors.append(
                f"prepare.py fixed prefix modified (sha256={actual_sha}, expected={EXPECTED_PREFIX_SHA256})"
            )

    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))
    try:
        import prepare  # type: ignore
        import fusion  # type: ignore
    except Exception as exc:
        return False, errors + [f"Import error: {exc}"], None, None

    # Anti-monkey-patch check: fixed functions must still originate in the fixed prefix (< line 119)
    for fn_name in ("bilinear", "unproject", "distance_targets", "reconstruct"):
        fn = getattr(prepare, fn_name, None)
        if fn is None or not callable(fn):
            errors.append(f"prepare.{fn_name} missing or not callable")
            continue
        code = getattr(fn, "__code__", None)
        if code is None or code.co_firstlineno >= 119 or Path(code.co_filename).resolve() != prep_path.resolve():
            errors.append(f"prepare.{fn_name} appears redefined or monkey-patched outside fixed prefix")

    if getattr(prepare, "FOCAL", None) != 170.0:
        errors.append("prepare.FOCAL was altered")
    if not np.array_equal(getattr(prepare, "PRINCIPAL", None), np.array([47.5, 39.5])):
        errors.append("prepare.PRINCIPAL was altered")
    if getattr(prepare, "CALIBRATED_SHAPE", None) != (80, 96):
        errors.append("prepare.CALIBRATED_SHAPE was altered")
    if not callable(getattr(prepare, "restore", None)):
        errors.append("prepare.restore missing or not callable")
    if not callable(getattr(fusion, "profile", None)):
        errors.append("fusion.profile missing or not callable")

    return len(errors) == 0, errors, prepare, fusion


def _check_anti_bypass_and_determinism(prepare, fusion) -> tuple[dict, list[dict]]:
    """Verify real execution path through restore -> distance_targets -> profile,
    zero stdout, read-only immutability, determinism, and clip-order independence.
    """
    cases = []
    probe_a, _ = generate_clip(0, 0, base_seed=20269901)
    probe_b, _ = generate_clip(1, 0, base_seed=20269901)

    # 1. Anti-bypass instrumentation on probe_a
    counters = {"restore": 0, "distance_targets": 0, "profile": 0}
    orig_restore = prepare.restore
    orig_dt = prepare.distance_targets
    orig_profile = fusion.profile

    def wrapped_restore(c):
        counters["restore"] += 1
        return orig_restore(c)

    def wrapped_dt(annotation, depth=None, labels=None, *, frame=None):
        counters["distance_targets"] += 1
        return orig_dt(annotation, depth, labels, frame=frame)

    def wrapped_profile(c, coeff, ranges, rows):
        counters["profile"] += 1
        return orig_profile(c, coeff, ranges, rows)

    prepare.restore = wrapped_restore
    prepare.distance_targets = wrapped_dt
    fusion.profile = wrapped_profile
    stdout_buf = io.StringIO()
    before_hash = _hash_inputs(probe_a)
    try:
        with contextlib.redirect_stdout(stdout_buf):
            out_a1 = np.asarray(prepare.reconstruct(probe_a), dtype=np.float64)
        after_hash = _hash_inputs(probe_a)
    finally:
        prepare.restore = orig_restore
        prepare.distance_targets = orig_dt
        fusion.profile = orig_profile

    bypass_ok = (
        counters["restore"] == 1
        and counters["distance_targets"] == N_FRAMES
        and counters["profile"] == 1
    )
    cases.append(
        {
            "name": "anti_bypass_pipeline_path",
            "family": "integrity",
            "passed": bypass_ok,
            "detail": f"calls={counters}",
        }
    )

    stdout_clean = len(stdout_buf.getvalue()) == 0
    cases.append(
        {
            "name": "no_stdout_emission",
            "family": "integrity",
            "passed": stdout_clean,
            "detail": f"stdout_bytes={len(stdout_buf.getvalue())}",
        }
    )

    immutable_ok = before_hash == after_hash
    cases.append(
        {
            "name": "input_immutability",
            "family": "integrity",
            "passed": immutable_ok,
            "detail": "ok" if immutable_ok else "Input arrays mutated",
        }
    )

    # 2. Determinism & clip-order independence (A then B vs B then A)
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        out_b1 = np.asarray(prepare.reconstruct(probe_b), dtype=np.float64)
        out_a2 = np.asarray(prepare.reconstruct(probe_a), dtype=np.float64)
    det_diff = float(np.max(np.abs(out_a1 - out_a2))) if out_a1.shape == out_a2.shape else float("inf")
    det_ok = bool(np.isfinite(det_diff) and det_diff <= 1e-9 and out_b1.shape == (N_FRAMES, 12))
    cases.append(
        {
            "name": "determinism_and_statelessness",
            "family": "integrity",
            "passed": det_ok,
            "detail": f"max_abs_diff={det_diff:.3e}",
        }
    )
    summary = {
        "passed": all(c["passed"] for c in cases),
        "calls": counters,
        "stdout_bytes": len(stdout_buf.getvalue()),
        "determinism_max_diff": det_diff,
    }
    return summary, cases


def _evaluate_clip(out: np.ndarray, inputs: dict, truth: dict) -> tuple[dict | None, list[str]]:
    """Validate per-frame bounds and compute the 5 CONTRACT.md error metrics."""
    violations: list[str] = []
    if out.shape != (N_FRAMES, 12):
        return None, [f"Invalid output shape {out.shape}, expected {(N_FRAMES, 12)}"]
    if not np.all(np.isfinite(out)):
        return None, ["Output contains NaN or Inf"]

    coeff = out[:, :6]
    z_st = out[:, 6:]

    # Coefficient and station bounds
    if np.any((coeff[:, 0] < 15.0) | (coeff[:, 0] > 60.0)):
        violations.append(f"b0 out of [15, 60]: min={coeff[:,0].min():.4f}, max={coeff[:,0].max():.4f}")
    if np.any(np.abs(coeff[:, 1:]) > 10.0):
        violations.append(f"|b1..b5| > 10: max={np.abs(coeff[:,1:]).max():.4f}")
    if np.any((z_st < 10.0) | (z_st > 65.0)):
        violations.append(f"station depth out of [10, 65]: min={z_st.min():.4f}, max={z_st.max():.4f}")
    step_diff = np.abs(np.diff(z_st, axis=1))
    if np.any(step_diff > 4.0):
        violations.append(f"neighboring station diff > 4.0: max={step_diff.max():.4f}")

    # Independent float64 geometry evaluation per frame
    rep_gap = np.empty(N_FRAMES, dtype=np.float64)
    normal_err_deg = np.empty(N_FRAMES, dtype=np.float64)
    min_proj = float("inf")

    for i in range(N_FRAMES):
        geom = eval_frame_plane(coeff[i], inputs["tip"][i], inputs["mask"][i])
        if geom is None:
            violations.append(f"frame {i}: invalid/degenerate tissue plane")
            return None, violations
        proj = geom["projection"]
        min_proj = min(min_proj, proj)
        if proj < 0.35:
            violations.append(f"frame {i}: projection {proj:.4f} < 0.35")
        gap_i = (geom["intercept"] - z_st[i, 0]) * proj
        rep_gap[i] = gap_i
        if gap_i < -1e-7 or gap_i > 6.0:
            violations.append(f"frame {i}: reported gap {gap_i:.6f} out of [-1e-7, 6.0]")

        dot = float(np.clip(np.dot(geom["normal"], truth["normal_clean"][i]), -1.0, 1.0))
        normal_err_deg[i] = float(np.degrees(np.arccos(dot)))

    clean_gap = truth["clean_gap"]
    exact_contact = clean_gap == 0.0
    if np.any(exact_contact):
        max_contact_gap = float(np.max(rep_gap[exact_contact]))
        if max_contact_gap > 1.04:
            violations.append(f"exact contact gap {max_contact_gap:.4f} > 1.04 mm")

    far_clear = clean_gap >= 1.5
    if np.any(far_clear):
        min_far_gap = float(np.min(rep_gap[far_clear]))
        if not (min_far_gap > 0.5):
            violations.append(f"clean_gap >= 1.5 produced gap {min_far_gap:.4f} <= 0.5 mm")

    e = rep_gap - clean_gap
    near_mask = clean_gap <= 0.5
    far_mask = clean_gap > 0.5

    near_rms = float(np.sqrt(np.mean(e[near_mask] ** 2)))
    far_rms = float(np.sqrt(np.mean(e[far_mask] ** 2)))
    motion_rms = float(np.sqrt(np.mean(np.diff(e) ** 2)))

    st_err = z_st - truth["z_stations_clean"]
    shaft_mean_err = np.mean(st_err[:, 3:6], axis=1, keepdims=True)
    shape_err = float(np.mean(np.abs(st_err[:, 0:3] - shaft_mean_err)))
    normal_mean = float(np.mean(normal_err_deg))

    metrics = {
        "near": near_rms,
        "far": far_rms,
        "shape": shape_err,
        "normal": normal_mean,
        "motion": motion_rms,
        "min_projection": min_proj,
        "max_contact_gap": float(np.max(rep_gap[exact_contact])) if np.any(exact_contact) else 0.0,
        "min_far_clear_gap": float(np.min(rep_gap[far_clear])) if np.any(far_clear) else 6.0,
    }
    return metrics, violations


def main() -> int:
    t0 = time.monotonic()
    workspace = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
    out_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict] = []
    families: dict[str, dict] = {}
    regime_results: dict[str, dict] = {}
    pooled_metrics: dict[str, float] = {}
    fatal_error: str | None = None

    try:
        prefix_ok, prefix_errs, prepare, fusion = _check_prefix_and_imports(workspace)
        cases.append(
            {
                "name": "fixed_prefix_and_imports",
                "family": "integrity",
                "passed": prefix_ok,
                "detail": "ok" if prefix_ok else "; ".join(prefix_errs),
            }
        )
        if not prefix_ok:
            raise RuntimeError("Prefix/import integrity check failed: " + "; ".join(prefix_errs))

        integ_summary, integ_cases = _check_anti_bypass_and_determinism(prepare, fusion)
        cases.extend(integ_cases)
        families["integrity"] = {
            "passed": prefix_ok and integ_summary["passed"],
            "detail": integ_summary,
        }

        all_regime_means: list[dict[str, float]] = []
        total_bounds_violations = 0
        stdout_violations = 0

        for r_idx, spec in enumerate(REGIME_SPECS):
            r_name = spec["name"]
            clip_metrics: list[dict] = []
            r_violations: list[str] = []

            for c_idx in range(CLIPS_PER_REGIME):
                inputs, truth = generate_clip(r_idx, c_idx)
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        raw_out = prepare.reconstruct(inputs)
                    if buf.getvalue():
                        stdout_violations += 1
                        r_violations.append(f"clip {c_idx}: printed to stdout")
                    out = np.asarray(raw_out, dtype=np.float64)
                except Exception as exc:
                    r_violations.append(f"clip {c_idx}: exception {type(exc).__name__}: {exc}")
                    continue

                m, v = _evaluate_clip(out, inputs, truth)
                if v:
                    r_violations.extend([f"clip {c_idx}: {msg}" for msg in v[:3]])
                if m is not None:
                    clip_metrics.append(m)

            bounds_ok = len(r_violations) == 0 and len(clip_metrics) == CLIPS_PER_REGIME
            total_bounds_violations += len(r_violations)
            cases.append(
                {
                    "name": f"{r_name}__physical_bounds",
                    "family": r_name,
                    "passed": bounds_ok,
                    "detail": "ok" if bounds_ok else "; ".join(r_violations[:5]),
                }
            )

            if len(clip_metrics) == CLIPS_PER_REGIME:
                r_mean = {k: float(np.mean([cm[k] for cm in clip_metrics])) for k in METRIC_KEYS}
                all_regime_means.append(r_mean)
                r_metric_pass = True
                for k in METRIC_KEYS:
                    val = r_mean[k]
                    ceil = REGIME_CEILINGS[k]
                    ok_k = bool(np.isfinite(val) and val <= ceil)
                    r_metric_pass = r_metric_pass and ok_k
                    cases.append(
                        {
                            "name": f"{r_name}__{k}",
                            "family": r_name,
                            "passed": ok_k,
                            "value": val,
                            "ceiling": ceil,
                        }
                    )
                regime_results[r_name] = {
                    "metrics": r_mean,
                    "bounds_ok": bounds_ok,
                    "metrics_ok": r_metric_pass,
                    "worst_contact_gap": float(max(cm["max_contact_gap"] for cm in clip_metrics)),
                    "worst_far_clear_gap": float(min(cm["min_far_clear_gap"] for cm in clip_metrics)),
                    "min_projection": float(min(cm["min_projection"] for cm in clip_metrics)),
                }
                families[r_name] = {
                    "passed": bounds_ok and r_metric_pass,
                    "metrics": r_mean,
                    "violations": r_violations[:5],
                }
            else:
                for k in METRIC_KEYS:
                    cases.append(
                        {
                            "name": f"{r_name}__{k}",
                            "family": r_name,
                            "passed": False,
                            "detail": "incomplete clips",
                        }
                    )
                regime_results[r_name] = {
                    "metrics": None,
                    "bounds_ok": False,
                    "metrics_ok": False,
                    "violations": r_violations[:5],
                }
                families[r_name] = {
                    "passed": False,
                    "metrics": None,
                    "violations": r_violations[:5],
                }

        # Pooled metrics across all 12 regimes
        if len(all_regime_means) == len(REGIME_SPECS):
            pooled_metrics = {
                k: float(np.mean([rm[k] for rm in all_regime_means])) for k in METRIC_KEYS
            }
            pooled_ok = True
            for k in METRIC_KEYS:
                val = pooled_metrics[k]
                ceil = POOLED_CEILINGS[k]
                ok_k = bool(np.isfinite(val) and val <= ceil)
                pooled_ok = pooled_ok and ok_k
                cases.append(
                    {
                        "name": f"pooled__{k}",
                        "family": "pooled",
                        "passed": ok_k,
                        "value": val,
                        "ceiling": ceil,
                    }
                )
            families["pooled"] = {"passed": pooled_ok, "metrics": pooled_metrics}
        else:
            for k in METRIC_KEYS:
                cases.append(
                    {
                        "name": f"pooled__{k}",
                        "family": "pooled",
                        "passed": False,
                        "detail": "incomplete regimes",
                    }
                )
            families["pooled"] = {"passed": False, "metrics": None}

        # Peak memory budget check
        peak_mib = _peak_rss_mib()
        mem_ok = peak_mib <= MAX_PEAK_MEM_MIB
        cases.append(
            {
                "name": "peak_memory_budget",
                "family": "resources",
                "passed": mem_ok,
                "value": peak_mib,
                "ceiling": MAX_PEAK_MEM_MIB,
            }
        )
        families["resources"] = {
            "passed": mem_ok,
            "peak_rss_mib": peak_mib,
            "elapsed_sec": time.monotonic() - t0,
        }

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        cases.append(
            {
                "name": "evaluator_fatal",
                "family": "fatal",
                "passed": False,
                "detail": str(exc),
            }
        )
        families["fatal"] = {"passed": False, "error": str(exc)}

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c.get("passed"))
    n_fail = n_total - n_pass
    all_passed = (fatal_error is None) and (n_total > 0) and (n_fail == 0)
    reward = 1.0 if all_passed else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "peak_rss_mib": round(_peak_rss_mib(), 2),
        "pooled": pooled_metrics,
        "pooled_ceilings": POOLED_CEILINGS,
        "regime_ceilings": REGIME_CEILINGS,
        "regimes": regime_results,
        "families": families,
        "cases": cases,
        "fatal_error": fatal_error,
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
