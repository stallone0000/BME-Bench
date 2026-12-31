"""Independent blind verifier orchestrator for paired pulmonary angiography."""
from __future__ import annotations

import copy
import importlib
import json
import pathlib
import resource
import sys
import time
import traceback
from typing import Any

import numpy as np

from integrity import (
    build_reference_signatures,
    check_block_rigidity,
    check_runtime_bindings,
    check_static_integrity,
    compute_case_losses,
    ref_blocks,
    ref_indices_and_grades,
    ref_volume,
)
from phantom_gen import build_boundary_cases, generate_case

AXIS_NAMES = ("D", "U", "S", "V", "I", "B")

REGIME_COUNTS = {
    1: 1792,
    2: 896,
    3: 896,
    4: 896,
}

REGIME_SEED_BASES = {
    1: 1100000,
    2: 2200000,
    3: 3300000,
    4: 4400000,
}

REGIME_LABELS = {
    1: "regime_1_paired_shadows",
    2: "regime_2_low_bolus_mixing",
    3: "regime_3_fragmentation_asymmetric_psf",
    4: "regime_4_motion_uncertainty_dropout",
}

# Exact acceptance limits from CONTRACT.md (equality passes)
CEILINGS = {
    1: np.array([0.143, 0.00524, 0.000610, 0.0850, 0.0252, 0.00772], dtype=np.float64),
    2: np.array([0.187, 0.00981, 0.000797, 0.178, 0.0415, 0.01135], dtype=np.float64),
    3: np.array([0.161, 0.0134, 0.00101, 0.240, 0.0446, 0.0171], dtype=np.float64),
    4: np.array([0.252, 0.01175, 0.001035, 0.211, 0.0478, 0.0146], dtype=np.float64),
    "pooled": np.array([0.184, 0.00980, 0.000850, 0.176, 0.0391, 0.0124], dtype=np.float64),
}

MAX_RSS_KIB = 3_145_728  # 3 GiB
MAX_WALL_SEC = 540.0
VOL_TOL = 1e-10
IDX_TOL = 1e-12


def _snapshot_raw(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in raw.items()}


def _arrays_unchanged(raw: dict[str, np.ndarray], snap: dict[str, np.ndarray]) -> bool:
    for k, orig in snap.items():
        cur = raw[k]
        if cur.shape != orig.shape or cur.dtype != orig.dtype:
            return False
        if not np.array_equal(cur, orig, equal_nan=True):
            return False
    return True


def _permute_raw(raw: dict[str, np.ndarray], perm: np.ndarray) -> dict[str, np.ndarray]:
    n = len(perm)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n, dtype=np.int64)
    old_p = raw["parent"]
    new_p = np.where(old_p[perm] == -1, -1, inv[np.maximum(old_p[perm], 0)])
    out = {}
    for k, v in raw.items():
        if k == "parent":
            out[k] = new_p.astype(np.int64)
        elif k in ("level", "transit", "ray", "hu", "radius", "spacing"):
            out[k] = v[perm].copy()
        else:
            out[k] = v.copy()
    return out


def _validate_single_output(
    d: Any,
    f: Any,
    raw: dict[str, np.ndarray],
    blocks: np.ndarray,
    r0_target: np.ndarray,
    pipeline_mod: Any,
) -> tuple[bool, str]:
    n = len(raw["level"])
    if not isinstance(d, np.ndarray) or d.shape != (n,) or d.dtype.kind != "i":
        return False, f"bad d type/shape/dtype: {type(d)}, {getattr(d, 'shape', None)}, {getattr(d, 'dtype', None)}"
    if (d < -3).any() or (d > 3).any():
        return False, f"d out of [-3, 3]: min={d.min()}, max={d.max()}"
    if not check_block_rigidity(d, blocks):
        return False, "block rigidity violated"

    if not isinstance(f, np.ndarray) or f.shape != (n, 32) or f.dtype.kind != "f":
        return False, f"bad f type/shape/dtype: {type(f)}, {getattr(f, 'shape', None)}, {getattr(f, 'dtype', None)}"
    if not np.isfinite(f).all() or float(np.min(f)) < 0.0 or float(np.max(f)) > 1.0:
        return False, f"f non-finite or out of [0,1]: min={np.nanmin(f)}, max={np.nanmax(f)}"

    v_tot, v_edge, vl_tot, vl_edge = ref_volume(f, r0_target, raw["spacing"])
    if v_tot < -VOL_TOL or v_tot > vl_tot + VOL_TOL:
        return False, f"total volume out of bounds: {v_tot} vs [0, {vl_tot}]"
    if np.any(v_edge < -VOL_TOL) or np.any(v_edge > vl_edge + VOL_TOL):
        return False, "edge volume out of bounds"

    # Cross-check pipeline.indices vs independent pure reference
    graph = pipeline_mod.tree(raw["parent"], raw["level"])
    pipe_idx = np.asarray(pipeline_mod.indices(graph, f), dtype=np.float64)
    ref_idx, _ = ref_indices_and_grades(raw["parent"], raw["level"], f)
    idx_err = float(np.max(np.abs(pipe_idx - ref_idx)))
    if not np.isfinite(pipe_idx).all() or idx_err > IDX_TOL:
        return False, f"pipeline.indices mismatch vs ref: max_err={idx_err}"

    return True, "ok"


def main() -> int:
    t0 = time.perf_counter()
    workspace = pathlib.Path(sys.argv[1]).resolve()
    out_dir = pathlib.Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    families: dict[str, dict[str, Any]] = {}
    cases_log: list[dict[str, Any]] = []

    def add_family(name: str, passed: bool, checks: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
        n_pass = sum(1 for c in checks if c["passed"])
        n_fail = len(checks) - n_pass
        entry: dict[str, Any] = {
            "passed": bool(passed and n_fail == 0),
            "total": len(checks),
            "pass": n_pass,
            "fail": n_fail,
        }
        if extra:
            entry.update(extra)
        families[name] = entry
        for c in checks:
            cases_log.append({"family": name, **c})

    # ------------------------------------------------------------------
    # Family 1: Static & runtime integrity + anti-bypass
    # ------------------------------------------------------------------
    static_ok, static_checks, prefixes = check_static_integrity(workspace)
    integrity_checks = list(static_checks)

    pipeline_mod = None
    vng_mod = None
    scores_mod = None
    ref_sigs = None

    if all(k in prefixes for k in ("pipeline.py", "vn_g.py", "scores.py")):
        ref_sigs = build_reference_signatures(prefixes)

    sys.path.insert(0, str(workspace))
    import_ok = True
    try:
        vng_mod = importlib.import_module("vn_g")
        scores_mod = importlib.import_module("scores")
        pipeline_mod = importlib.import_module("pipeline")
        integrity_checks.append({"name": "workspace_import", "passed": True, "detail": "imported"})
    except Exception as exc:
        import_ok = False
        integrity_checks.append(
            {"name": "workspace_import", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
        )

    if import_ok and ref_sigs is not None:
        bind_ok, bind_checks = check_runtime_bindings(
            pipeline_mod, vng_mod, scores_mod, ref_sigs, phase="pre_eval"
        )
        integrity_checks.extend(bind_checks)

        # Anti-bypass probe: confirm pipeline.solve actually calls vn_g.register, scores.recover, and vn_g.Fusion.forward
        probe_raw, probe_truth = generate_case(900001, 1)
        call_counts = {"register": 0, "recover": 0, "fusion": 0}
        orig_reg = vng_mod.register
        orig_rec = scores_mod.recover
        orig_fwd = vng_mod.Fusion.forward

        def spy_reg(case):
            call_counts["register"] += 1
            return orig_reg(case)

        def spy_rec(case, shifts):
            call_counts["recover"] += 1
            return orig_rec(case, shifts)

        def spy_fwd(self, x_local, x_global, batch):
            call_counts["fusion"] += 1
            return orig_fwd(self, x_local, x_global, batch)

        vng_mod.register = spy_reg
        scores_mod.recover = spy_rec
        vng_mod.Fusion.forward = spy_fwd
        try:
            snap = _snapshot_raw(probe_raw)
            d_p, f_p = pipeline_mod.solve(probe_raw)
            ok_out, msg_out = _validate_single_output(
                d_p, f_p, probe_raw, probe_truth["blocks"], probe_truth["r0_target"], pipeline_mod
            )
            ok_imm = _arrays_unchanged(probe_raw, snap)
            ok_spy = (
                call_counts["register"] == 1
                and call_counts["recover"] == 1
                and call_counts["fusion"] == 1
            )
            integrity_checks.append(
                {
                    "name": "antibypass_pipeline_execution",
                    "passed": bool(ok_out and ok_imm and ok_spy),
                    "detail": f"calls={call_counts}, out={msg_out}, immutable={ok_imm}",
                }
            )
        except Exception as exc:
            integrity_checks.append(
                {
                    "name": "antibypass_pipeline_execution",
                    "passed": False,
                    "detail": f"probe_exception={type(exc).__name__}: {exc}",
                }
            )
        finally:
            vng_mod.register = orig_reg
            scores_mod.recover = orig_rec
            vng_mod.Fusion.forward = orig_fwd
    else:
        bind_ok = False

    add_family(
        "integrity_and_antibypass",
        static_ok and import_ok and bind_ok,
        integrity_checks,
    )

    if not import_ok:
        # Cannot proceed with evaluation if imports crashed
        _finalize(out_dir, families, cases_log, {}, t0)
        return 0

    # ------------------------------------------------------------------
    # Family 2: Determinism, reverse-order, permutation equivariance, immutability
    # ------------------------------------------------------------------
    inv_checks: list[dict[str, Any]] = []
    inv_cases = [generate_case(920000 + k, (k % 4) + 1) for k in range(12)]
    fwd_outputs: list[tuple[np.ndarray, np.ndarray]] = []
    inv_crash = False

    try:
        # Forward pass
        for idx, (raw, truth) in enumerate(inv_cases):
            snap = _snapshot_raw(raw)
            d1, f1 = pipeline_mod.solve(raw)
            if not _arrays_unchanged(raw, snap):
                inv_checks.append(
                    {"name": f"immutability_case_{idx}", "passed": False, "detail": "raw mutated"}
                )
            ok_v, msg_v = _validate_single_output(
                d1, f1, raw, truth["blocks"], truth["r0_target"], pipeline_mod
            )
            if not ok_v:
                inv_checks.append({"name": f"valid_inv_case_{idx}", "passed": False, "detail": msg_v})
            fwd_outputs.append((d1.copy(), f1.copy()))

        # Reverse-order determinism pass
        max_rev_f_err = 0.0
        rev_d_ok = True
        for idx in range(len(inv_cases) - 1, -1, -1):
            raw, _ = inv_cases[idx]
            d2, f2 = pipeline_mod.solve(raw)
            d1, f1 = fwd_outputs[idx]
            if not np.array_equal(d2, d1):
                rev_d_ok = False
            max_rev_f_err = max(max_rev_f_err, float(np.max(np.abs(f2 - f1))))

        inv_checks.append(
            {
                "name": "reverse_order_offsets_exact",
                "passed": rev_d_ok,
                "detail": f"all_12_exact={rev_d_ok}",
            }
        )
        inv_checks.append(
            {
                "name": "reverse_order_fields_within_1e12",
                "passed": max_rev_f_err <= 1e-12,
                "detail": f"max_abs_err={max_rev_f_err:.3e}",
            }
        )

        # Permutation equivariance pass
        perm_rng = np.random.default_rng(929999)
        perm_d_ok = True
        perm_f_ok = True
        worst_ratio = 0.0
        for idx, (raw, _) in enumerate(inv_cases):
            n = len(raw["level"])
            perm = perm_rng.permutation(n)
            raw_p = _permute_raw(raw, perm)
            dp, fp = pipeline_mod.solve(raw_p)
            d1, f1 = fwd_outputs[idx]
            if not np.array_equal(dp, d1[perm]):
                perm_d_ok = False
            tol = 1e-5 + 1e-5 * np.abs(f1[perm])
            diff = np.abs(fp - f1[perm])
            worst_ratio = max(worst_ratio, float(np.max(diff / tol)))
            if np.any(diff > tol):
                perm_f_ok = False

        inv_checks.append(
            {
                "name": "permutation_equivariance_offsets_exact",
                "passed": perm_d_ok,
                "detail": f"all_12_exact={perm_d_ok}",
            }
        )
        inv_checks.append(
            {
                "name": "permutation_equivariance_fields_within_tol",
                "passed": perm_f_ok,
                "detail": f"worst_diff_over_tol={worst_ratio:.4f}",
            }
        )
        inv_checks.append(
            {
                "name": "inputs_immutable_all_invariance_cases",
                "passed": not any(c["name"].startswith("immutability_") for c in inv_checks),
                "detail": "checked_12_cases",
            }
        )
    except Exception as exc:
        inv_crash = True
        inv_checks.append(
            {
                "name": "invariance_runtime_error",
                "passed": False,
                "detail": f"{type(exc).__name__}: {exc}",
            }
        )

    add_family("invariance_and_equivariance", not inv_crash, inv_checks)

    # ------------------------------------------------------------------
    # Family 3: Boundary and validity stress tests
    # ------------------------------------------------------------------
    bnd_checks: list[dict[str, Any]] = []
    for cname, raw, truth in build_boundary_cases():
        try:
            snap = _snapshot_raw(raw)
            d_b, f_b = pipeline_mod.solve(raw)
            ok_v, msg_v = _validate_single_output(
                d_b, f_b, raw, truth["blocks"], truth["r0_target"], pipeline_mod
            )
            ok_imm = _arrays_unchanged(raw, snap)
            bnd_checks.append(
                {
                    "name": f"boundary_{cname}",
                    "passed": bool(ok_v and ok_imm),
                    "detail": f"valid={msg_v}, immutable={ok_imm}",
                }
            )
        except Exception as exc:
            bnd_checks.append(
                {
                    "name": f"boundary_{cname}",
                    "passed": False,
                    "detail": f"exception={type(exc).__name__}: {exc}",
                }
            )
    add_family("boundary_and_validity", True, bnd_checks)

    # ------------------------------------------------------------------
    # Families 4-7: Scored Regimes 1..4 (1792 + 896 + 896 + 896 = 4480 trees)
    # ------------------------------------------------------------------
    regime_means: dict[int, np.ndarray] = {}
    any_nonzero_shift = False
    any_positive_occ = False
    metrics_summary: dict[str, Any] = {}
    eval_aborted = False

    for reg in (1, 2, 3, 4):
        n_cases = REGIME_COUNTS[reg]
        seed_base = REGIME_SEED_BASES[reg]
        loss_sum = np.zeros(6, dtype=np.float64)
        reg_checks: list[dict[str, Any]] = []
        valid_failures = 0
        first_fail_msg = ""
        completed = 0

        for k in range(n_cases):
            # Guard wall-time softly inside Python so we still write results cleanly
            if time.perf_counter() - t0 > MAX_WALL_SEC - 5.0:
                eval_aborted = True
                first_fail_msg = f"wall_time_budget_exceeded_at_regime_{reg}_case_{k}"
                break
            raw, truth = generate_case(seed_base + k, reg)
            try:
                d_hat, f_hat = pipeline_mod.solve(raw)
                ok_v, msg_v = _validate_single_output(
                    d_hat, f_hat, raw, truth["blocks"], truth["r0_target"], pipeline_mod
                )
                if not ok_v:
                    valid_failures += 1
                    if not first_fail_msg:
                        first_fail_msg = f"case {k}: {msg_v}"
                    continue

                if np.any(d_hat != 0):
                    any_nonzero_shift = True
                if float(np.max(f_hat)) > 0.0:
                    any_positive_occ = True

                losses, _, _ = compute_case_losses(
                    d_hat,
                    f_hat,
                    truth["d"],
                    truth["f"],
                    raw["parent"],
                    raw["level"],
                    truth["r0_target"],
                    raw["spacing"],
                )
                loss_sum += losses
                completed += 1
            except Exception as exc:
                valid_failures += 1
                if not first_fail_msg:
                    first_fail_msg = f"case {k}: {type(exc).__name__}: {exc}"
                if valid_failures >= 5:
                    break

        reg_checks.append(
            {
                "name": f"regime_{reg}_all_cases_valid",
                "passed": (completed == n_cases) and (valid_failures == 0),
                "detail": f"completed={completed}/{n_cases}, valid_failures={valid_failures}"
                + (f", first_err={first_fail_msg}" if first_fail_msg else ""),
            }
        )

        if completed == n_cases and valid_failures == 0:
            mean_vec = loss_sum / float(n_cases)
            regime_means[reg] = mean_vec
            ceil_vec = CEILINGS[reg]
            reg_metrics = {}
            for a_i, a_name in enumerate(AXIS_NAMES):
                val = float(mean_vec[a_i])
                lim = float(ceil_vec[a_i])
                ok_axis = val <= lim
                headroom_pct = 100.0 * (lim - val) / lim
                reg_metrics[a_name] = {
                    "value": val,
                    "ceiling": lim,
                    "passed": ok_axis,
                    "headroom_pct": round(headroom_pct, 2),
                }
                reg_checks.append(
                    {
                        "name": f"regime_{reg}_{a_name}",
                        "passed": ok_axis,
                        "detail": f"val={val:.6g} <= {lim:.6g} (headroom={headroom_pct:+.2f}%)",
                    }
                )
            metrics_summary[f"regime_{reg}"] = reg_metrics
        else:
            for a_name in AXIS_NAMES:
                reg_checks.append(
                    {
                        "name": f"regime_{reg}_{a_name}",
                        "passed": False,
                        "detail": f"incomplete_regime ({completed}/{n_cases})",
                    }
                )

        add_family(
            REGIME_LABELS[reg],
            completed == n_cases and valid_failures == 0,
            reg_checks,
            extra={"cases_evaluated": completed, "cases_expected": n_cases},
        )
        if eval_aborted:
            break

    # ------------------------------------------------------------------
    # Family 8: Pooled SLA, non-triviality, post-eval integrity, resource budget
    # ------------------------------------------------------------------
    pool_checks: list[dict[str, Any]] = []
    if len(regime_means) == 4:
        pooled_vec = sum(regime_means[r] for r in (1, 2, 3, 4)) / 4.0
        pool_ceil = CEILINGS["pooled"]
        pool_metrics = {}
        for a_i, a_name in enumerate(AXIS_NAMES):
            val = float(pooled_vec[a_i])
            lim = float(pool_ceil[a_i])
            ok_axis = val <= lim
            headroom_pct = 100.0 * (lim - val) / lim
            pool_metrics[a_name] = {
                "value": val,
                "ceiling": lim,
                "passed": ok_axis,
                "headroom_pct": round(headroom_pct, 2),
            }
            pool_checks.append(
                {
                    "name": f"pooled_{a_name}",
                    "passed": ok_axis,
                    "detail": f"val={val:.6g} <= {lim:.6g} (headroom={headroom_pct:+.2f}%)",
                }
            )
        metrics_summary["pooled"] = pool_metrics
    else:
        for a_name in AXIS_NAMES:
            pool_checks.append(
                {"name": f"pooled_{a_name}", "passed": False, "detail": "missing_regimes"}
            )

    pool_checks.append(
        {
            "name": "nontrivial_nonzero_shift",
            "passed": any_nonzero_shift,
            "detail": f"any_nonzero_shift={any_nonzero_shift}",
        }
    )
    pool_checks.append(
        {
            "name": "nontrivial_positive_occupancy",
            "passed": any_positive_occ,
            "detail": f"any_positive_occ={any_positive_occ}",
        }
    )

    # Post-evaluation runtime binding integrity check
    if ref_sigs is not None:
        post_ok, post_checks = check_runtime_bindings(
            pipeline_mod, vng_mod, scores_mod, ref_sigs, phase="post_eval"
        )
        pool_checks.extend(post_checks)

    elapsed = time.perf_counter() - t0
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    pool_checks.append(
        {
            "name": "budget_peak_rss_kib",
            "passed": peak_rss_kib <= MAX_RSS_KIB,
            "detail": f"peak_rss_kib={peak_rss_kib} <= {MAX_RSS_KIB}",
        }
    )
    pool_checks.append(
        {
            "name": "budget_wall_sec",
            "passed": elapsed <= MAX_WALL_SEC,
            "detail": f"elapsed_sec={elapsed:.2f} <= {MAX_WALL_SEC:.1f}",
        }
    )

    add_family("pooled_and_resource_budget", True, pool_checks)

    _finalize(out_dir, families, cases_log, metrics_summary, t0)
    return 0


def _finalize(
    out_dir: pathlib.Path,
    families: dict[str, dict[str, Any]],
    cases_log: list[dict[str, Any]],
    metrics_summary: dict[str, Any],
    t0: float,
) -> None:
    elapsed = time.perf_counter() - t0
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["passed"])
    n_fail = total - n_pass
    all_passed = (total > 0) and (n_fail == 0) and all(f["passed"] for f in families.values())
    reward = 1.0 if all_passed else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "budget": {
            "elapsed_sec": round(elapsed, 3),
            "max_wall_sec": MAX_WALL_SEC,
            "peak_rss_kib": peak_rss_kib,
            "max_rss_kib": MAX_RSS_KIB,
        },
        "cases": cases_log,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        out_dir = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("/logs/verifier")
        out_dir.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_crash": {"passed": False, "total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_crash", "name": "unhandled_exception", "passed": False, "detail": tb}],
        }
        (out_dir / "results.json").write_text(json.dumps(fallback, indent=2) + "\n", encoding="utf-8")
        (out_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
        sys.exit(0)
