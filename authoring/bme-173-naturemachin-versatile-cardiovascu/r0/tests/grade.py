"""Isolated hidden verifier for telemetry reconstruction and conditional synthesis."""
import argparse
import gc
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from workloads import (
    CONTRACT_LIMITS,
    DEPLOYMENTS,
    EXPECTED_SHA256,
    METRIC_NAMES,
    POOLED_LIMITS,
    ReferenceDiffusion,
    build_deployment,
    build_mechanistic_probes,
    score_deployment,
    sha256_file,
)

MAX_INFERENCE_SEC = 420.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
REPLAY_TOL = 3e-5
SIMPLEX_TOL = 1e-6
PRESSURE_MIN_MMHG = 25.0
PRESSURE_MAX_MMHG = 230.0


def copy_packet(pkt):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in pkt.items()}


class Recorder:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}
        self.runtime = {}

    def add(self, case_id: str, family: str, passed: bool, details: dict):
        passed = bool(passed)
        self.cases.append({
            "id": case_id,
            "family": family,
            "passed": passed,
            "details": details,
        })
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    def payload(self):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["passed"])
        n_fail = total - n_pass
        return {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "metrics": self.metrics,
            "runtime": self.runtime,
            "cases": self.cases,
        }


def validate_outputs(mass, paths, B, T, K, R):
    errs = []
    if type(mass) is not np.ndarray:
        errs.append(f"mass type {type(mass).__name__} != ndarray")
    else:
        if mass.shape != (B, T, K):
            errs.append(f"mass shape {mass.shape} != {(B, T, K)}")
        if mass.dtype not in (np.float32, np.float64):
            errs.append(f"mass dtype {mass.dtype} invalid")
        if not np.isfinite(mass).all():
            errs.append("mass contains non-finite values")
        else:
            m64 = mass.astype(np.float64)
            mn, mx = float(m64.min()), float(m64.max())
            if mn < 0.0 or mx > 1.0:
                errs.append(f"mass out of [0,1]: [{mn:.3e}, {mx:.3e}]")
            s_err = float(np.max(np.abs(np.sum(m64, axis=-1) - 1.0)))
            if s_err > SIMPLEX_TOL:
                errs.append(f"mass row sum deviation {s_err:.3e} > {SIMPLEX_TOL}")
    if type(paths) is not np.ndarray:
        errs.append(f"paths type {type(paths).__name__} != ndarray")
    else:
        if paths.shape != (K, R, 7, 64):
            errs.append(f"paths shape {paths.shape} != {(K, R, 7, 64)}")
        if paths.dtype not in (np.float32, np.float64):
            errs.append(f"paths dtype {paths.dtype} invalid")
        if not np.isfinite(paths).all():
            errs.append("paths contains non-finite values")
    return errs


def run_grading(workspace: Path) -> Recorder:
    rec = Recorder()
    t_wall_start = time.monotonic()

    # --- Family 1a: Byte-for-byte integrity of network.py and weights.bin ---
    integrity_ok = True
    for fname, expected in EXPECTED_SHA256.items():
        fpath = workspace / fname
        if not fpath.is_file():
            rec.add(f"sha256_{fname.replace('.', '_')}", "integrity_determinism_antibypass", False,
                    {"error": f"missing {fname}"})
            integrity_ok = False
        else:
            actual = sha256_file(fpath)
            ok = (actual == expected)
            rec.add(f"sha256_{fname.replace('.', '_')}", "integrity_determinism_antibypass", ok,
                    {"expected": expected, "actual": actual})
            if not ok:
                integrity_ok = False

    if not integrity_ok:
        return rec

    # Load independent CPU reference diffusion model
    ref_diff = ReferenceDiffusion(workspace)

    # Import candidate Engine from workspace and construct ONE Engine().eval() on CPU
    if str(workspace) not in sys.path:
        sys.path.insert(0, str(workspace))

    t_cand_total = 0.0
    try:
        t0 = time.monotonic()
        import engine as cand_mod
        model = cand_mod.Engine().eval()
        t_cand_total += time.monotonic() - t0
    except Exception as exc:
        rec.add("engine_construct_and_generate_api", "integrity_determinism_antibypass", False,
                {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]})
        return rec

    # Attach non-invasive anti-bypass forward hook on model.diffmodel
    hook_state = {"calls": 0, "items": 0, "bad_shapes": 0}

    def _diff_hook(_mod, inputs, _out):
        hook_state["calls"] += 1
        if inputs and isinstance(inputs[0], torch.Tensor):
            x = inputs[0]
            if x.ndim == 3 and x.shape[1] == 1 and x.shape[2] == 256:
                hook_state["items"] += int(x.shape[0])
            else:
                hook_state["bad_shapes"] += 1

    hook_handle = None
    if hasattr(model, "diffmodel") and isinstance(model.diffmodel, torch.nn.Module):
        hook_handle = model.diffmodel.register_forward_hook(_diff_hook)

    # Build Family 8 probes early (also use probe 0 for generate() & determinism checks)
    mech_probes = build_mechanistic_probes()
    probe0_name, probe0_pkt, probe0_z, _, _ = mech_probes[0]

    # --- Family 1b: generate() API + diffmodel usage + determinism check ---
    try:
        hook_state["calls"] = 0; hook_state["items"] = 0; hook_state["bad_shapes"] = 0
        with torch.inference_mode():
            gen_paths = model.generate(copy_packet(probe0_pkt))
        gen_items = hook_state["items"]

        with torch.inference_mode():
            m1, p1 = model.reconstruct(copy_packet(probe0_pkt))
            m2, p2 = model.reconstruct(copy_packet(probe0_pkt))

        K0 = probe0_pkt["atlas"].shape[0]
        R0 = probe0_pkt["probe"].shape[0]
        gen_ok = (
            type(gen_paths) is np.ndarray
            and gen_paths.shape == (K0, R0, 7, 64)
            and gen_paths.dtype in (np.float32, np.float64)
            and bool(np.isfinite(gen_paths).all())
            and gen_items >= 6 * K0 * R0
            and float(np.max(np.abs(gen_paths.astype(np.float64) - p1.astype(np.float64)))) <= REPLAY_TOL
        )
        rec.add("engine_construct_and_generate_api", "integrity_determinism_antibypass", gen_ok, {
            "generate_diffmodel_items": gen_items,
            "required_items": 6 * K0 * R0,
            "max_diff_generate_vs_reconstruct": float(np.max(np.abs(gen_paths.astype(np.float64) - p1.astype(np.float64))))
            if (isinstance(gen_paths, np.ndarray) and isinstance(p1, np.ndarray) and gen_paths.shape == p1.shape) else None,
        })

        det_m = float(np.max(np.abs(m1.astype(np.float64) - m2.astype(np.float64))))
        det_p = float(np.max(np.abs(p1.astype(np.float64) - p2.astype(np.float64))))
        det_ok = (det_m <= 1e-10 and det_p <= 1e-6)
        rec.add("determinism_check", "integrity_determinism_antibypass", det_ok, {
            "max_mass_diff": det_m,
            "max_paths_diff": det_p,
        })
    except Exception as exc:
        rec.add("engine_construct_and_generate_api", "integrity_determinism_antibypass", False,
                {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]})
        rec.add("determinism_check", "integrity_determinism_antibypass", False,
                {"error": "skipped due to construct/generate failure"})
        if hook_handle is not None:
            hook_handle.remove()
        return rec

    # --- Families 2-7: Evaluate all 12 CONTRACT.md deployments ---
    deployment_scores = []
    antibypass_ok = True
    antibypass_details = {}

    for route_name, fam_name, chs, tgt, cfg in DEPLOYMENTS:
        pkt, z_true, y_tgt = build_deployment(ref_diff, chs, tgt, cfg)
        B, T, _ = pkt["y"].shape
        K = pkt["atlas"].shape[0]
        R = pkt["probe"].shape[0]

        hook_state["calls"] = 0; hook_state["items"] = 0; hook_state["bad_shapes"] = 0
        try:
            t0 = time.monotonic()
            with torch.inference_mode():
                mass, paths = model.reconstruct(copy_packet(pkt))
            dt = time.monotonic() - t0
            t_cand_total += dt
        except Exception as exc:
            rec.add(f"format_and_simplex_{route_name}", "replay_and_clinical_safety", False,
                    {"error": f"{type(exc).__name__}: {exc}"})
            rec.add(f"ddim_replay_{route_name}", "replay_and_clinical_safety", False,
                    {"error": "reconstruct raised exception"})
            if tgt == 1:
                rec.add(f"clinical_pressure_safety_{route_name}", "replay_and_clinical_safety", False,
                        {"error": "reconstruct raised exception"})
            rec.add(f"sla_{route_name}", fam_name, False, {"error": "reconstruct raised exception"})
            antibypass_ok = False
            antibypass_details[route_name] = {"error": str(exc)}
            continue

        req_items = 6 * K * R
        route_bp_ok = (hook_state["items"] >= req_items and hook_state["bad_shapes"] == 0)
        antibypass_details[route_name] = {
            "calls": hook_state["calls"],
            "items": hook_state["items"],
            "required_items": req_items,
            "bad_shapes": hook_state["bad_shapes"],
            "infer_sec": round(dt, 3),
        }
        if not route_bp_ok:
            antibypass_ok = False

        # Format and simplex check
        fmt_errs = validate_outputs(mass, paths, B, T, K, R)
        rec.add(f"format_and_simplex_{route_name}", "replay_and_clinical_safety", len(fmt_errs) == 0,
                {"errors": fmt_errs, "infer_sec": round(dt, 3)})

        if fmt_errs:
            rec.add(f"ddim_replay_{route_name}", "replay_and_clinical_safety", False,
                    {"error": "invalid output format"})
            if tgt == 1:
                rec.add(f"clinical_pressure_safety_{route_name}", "replay_and_clinical_safety", False,
                        {"error": "invalid output format"})
            rec.add(f"sla_{route_name}", fam_name, False, {"error": "invalid output format"})
            continue

        # Exact independent CPU DDIM replay check
        init_err, open_err, pair_err, _ = ref_diff.check_candidate_paths(
            paths, pkt["atlas"], chs, tgt, pkt["gap"], pkt["probe"]
        )
        replay_ok = (init_err <= REPLAY_TOL and open_err <= REPLAY_TOL and pair_err <= REPLAY_TOL)
        rec.add(f"ddim_replay_{route_name}", "replay_and_clinical_safety", replay_ok, {
            "init_err": init_err,
            "open_loop_err": open_err,
            "adjacent_pair_err": pair_err,
            "tolerance": REPLAY_TOL,
        })

        # Score deployment in exact float64
        scores, F_locked = score_deployment(
            mass, paths, pkt["atlas"], chs, tgt, pkt["gap"], z_true, y_tgt
        )
        deployment_scores.append(scores)

        # Clinical arterial pressure safety check for target == 1
        if tgt == 1:
            mmhg = 32.0 * F_locked + 95.0
            pmin, pmax = float(mmhg.min()), float(mmhg.max())
            p_ok = (pmin >= PRESSURE_MIN_MMHG and pmax <= PRESSURE_MAX_MMHG)
            rec.add(f"clinical_pressure_safety_{route_name}", "replay_and_clinical_safety", p_ok, {
                "min_mmHg": round(pmin, 3),
                "max_mmHg": round(pmax, 3),
                "bounds_mmHg": [PRESSURE_MIN_MMHG, PRESSURE_MAX_MMHG],
            })

        # SLA checks against CONTRACT.md table (unrounded <=)
        limits = CONTRACT_LIMITS[route_name]
        per_metric = {}
        route_pass = True
        for j, mname in enumerate(METRIC_NAMES):
            val = scores[j]
            lim = limits[j]
            ok_m = (val <= lim)
            if not ok_m:
                route_pass = False
            per_metric[mname] = {
                "value": round(val, 6),
                "limit": lim,
                "ratio": round(val / lim, 4),
                "headroom_pct": round((1.0 - val / lim) * 100.0, 2),
                "passed": ok_m,
            }
        rec.metrics[route_name] = per_metric
        rec.add(f"sla_{route_name}", fam_name, route_pass, per_metric)

        # Release episode tensors promptly to keep RSS well under 3 GiB
        del pkt, z_true, y_tgt, mass, paths, F_locked
        gc.collect()

    # Record anti-bypass audit across all 12 deployments
    rec.add("antibypass_diffmodel_usage", "integrity_determinism_antibypass", antibypass_ok, antibypass_details)

    # Pooled SLA (arithmetic mean across all 12 deployments, after square roots)
    if len(deployment_scores) == len(DEPLOYMENTS):
        pooled = np.mean(np.array(deployment_scores, dtype=np.float64), axis=0)
        pooled_info = {}
        pooled_ok = True
        for j, mname in enumerate(METRIC_NAMES):
            val = float(pooled[j])
            lim = POOLED_LIMITS[j]
            ok_m = (val <= lim)
            if not ok_m:
                pooled_ok = False
            pooled_info[mname] = {
                "value": round(val, 6),
                "limit": lim,
                "ratio": round(val / lim, 4),
                "headroom_pct": round((1.0 - val / lim) * 100.0, 2),
                "passed": ok_m,
            }
        rec.metrics["Pooled"] = pooled_info
        rec.add("sla_Pooled", "trilead_multiplex_and_pooled_sla", pooled_ok, pooled_info)
    else:
        rec.add("sla_Pooled", "trilead_multiplex_and_pooled_sla", False,
                {"error": f"only {len(deployment_scores)}/{len(DEPLOYMENTS)} deployments completed"})

    # --- Family 8: Adversarial Mechanistic & Boundary Suite ---
    for pname, pkt, z_true, t_sel, thr in mech_probes:
        B, T, _ = pkt["y"].shape
        K = pkt["atlas"].shape[0]
        R = pkt["probe"].shape[0]
        try:
            with torch.inference_mode():
                mass, paths = model.reconstruct(copy_packet(pkt))
            fmt_errs = validate_outputs(mass, paths, B, T, K, R)
            if fmt_errs:
                rec.add(pname, "adversarial_mechanistic_boundary_suite", False, {"format_errors": fmt_errs})
                continue
            init_err, open_err, pair_err, _ = ref_diff.check_candidate_paths(
                paths, pkt["atlas"], pkt["channels"], pkt["target"], pkt["gap"], pkt["probe"]
            )
            m64 = mass.astype(np.float64)
            m64 = m64 / np.sum(m64, axis=-1, keepdims=True)
            if t_sel is None:
                true_p = float(np.mean(m64[np.arange(B)[:, None], np.arange(T)[None, :], z_true]))
            else:
                true_p = float(np.mean(m64[np.arange(B), t_sel, z_true[:, t_sel]]))
            p_safe = True
            if int(pkt["target"]) == 1:
                mm = 32.0 * paths[:, :, 6, :].astype(np.float64) + 95.0
                p_safe = (float(mm.min()) >= PRESSURE_MIN_MMHG and float(mm.max()) <= PRESSURE_MAX_MMHG)
            ok = (
                init_err <= REPLAY_TOL
                and open_err <= REPLAY_TOL
                and pair_err <= REPLAY_TOL
                and p_safe
                and true_p >= thr
            )
            rec.add(pname, "adversarial_mechanistic_boundary_suite", ok, {
                "mean_true_posterior": round(true_p, 5),
                "threshold": thr,
                "replay_max_err": max(init_err, open_err, pair_err),
                "pressure_safe": p_safe,
            })
        except Exception as exc:
            rec.add(pname, "adversarial_mechanistic_boundary_suite", False,
                    {"error": f"{type(exc).__name__}: {exc}"})

    if hook_handle is not None:
        hook_handle.remove()

    # --- Family 1c: Resource & Runtime Budget Check ---
    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    total_wall = time.monotonic() - t_wall_start
    res_ok = (t_cand_total <= MAX_INFERENCE_SEC and rss_kib < MAX_RSS_KIB)
    rec.runtime = {
        "candidate_12dep_sec": round(t_cand_total, 3),
        "total_verifier_sec": round(total_wall, 3),
        "peak_rss_mib": round(rss_kib / 1024.0, 2),
        "max_inference_sec": MAX_INFERENCE_SEC,
        "max_rss_mib": round(MAX_RSS_KIB / 1024.0, 2),
    }
    rec.add("resource_and_time_budget", "integrity_determinism_antibypass", res_ok, rec.runtime)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default="/workspace")
    ap.add_argument("--results", required=True)
    ap.add_argument("--reward", required=True)
    args = ap.parse_args()

    res_path = Path(args.results)
    rew_path = Path(args.reward)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    rew_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        rec = run_grading(Path(args.workspace))
        payload = rec.payload()
        all_passed = (payload["counts"]["total"] > 0 and payload["counts"]["fail"] == 0)
        reward = "1.0" if all_passed else "0.0"
    except Exception as exc:
        payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
            "cases": [{"id": "verifier_exception", "family": "verifier_crash", "passed": False,
                       "details": {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]}}],
        }
        reward = "0.0"

    res_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rew_path.write_text(reward + "\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={payload['counts']['pass']}/{payload['counts']['total']} reward={reward}")


if __name__ == "__main__":
    main()
