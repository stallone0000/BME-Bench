"""Independent hidden verifier for the camera replay trajectory planning task."""
import argparse
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from workloads import (
    CLIPS_PER_REGIME,
    HOME,
    POOLED_LIMITS,
    REGIME_LIMITS,
    REGIMES,
    aggregate_metrics,
    evaluate_clip,
    fk_cam_batch,
    generate_clip,
)

IMMUTABLE_FULL_HASHES = {
    "arm.py": "ed6b87e231fd16573c5a5425d0fb6d7e65ff2b0edb62fb2e054b0cde21b10961",
    "geometry.py": "47567540b2728aabeb33aaf4dc80dc1f8be1df4fbf4d354108ac225df0db8e73",
}
IMMUTABLE_PREFIXES = {
    "costComputation.py": (
        3062,
        "a7d2eca52940d28e6d93c43d250f77344429a7318aae744d8e4292e33957618b",
    ),
    "solverSimulator.py": (
        1191,
        "2f727777c5170bd88b500df53346ea79b32a7e0093b049263ccfc7f66bbb0ee3",
    ),
}
MAX_MEMORY_MIB = 3072.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_kb = max(rss_kb, float(line.split()[1]))
                    break
    except OSError:
        pass
    return rss_kb / 1024.0


def _copy_obs(obs):
    return {
        "tool": np.array(obs["tool"], dtype=np.float64, copy=True),
        "fix": np.array(obs["fix"], dtype=np.float64, copy=True),
        "box": np.array(obs["box"], dtype=np.float64, copy=True),
    }


def _make_smoke_obs():
    T = fk_cam_batch(HOME)
    p = T[:3, 3] + 0.11 * T[:3, 2]
    tool = np.eye(4)
    tool[:3, :3] = T[:3, [0, 2, 1]] * [1.0, -1.0, 1.0]
    tool[:3, 3] = p - 0.033 * tool[:3, 2]
    return {
        "tool": np.tile(tool, (6, 1, 1)),
        "fix": np.tile(np.r_[p, -T[:3, 2]], (6, 1)),
        "box": np.array([[-0.02, -0.035, -0.08], [0.02, 0.08, 0.02]], dtype=np.float64),
    }


def _check_static_immutability(workspace: Path):
    errors = []
    for fname, expected in IMMUTABLE_FULL_HASHES.items():
        fpath = workspace / fname
        if not fpath.is_file():
            errors.append(f"missing {fname}")
            continue
        got = _sha256_bytes(fpath.read_bytes())
        if got != expected:
            errors.append(f"{fname} modified (sha256 mismatch)")

    for fname, (plen, expected) in IMMUTABLE_PREFIXES.items():
        fpath = workspace / fname
        if not fpath.is_file():
            errors.append(f"missing {fname}")
            continue
        raw = fpath.read_bytes()
        if len(raw) < plen:
            errors.append(f"{fname} truncated before editable marker")
            continue
        got = _sha256_bytes(raw[:plen])
        if got != expected:
            errors.append(f"{fname} immutable prefix or marker modified")
    return errors


def _validate_estimate_output(est, n):
    arr = np.asarray(est)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        return "estimate non-real numeric dtype"
    arr = arr.astype(np.float64, copy=False)
    if arr.shape != (n, 6) or not np.isfinite(arr).all():
        return f"estimate invalid shape/finite: {arr.shape}"
    norms = np.linalg.norm(arr[:, 3:], axis=1)
    if float(np.max(np.abs(norms - 1.0))) > 1e-6:
        return "estimate normal norm outside 1e-6 of 1"
    if float(np.max(np.abs(arr[:, 5]))) >= 0.9999:
        return "estimate normal |n_z| >= 0.9999"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    workspace = Path(args.workspace)
    stage = Path(args.stage)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}

    def add_case(family, case_id, passed, detail=None):
        entry = {"family": family, "id": case_id, "pass": bool(passed)}
        if detail is not None:
            entry["detail"] = detail
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_write(extra_meta=None):
        total = len(cases)
        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            "peak_rss_mib": round(_peak_rss_mib(), 2),
            "families": families,
            "cases": cases,
        }
        if extra_meta:
            payload.update(extra_meta)
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(
            f"[verifier] reward={reward:.1f} pass={n_pass}/{total} "
            f"elapsed={payload['elapsed_sec']}s rss={payload['peak_rss_mib']}MiB"
        )

    # 1. Static immutability check
    imm_errors = _check_static_immutability(workspace)
    add_case(
        "integrity_and_contract",
        "static_immutability",
        len(imm_errors) == 0,
        {"errors": imm_errors} if imm_errors else None,
    )
    if imm_errors:
        finalize_and_write({"abort_reason": "static_immutability_failed"})
        return

    # 2. Isolated staging of ONLY the 4 allowed modules
    stage.mkdir(parents=True, exist_ok=True)
    for fname in ("arm.py", "geometry.py", "costComputation.py", "solverSimulator.py"):
        shutil.copy2(workspace / fname, stage / fname)
    initial_stage_files = sorted(p.name for p in stage.iterdir())

    os.chdir(stage)
    sys.path.insert(0, str(stage))

    try:
        arm_mod = importlib.import_module("arm")
        geom_mod = importlib.import_module("geometry")
        cost_mod = importlib.import_module("costComputation")
        solver_mod = importlib.import_module("solverSimulator")
    except Exception as exc:
        add_case(
            "integrity_and_contract",
            "isolated_import",
            False,
            {"error": f"{type(exc).__name__}: {exc}"},
        )
        finalize_and_write({"abort_reason": "import_failed"})
        return

    # Snapshot fixed function code objects to verify zero runtime monkey-patching
    fixed_codes = {
        "Arm.fk_prograsp_420093": arm_mod.Arm.fk_prograsp_420093.__code__,
        "camera": arm_mod.camera.__code__,
        "orient_camera": geom_mod.orient_camera.__code__,
        "TrackingCost.__init__": cost_mod.TrackingCost.__init__.__code__,
        "TrackingCost.initializeConditions": cost_mod.TrackingCost.initializeConditions.__code__,
        "TrackingCost.computeCost": cost_mod.TrackingCost.computeCost.__code__,
        "Replay.stepSimulator": solver_mod.Replay.stepSimulator.__code__,
    }
    # Verify code objects came from staged files (not hijacked)
    code_ok = True
    code_err = []
    for k, co in fixed_codes.items():
        if not Path(co.co_filename).resolve().is_relative_to(stage.resolve()):
            code_ok = False
            code_err.append(f"{k} loaded from unexpected path {co.co_filename}")
    add_case(
        "integrity_and_contract",
        "isolated_import_and_fixed_code",
        code_ok,
        {"errors": code_err} if code_err else None,
    )
    if not code_ok:
        finalize_and_write({"abort_reason": "fixed_code_check_failed"})
        return

    Replay = solver_mod.Replay
    TrackingCost = cost_mod.TrackingCost

    # 3. Smoke interface check (N=6) + direct estimate() verification
    try:
        smoke_obs = _make_smoke_obs()
        est_smoke = TrackingCost().estimate(_copy_obs(smoke_obs))
        est_err = _validate_estimate_output(est_smoke, 6)
        q_smoke = np.asarray(Replay().stepSimulator(_copy_obs(smoke_obs)))
        q_ok = (
            q_smoke.dtype != np.bool_
            and np.issubdtype(q_smoke.dtype, np.number)
            and not np.iscomplexobj(q_smoke)
            and q_smoke.shape == (6, 6)
            and bool(np.isfinite(q_smoke).all())
        )
        add_case(
            "integrity_and_contract",
            "smoke_interface_n6",
            (est_err is None) and q_ok,
            {"est_err": est_err, "q_shape": list(q_smoke.shape), "q_ok": q_ok},
        )
        if est_err is not None or not q_ok:
            finalize_and_write({"abort_reason": "smoke_interface_failed"})
            return
    except Exception as exc:
        add_case(
            "integrity_and_contract",
            "smoke_interface_n6",
            False,
            {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-800:]},
        )
        finalize_and_write({"abort_reason": "smoke_exception"})
        return

    # 4. Run all 13 hidden regimes x 16 clips = 208 clips
    all_evals = []
    probe_clips = {}  # (r_idx, c_idx) -> (obs, q_out) for order-independence check
    probe_keys = {(0, 0), (1, 3), (5, 7), (12, 11)}
    regime_metrics = {}
    est_spot_ok = True
    est_spot_err = None

    for r_idx, r_name in enumerate(REGIMES):
        reg_evals = []
        reg_all_guards_ok = True
        for c_idx in range(CLIPS_PER_REGIME):
            obs, truth = generate_clip(r_idx, c_idx)
            cid = f"{r_name}_clip{c_idx:02d}"
            try:
                if (r_idx, c_idx) in probe_keys:
                    est_chk = TrackingCost().estimate(_copy_obs(obs))
                    ee = _validate_estimate_output(est_chk, len(truth["f"]))
                    if ee is not None:
                        est_spot_ok = False
                        est_spot_err = f"{cid}: {ee}"
                q_out = Replay().stepSimulator(_copy_obs(obs))
                res = evaluate_clip(q_out, truth)
            except Exception as exc:
                res = {
                    "ok": False,
                    "violations": {"exception": f"{type(exc).__name__}: {exc}"},
                }

            if (r_idx, c_idx) in probe_keys and res.get("ok") is not None and "aim_deg" in res:
                probe_clips[(r_idx, c_idx)] = (obs, np.asarray(q_out, dtype=np.float64).copy())

            if res["ok"]:
                add_case(r_name, cid, True)
            else:
                reg_all_guards_ok = False
                add_case(r_name, cid, False, {"violations": res["violations"]})

            if "aim_deg" in res:
                reg_evals.append(res)
                all_evals.append(res)

        if len(reg_evals) == CLIPS_PER_REGIME:
            rm = aggregate_metrics(reg_evals)
            regime_metrics[r_name] = rm
            failed_axes = {
                k: {"value": round(rm[k], 6), "limit": REGIME_LIMITS[k]}
                for k in REGIME_LIMITS
                if rm[k] > REGIME_LIMITS[k]
            }
            add_case(
                r_name,
                f"{r_name}_sla",
                len(failed_axes) == 0 and reg_all_guards_ok,
                {
                    "metrics": {k: round(v, 6) for k, v in rm.items()},
                    "limits": REGIME_LIMITS,
                    "failed_axes": failed_axes,
                },
            )
        else:
            add_case(
                r_name,
                f"{r_name}_sla",
                False,
                {"error": f"only {len(reg_evals)}/{CLIPS_PER_REGIME} valid outputs"},
            )

    # 5. Pooled SLA across all 23,296 endpoint samples
    pooled_metrics = None
    if len(all_evals) == len(REGIMES) * CLIPS_PER_REGIME:
        pooled_metrics = aggregate_metrics(all_evals)
        for k, lim in POOLED_LIMITS.items():
            val = pooled_metrics[k]
            add_case(
                "pooled_sla",
                f"pooled_{k}",
                val <= lim,
                {"value": round(val, 6), "limit": lim, "headroom_pct": round(100.0 * (1.0 - val / lim), 2)},
            )
    else:
        for k, lim in POOLED_LIMITS.items():
            add_case("pooled_sla", f"pooled_{k}", False, {"error": "incomplete clip evaluations"})

    # 6. Post-run integrity checks: determinism & clip-order independence, no side effects,
    #    no runtime monkey-patching, estimate spot check, and memory budget
    add_case(
        "integrity_and_contract",
        "estimate_contract_spot_check",
        est_spot_ok,
        {"error": est_spot_err} if not est_spot_ok else None,
    )

    det_ok = True
    det_diff = 0.0
    det_err = None
    try:
        for key in reversed(sorted(probe_clips.keys())):
            obs_p, q_first = probe_clips[key]
            q_second = np.asarray(Replay().stepSimulator(_copy_obs(obs_p)), dtype=np.float64)
            diff = float(np.max(np.abs(q_second - q_first)))
            det_diff = max(det_diff, diff)
            if diff > 1e-10:
                det_ok = False
        if len(probe_clips) < len(probe_keys):
            det_ok = False
            det_err = "missing probe outputs"
    except Exception as exc:
        det_ok = False
        det_err = f"{type(exc).__name__}: {exc}"
    add_case(
        "integrity_and_contract",
        "determinism_and_order_independence",
        det_ok,
        {"max_abs_diff": det_diff, "error": det_err},
    )

    # Check fixed methods weren't monkey-patched during execution & no extra files written
    post_codes = {
        "Arm.fk_prograsp_420093": arm_mod.Arm.fk_prograsp_420093.__code__,
        "camera": arm_mod.camera.__code__,
        "orient_camera": geom_mod.orient_camera.__code__,
        "TrackingCost.__init__": cost_mod.TrackingCost.__init__.__code__,
        "TrackingCost.initializeConditions": cost_mod.TrackingCost.initializeConditions.__code__,
        "TrackingCost.computeCost": cost_mod.TrackingCost.computeCost.__code__,
        "Replay.stepSimulator": solver_mod.Replay.stepSimulator.__code__,
    }
    tampered = [k for k in fixed_codes if post_codes[k] is not fixed_codes[k]]
    current_stage_files = sorted(p.name for p in stage.iterdir() if p.name != "__pycache__")
    extra_files = [f for f in current_stage_files if f not in initial_stage_files]
    add_case(
        "integrity_and_contract",
        "no_runtime_tamper_or_side_effects",
        len(tampered) == 0 and len(extra_files) == 0,
        {"tampered": tampered, "extra_files": extra_files},
    )

    rss_mib = _peak_rss_mib()
    add_case(
        "integrity_and_contract",
        "memory_budget_3gib",
        rss_mib <= MAX_MEMORY_MIB,
        {"peak_rss_mib": round(rss_mib, 2), "limit_mib": MAX_MEMORY_MIB},
    )

    finalize_and_write(
        {
            "pooled_metrics": {k: round(v, 6) for k, v in pooled_metrics.items()} if pooled_metrics else None,
            "regime_metrics": {
                r: {k: round(v, 6) for k, v in m.items()} for r, m in regime_metrics.items()
            },
        }
    )


if __name__ == "__main__":
    main()
