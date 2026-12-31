"""Independent adversarial hidden verifier for the EEG archive recovery task."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

# Ensure /workspace is on sys.path before loading candidate recorder
WORKSPACE = os.environ.get("VERIFIER_WORKSPACE", "/workspace")
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from ref_firmware import ORDER, REGIONS, ReferenceFirmware
from workloads import REGIME_SPECS, build_recording, generate_boundary_cases, generate_conformance_probes

OUT_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

LIMITS_MEAN = {"W": 0.130, "D": 0.666, "S": 0.0845, "B": 0.144, "Z": 0.0500}
MODERATE_IDS = {0, 2, 3, 6, 8}
STRESS_IDS = {1, 4, 5, 7, 9}
CONFORMANCE_TOL = 3e-5
CAR_TOL = 1e-6
MEM_LIMIT_KIB = 3 * 1024 * 1024  # 3 GiB


def regime_limits(rid: int) -> Dict[str, float]:
    if rid in MODERATE_IDS:
        return {"W": 0.119, "D": 0.760, "S": 0.113, "B": 0.131, "Z": 0.063}
    return {"W": 0.190, "D": 0.760, "S": 0.113, "B": 0.209, "Z": 0.063}


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    denom = b64.norm().item()
    if denom == 0.0:
        return float("inf") if a64.norm().item() > 0.0 else 0.0
    return (a64 - b64).norm().item() / denom


class RecorderAudit:
    def __init__(self):
        self.cases: List[Dict[str, Any]] = []
        self.families: Dict[str, Dict[str, Any]] = {}
        self.regime_metrics: Dict[str, Dict[str, float]] = {}

    def record(self, family: str, name: str, passed: bool, detail: Dict[str, Any]) -> None:
        self.cases.append({"family": family, "name": name, "pass": bool(passed), "detail": detail})
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize(self, elapsed_sec: float, peak_rss_kib: int, fatal_error: str | None = None) -> None:
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["pass"])
        n_fail = total - n_pass
        all_ok = (fatal_error is None) and (total > 0) and (n_fail == 0)

        summary: Dict[str, Any] = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
            "metrics": self.regime_metrics,
            "runtime_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        }
        if fatal_error is not None:
            summary["fatal_error"] = fatal_error

        (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (OUT_DIR / "reward.txt").write_text("1.0\n" if all_ok else "0.0\n", encoding="utf-8")


def attach_execution_hooks(model: nn.Module) -> Tuple[Dict[str, int], List[Any]]:
    counts = {
        "patch_embedding": 0,
        "TemEmbedEEGLayer": 0,
        "BrainEmbedEEGLayer": 0,
        "encoder_layer_0": 0,
        "encoder_layer_1": 0,
        "proj_out": 0,
    }
    handles = []

    def make_hook(key: str, target_mod: nn.Module):
        def _hook(mod, _inp, _out):
            if mod is target_mod:
                counts[key] += 1
        return _hook

    handles.append(model.patch_embedding.register_forward_hook(make_hook("patch_embedding", model.patch_embedding)))
    handles.append(model.TemEmbedEEGLayer.register_forward_hook(make_hook("TemEmbedEEGLayer", model.TemEmbedEEGLayer)))
    handles.append(model.BrainEmbedEEGLayer.register_forward_hook(make_hook("BrainEmbedEEGLayer", model.BrainEmbedEEGLayer)))
    handles.append(model.encoder.layers[0].register_forward_hook(make_hook("encoder_layer_0", model.encoder.layers[0])))
    handles.append(model.encoder.layers[1].register_forward_hook(make_hook("encoder_layer_1", model.encoder.layers[1])))
    handles.append(model.proj_out.register_forward_hook(make_hook("proj_out", model.proj_out)))
    return counts, handles


def verify_calibration_integrity(audit: RecorderAudit, cand_mod, cand_model, fw: ReferenceFirmware) -> bool:
    fam = "calibration_integrity"
    ref_model = fw.model

    # 1. Exact state_dict & parameter check
    ref_sd = ref_model.state_dict()
    cand_sd = cand_model.state_dict()
    ref_keys = list(ref_sd.keys())
    cand_keys = list(cand_sd.keys())
    keys_match = ref_keys == cand_keys
    tensors_match = keys_match and all(
        ref_sd[k].shape == cand_sd[k].shape
        and ref_sd[k].dtype == cand_sd[k].dtype
        and cand_sd[k].device.type == "cpu"
        and torch.equal(ref_sd[k], cand_sd[k])
        for k in ref_keys
    )
    audit.record(
        fam,
        "state_dict_exact_match",
        tensors_match,
        {"keys_match": keys_match, "num_ref_keys": len(ref_keys), "num_cand_keys": len(cand_keys)},
    )

    # 2. Eval mode, requires_grad=False, module hierarchy, wiring
    required_attrs = ["patch_embedding", "TemEmbedEEGLayer", "BrainEmbedEEGLayer", "encoder", "proj_out"]
    has_attrs = all(hasattr(cand_model, a) for a in required_attrs)
    n_layers_ok = has_attrs and hasattr(cand_model.encoder, "layers") and len(cand_model.encoder.layers) == 2
    eval_ok = (not cand_model.training) and all(not sub.training for sub in cand_model.modules())
    frozen_ok = all(not p.requires_grad for p in cand_model.parameters())
    wiring_ok = (
        getattr(cand_mod, "ORDER", None) == ORDER
        and getattr(cand_mod, "REGIONS", None) == REGIONS
        and list(getattr(cand_model, "sorted_indices", [])) == ORDER
        and list(getattr(cand_model, "brain_regions", [])) == REGIONS
        and getattr(cand_model, "area_config", None) == ref_model.area_config
    )
    gelu_ok = (
        n_layers_ok
        and all(getattr(layer, "activation", None) == torch.nn.functional.gelu for layer in cand_model.encoder.layers)
    )
    hierarchy_ok = has_attrs and n_layers_ok and eval_ok and frozen_ok and wiring_ok and gelu_ok
    audit.record(
        fam,
        "hierarchy_mode_wiring",
        hierarchy_ok,
        {
            "has_attrs": has_attrs,
            "n_layers_ok": n_layers_ok,
            "eval_ok": eval_ok,
            "frozen_ok": frozen_ok,
            "wiring_ok": wiring_ok,
            "gelu_ok": gelu_ok,
        },
    )

    # 3. Deterministic calibration repeatability
    cand_model_2 = cand_mod.calibrated()
    sd2 = cand_model_2.state_dict()
    det_ok = list(sd2.keys()) == cand_keys and all(torch.equal(cand_sd[k], sd2[k]) for k in cand_keys)
    audit.record(fam, "calibrated_deterministic", det_ok, {})

    return tensors_match and hierarchy_ok and det_ok


def verify_firmware_conformance(audit: RecorderAudit, cand_model, fw: ReferenceFirmware) -> None:
    fam = "firmware_conformance"
    probes = generate_conformance_probes()
    for p in probes:
        x = p["x"]
        mask = p["mask"]
        probe = p["probe"]
        ref_y, ref_g = fw.probe_output_and_grad(x, probe, mask=mask)

        try:
            x_req = x.detach().clone().requires_grad_(True)
            mask_arg = None if mask is None else mask.clone()
            with torch.enable_grad():
                cand_y = cand_model(x_req, mask=mask_arg)
                shape_dtype_ok = (
                    isinstance(cand_y, torch.Tensor)
                    and cand_y.device.type == "cpu"
                    and cand_y.dtype == torch.float32
                    and tuple(cand_y.shape) == tuple(x.shape)
                    and bool(cand_y.isfinite().all().item())
                )
                if not shape_dtype_ok:
                    audit.record(fam, p["name"], False, {"reason": "invalid_output_tensor"})
                    continue
                scalar = (cand_y * probe).sum()
                (cand_g,) = torch.autograd.grad(scalar, x_req)
        except Exception as exc:
            audit.record(fam, p["name"], False, {"error": f"{type(exc).__name__}: {exc}"})
            continue

        out_err = rel_l2(cand_y, ref_y)
        grad_finite = bool(cand_g.isfinite().all().item())
        grad_err = rel_l2(cand_g, ref_g) if grad_finite else float("inf")
        masked_grad_max = 0.0
        if mask is not None and bool(mask.any().item()):
            masked_grad_max = cand_g[mask].abs().max().item()

        passed = (
            grad_finite
            and out_err <= CONFORMANCE_TOL
            and grad_err <= CONFORMANCE_TOL
            and masked_grad_max == 0.0
        )
        audit.record(
            fam,
            p["name"],
            passed,
            {
                "N": p["N"],
                "out_rel_err": round(out_err, 8),
                "grad_rel_err": round(grad_err, 8),
                "masked_grad_max": masked_grad_max,
                "grad_finite": grad_finite,
            },
        )

    # Explicit None vs all-False equivalence check
    g = torch.Generator().manual_seed(4199)
    x_eq = 0.2 * torch.randn(1, 19, 6, 200, generator=g, dtype=torch.float32)
    false_mask = torch.zeros(1, 19, 6, dtype=torch.bool)
    with torch.no_grad():
        y_none = cand_model(x_eq.clone(), mask=None)
        y_false = cand_model(x_eq.clone(), mask=false_mask)
    eq_err = rel_l2(y_none, y_false)
    audit.record(fam, "none_equals_all_false_mask", eq_err <= CONFORMANCE_TOL, {"rel_err": round(eq_err, 8)})


def run_single_recovery_and_check_hard(
    audit: RecorderAudit,
    cand_model,
    fw: ReferenceFirmware,
    case: Dict,
    case_label: str,
    family_hard: str = "anti_bypass_and_hard_invariants",
) -> Tuple[bool, torch.Tensor | None, torch.Tensor | None, float]:
    counts, handles = attach_execution_hooks(cand_model)
    t0 = time.perf_counter()
    try:
        res = cand_model.recover(
            case["raw"].clone(),
            case["lost"].clone(),
            case["field"].clone(),
            case["spectrum"].clone(),
            case["envelope"].clone(),
            case["floor"].clone(),
            case["packet"].clone(),
            float(case["sigma"]),
        )
    except Exception as exc:
        for h in handles:
            h.remove()
        audit.record(family_hard, f"{case_label}_hard", False, {"error": f"{type(exc).__name__}: {exc}"})
        return False, None, None, time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    dt = time.perf_counter() - t0

    if not (isinstance(res, tuple) and len(res) == 2):
        audit.record(family_hard, f"{case_label}_hard", False, {"reason": "return_not_pair"})
        return False, None, None, dt

    restored, telemetry = res
    types_ok = (
        isinstance(restored, torch.Tensor)
        and isinstance(telemetry, torch.Tensor)
        and restored.device.type == "cpu"
        and telemetry.device.type == "cpu"
        and restored.dtype == torch.float32
        and telemetry.dtype == torch.float32
        and tuple(restored.shape) == tuple(case["raw"].shape)
        and tuple(telemetry.shape) == tuple(case["packet"].shape)
        and bool(restored.isfinite().all().item())
        and bool(telemetry.isfinite().all().item())
    )
    if not types_ok:
        audit.record(family_hard, f"{case_label}_hard", False, {"reason": "bad_tensor_type_shape_or_nonfinite"})
        return False, None, None, dt

    vis = ~case["lost"]
    vis_exact = bool(torch.equal(restored[vis], case["raw"][vis]))
    max_abs = float(restored.abs().max().item())
    amp_ok = max_abs <= 1.0
    car_max = float(restored.mean(dim=1).abs().max().item())
    car_ok = car_max <= CAR_TOL

    hooks_ok = (
        counts["patch_embedding"] >= 1
        and counts["TemEmbedEEGLayer"] >= 2
        and counts["BrainEmbedEEGLayer"] >= 2
        and counts["encoder_layer_0"] >= 1
        and counts["encoder_layer_1"] >= 1
        and counts["proj_out"] >= 1
    )

    with torch.no_grad():
        ref_telem = fw.forward(restored.detach())[..., :16]
    telem_err = rel_l2(telemetry, ref_telem)
    telem_ok = telem_err <= CONFORMANCE_TOL

    # Also verify candidate did not mutate weights or leave training mode enabled
    still_eval = (not cand_model.training) and all(not sub.training for sub in cand_model.modules())

    passed = vis_exact and amp_ok and car_ok and hooks_ok and telem_ok and still_eval
    audit.record(
        family_hard,
        f"{case_label}_hard",
        passed,
        {
            "vis_exact": vis_exact,
            "max_abs": round(max_abs, 6),
            "car_max": round(car_max, 9),
            "hooks": counts,
            "hooks_ok": hooks_ok,
            "telem_rel_err": round(telem_err, 8),
            "still_eval": still_eval,
            "elapsed_sec": round(dt, 3),
        },
    )
    return passed, restored.detach(), telemetry.detach(), dt


def main() -> int:
    t_start = time.perf_counter()
    torch.set_num_threads(1)
    audit = RecorderAudit()

    try:
        fw = ReferenceFirmware("/opt/factory.py")
        import recorder as cand_mod

        cand_model = cand_mod.calibrated()

        # Family 1: Calibration & architecture integrity
        integ_ok = verify_calibration_integrity(audit, cand_mod, cand_model, fw)
        if not integ_ok:
            # Still run conformance probes so report is informative, unless hooks would crash
            pass

        # Family 2: Firmware conformance (MUST run before recovery per CONTRACT.md)
        verify_firmware_conformance(audit, cand_model, fw)

        # Build the 10 hidden regimes
        regimes = [build_recording(spec, fw) for spec in REGIME_SPECS]

        # Run all 10 hidden regimes -> Family 3 (hard invariants + hooks) + Family 4 (moderate) + Family 5 (stress)
        all_metrics: List[Dict[str, float]] = []
        r5_first_restored = None
        r5_first_telem = None

        for case in regimes:
            rid = case["rid"]
            label = f"regime_{rid}_{case['name']}"
            hard_ok, restored, telemetry, dt = run_single_recovery_and_check_hard(
                audit, cand_model, fw, case, label, family_hard="anti_bypass_and_hard_invariants"
            )
            fam_reg = "regimes_moderate" if rid in MODERATE_IDS else "regimes_stress"
            if restored is None:
                audit.record(fam_reg, label, False, {"reason": "recovery_failed_hard"})
                continue

            if rid == 5:
                r5_first_restored = restored
                r5_first_telem = telemetry

            metrics = fw.evaluate_recovery_metrics(
                restored, case["complete"], case["lost"], case["intact_backup"]
            )
            all_metrics.append(metrics)
            limits = regime_limits(rid)
            failed_axes = [ax for ax in ("W", "D", "S", "B", "Z") if metrics[ax] > limits[ax]]
            audit.regime_metrics[label] = {
                **{k: round(v, 6) for k, v in metrics.items()},
                "N": case["N"],
                "K": case["K"],
                "elapsed_sec": round(dt, 3),
            }
            audit.record(
                fam_reg,
                label,
                hard_ok and (len(failed_axes) == 0),
                {
                    "metrics": {k: round(v, 6) for k, v in metrics.items()},
                    "limits": limits,
                    "failed_axes": failed_axes,
                },
            )

        # Determinism & statelessness replay check on shortest regime (regime 5, N=3)
        if r5_first_restored is not None:
            case5 = regimes[5]
            hard5_ok, r5_second, t5_second, _ = run_single_recovery_and_check_hard(
                audit, cand_model, fw, case5, "regime_5_determinism_replay", family_hard="anti_bypass_and_hard_invariants"
            )
            if r5_second is not None and t5_second is not None:
                diff_r = rel_l2(r5_second, r5_first_restored)
                diff_t = rel_l2(t5_second, r5_first_telem)
                audit.record(
                    "anti_bypass_and_hard_invariants",
                    "determinism_and_statelessness",
                    hard5_ok and diff_r <= 1e-5 and diff_t <= 1e-5,
                    {"restored_rel_diff": round(diff_r, 8), "telemetry_rel_diff": round(diff_t, 8)},
                )
            else:
                audit.record("anti_bypass_and_hard_invariants", "determinism_and_statelessness", False, {})

        # Family 6: Aggregate 10-regime arithmetic mean SLA
        if len(all_metrics) == 10:
            means = {ax: sum(m[ax] for m in all_metrics) / 10.0 for ax in ("W", "D", "S", "B", "Z")}
            headrooms = {
                ax: round((LIMITS_MEAN[ax] - means[ax]) / LIMITS_MEAN[ax] * 100.0, 2)
                for ax in ("W", "D", "S", "B", "Z")
            }
            audit.regime_metrics["mean_10_regimes"] = {k: round(v, 6) for k, v in means.items()}
            audit.regime_metrics["headroom_pct"] = headrooms
            for ax in ("W", "D", "S", "B", "Z"):
                audit.record(
                    "aggregate_sla",
                    f"mean_{ax}",
                    means[ax] <= LIMITS_MEAN[ax],
                    {
                        "mean": round(means[ax], 6),
                        "limit": LIMITS_MEAN[ax],
                        "headroom_pct": headrooms[ax],
                    },
                )
        else:
            audit.record(
                "aggregate_sla",
                "all_ten_regimes_completed",
                False,
                {"completed": len(all_metrics), "expected": 10},
            )

        # Family 7: Boundary support (N=2, K=4 extreme mask; N=2, K=40) & memory budget
        for bcase in generate_boundary_cases(fw):
            run_single_recovery_and_check_hard(
                audit, cand_model, fw, bcase, bcase["name"], family_hard="boundary_and_resource_budget"
            )

        # Final weight immutability check after all recoveries
        ref_sd = fw.model.state_dict()
        cand_sd = cand_model.state_dict()
        weights_intact = list(ref_sd.keys()) == list(cand_sd.keys()) and all(
            torch.equal(ref_sd[k], cand_sd[k]) for k in ref_sd
        )
        audit.record("boundary_and_resource_budget", "weights_unchanged_after_recovery", weights_intact, {})

        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        audit.record(
            "boundary_and_resource_budget",
            "memory_budget_under_3gib",
            peak_rss_kib <= MEM_LIMIT_KIB,
            {"peak_rss_mib": round(peak_rss_kib / 1024.0, 2), "limit_mib": 3072.0},
        )

        audit.finalize(time.perf_counter() - t_start, peak_rss_kib)
    except Exception:
        peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        audit.finalize(time.perf_counter() - t_start, peak_rss_kib, fatal_error=traceback.format_exc())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
