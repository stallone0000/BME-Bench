"""Authoring evaluation & verification harness for bme-148-miccai-surgtpgs-semantic-3d-surgic.

Computes exact competing BME axes, enforces real CUDA rasterizer & autoencoder
consistency invariants, checks peak VRAM/RSS, and verifies dual-lock pooled +
per-regime thresholds.
"""

from __future__ import annotations

import math
import os
import resource
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from surgical_sim import RegimeSpec, SurgicalScenePhantom, get_hidden_regime_specs


def _compute_rgb_rmse(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    m = mask.astype(bool)
    if not m.any():
        return 1.0
    diff = pred[m] - gt[m]
    return float(math.sqrt(float(np.mean(diff * diff))))


def _compute_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    rmse = _compute_rgb_rmse(pred, gt, mask)
    if rmse <= 1e-6:
        return 60.0
    return float(20.0 * math.log10(1.0 / rmse))


# Calibrated Dual-Lock Pareto Thresholds (17%-24% honest oracle headroom on dev & unseen seeds!)
THRESHOLDS = {
    "pooled_rgb_rmse_max": 0.0890,       # equiv PSNR >= 21.01 dB
    "pooled_depth_mae_mm_max": 2.25,
    "pooled_macro_miou_min": 0.640,
    "pooled_critical_miou_min": 0.560,
    "pooled_clearance_mae_mm_max": 3.30,
    "max_regime_rgb_rmse_max": 0.1160,   # equiv worst-regime PSNR >= 18.71 dB
    "max_regime_depth_mae_mm_max": 2.85,
    "min_regime_macro_miou_min": 0.560,
    "min_regime_critical_miou_min": 0.490,
    "max_regime_clearance_mae_mm_max": 4.75,
    "min_query_fps_min": 40.0,
    "peak_vram_mb_max": 1536.0,
    "peak_rss_mb_max": 3072.0,
}


def check_dual_lock_pass(summary: Dict[str, Any], thresholds: Dict[str, float] = THRESHOLDS) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if summary.get("hard_failures"):
        reasons.extend([f"HARD: {m}" for m in summary["hard_failures"]])
    if summary.get("n_completed", 0) != summary.get("n_total", 0):
        reasons.append(f"incomplete regimes: {summary.get('n_completed')}/{summary.get('n_total')}")
        return False, reasons

    checks = [
        ("pooled_rgb_rmse", summary["pooled_rgb_rmse"] <= thresholds["pooled_rgb_rmse_max"], f"{summary['pooled_rgb_rmse']:.4f} <= {thresholds['pooled_rgb_rmse_max']:.4f}"),
        ("pooled_depth_mae_mm", summary["pooled_depth_mae_mm"] <= thresholds["pooled_depth_mae_mm_max"], f"{summary['pooled_depth_mae_mm']:.3f} <= {thresholds['pooled_depth_mae_mm_max']:.3f}"),
        ("pooled_macro_miou", summary["pooled_macro_miou"] >= thresholds["pooled_macro_miou_min"], f"{summary['pooled_macro_miou']:.4f} >= {thresholds['pooled_macro_miou_min']:.4f}"),
        ("pooled_critical_miou", summary["pooled_critical_miou"] >= thresholds["pooled_critical_miou_min"], f"{summary['pooled_critical_miou']:.4f} >= {thresholds['pooled_critical_miou_min']:.4f}"),
        ("pooled_clearance_mae_mm", summary["pooled_clearance_mae_mm"] <= thresholds["pooled_clearance_mae_mm_max"], f"{summary['pooled_clearance_mae_mm']:.3f} <= {thresholds['pooled_clearance_mae_mm_max']:.3f}"),
        ("max_rgb_rmse", summary["max_rgb_rmse"] <= thresholds["max_regime_rgb_rmse_max"], f"{summary['max_rgb_rmse']:.4f} <= {thresholds['max_regime_rgb_rmse_max']:.4f}"),
        ("max_depth_mae_mm", summary["max_depth_mae_mm"] <= thresholds["max_regime_depth_mae_mm_max"], f"{summary['max_depth_mae_mm']:.3f} <= {thresholds['max_regime_depth_mae_mm_max']:.3f}"),
        ("min_macro_miou", summary["min_macro_miou"] >= thresholds["min_regime_macro_miou_min"], f"{summary['min_macro_miou']:.4f} >= {thresholds['min_regime_macro_miou_min']:.4f}"),
        ("min_critical_miou", summary["min_critical_miou"] >= thresholds["min_regime_critical_miou_min"], f"{summary['min_critical_miou']:.4f} >= {thresholds['min_regime_critical_miou_min']:.4f}"),
        ("max_clearance_mae_mm", summary["max_clearance_mae_mm"] <= thresholds["max_regime_clearance_mae_mm_max"], f"{summary['max_clearance_mae_mm']:.3f} <= {thresholds['max_regime_clearance_mae_mm_max']:.3f}"),
        ("min_query_fps", summary["min_query_fps"] >= thresholds["min_query_fps_min"], f"{summary['min_query_fps']:.1f} >= {thresholds['min_query_fps_min']:.1f}"),
        ("peak_vram_mb", summary["peak_vram_mb"] <= thresholds["peak_vram_mb_max"], f"{summary['peak_vram_mb']:.1f} <= {thresholds['peak_vram_mb_max']:.1f}"),
        ("peak_rss_mb", summary["peak_rss_mb"] <= thresholds["peak_rss_mb_max"], f"{summary['peak_rss_mb']:.1f} <= {thresholds['peak_rss_mb_max']:.1f}"),
    ]
    for name, ok, desc in checks:
        if not ok:
            reasons.append(f"FAIL {name}: {desc}")
    return len(reasons) == 0, reasons


def _compute_depth_mae(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    m = mask.astype(bool) & (gt > 1.0)
    if not m.any():
        return 100.0
    return float(np.mean(np.abs(pred[m] - gt[m])))


def _verify_relevancy_consistency(
    ae: torch.nn.Module,
    rendered_feature_hwc: np.ndarray,
    reported_rel_maps: Dict[str, np.ndarray],
    reported_masks: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    query_spec: Dict[str, Any],
    device: str = "cuda",
) -> Tuple[bool, str, float]:
    """Independently verify that relevancy_maps match ae.decode(rendered_feature) per Eq. (4),
    masks match (relevancy >= threshold) & valid_mask, and measure independent GPU query latency."""
    H, W, C = rendered_feature_hwc.shape
    if C != 3:
        return False, f"rendered_feature must have 3 channels, got {C}", 0.0
    if not np.isfinite(rendered_feature_hwc).all():
        return False, "rendered_feature contains NaN/Inf", 0.0

    q_names = query_spec["query_names"]
    q_embeds = F.normalize(
        torch.from_numpy(np.asarray(query_spec["query_embeds"], dtype=np.float32)).to(device),
        dim=-1,
    )
    c_embeds = F.normalize(
        torch.from_numpy(np.asarray(query_spec["canonical_embeds"], dtype=np.float32)).to(device),
        dim=-1,
    )
    temp = float(query_spec["relevancy_temperature"])
    thr = float(query_spec["relevancy_threshold"])

    feat_t = torch.from_numpy(rendered_feature_hwc.astype(np.float32)).to(device).reshape(-1, 3)

    ae.eval()
    with torch.no_grad():
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        decoded = ae.decode(feat_t)
        if decoded.ndim != 2 or decoded.shape[0] != H * W or decoded.shape[1] != q_embeds.shape[1]:
            return False, f"ae.decode returned bad shape {tuple(decoded.shape)}", 0.0
        if not torch.isfinite(decoded).all():
            return False, "ae.decode returned NaN/Inf", 0.0
        decoded_n = F.normalize(decoded.float(), dim=-1)
        pos_sim = torch.matmul(q_embeds, decoded_n.T)  # [Q, N]
        neg_sim = torch.matmul(c_embeds, decoded_n.T)  # [M, N]
        max_neg = neg_sim.max(dim=0, keepdim=True).values
        expected_rel = torch.sigmoid(temp * (pos_sim - max_neg)).reshape(len(q_names), H, W)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    exp_np = expected_rel.cpu().numpy()
    for qi, qn in enumerate(q_names):
        if qn not in reported_rel_maps or qn not in reported_masks:
            return False, f"missing query '{qn}' in relevancy_maps/masks", elapsed
        rmap = np.asarray(reported_rel_maps[qn], dtype=np.float32)
        msk = np.asarray(reported_masks[qn], dtype=bool)
        if rmap.shape != (H, W) or msk.shape != (H, W):
            return False, f"bad shape for query '{qn}'", elapsed
        if not np.isfinite(rmap).all():
            return False, f"NaN/Inf in relevancy_map for '{qn}'", elapsed
        if rmap.min() < -1e-4 or rmap.max() > 1.0 + 1e-4:
            return False, f"relevancy_map out of [0,1] for '{qn}'", elapsed
        # Check consistency with ae.decode(rendered_feature) inside valid_mask
        diff_max = float(np.max(np.abs(rmap[valid_mask] - exp_np[qi][valid_mask])))
        if diff_max > 2e-3:
            return (
                False,
                f"relevancy_map for '{qn}' inconsistent with ae.decode(rendered_feature) (max_diff={diff_max:.5f})",
                elapsed,
            )
        # Check mask strictly equals (rmap >= thr) & valid_mask (allowing tiny fp boundary eps 1e-5)
        boundary = np.abs(rmap - thr) > 1e-5
        expected_m = (rmap >= thr) & valid_mask
        if np.any(msk[boundary] != expected_m[boundary]):
            return False, f"mask for '{qn}' does not match (relevancy_map >= {thr}) & valid_mask", elapsed
        if np.any(msk[~valid_mask]):
            return False, f"mask for '{qn}' has True pixels outside valid_mask", elapsed

    return True, "ok", elapsed


def evaluate_engine_on_regimes(
    engine_cls,
    specs: List[RegimeSpec],
    device: str = "cuda",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run engine on all regimes, checking CUDA hooks, invariants, and all 5 competing axes."""
    import diff_gaussian_rasterization._C as rast_c
    from scene.flexible_deform_model import GaussianModel

    # Hook native CUDA rasterizer forward & backward to guarantee genuine 3DGS execution
    orig_fwd = rast_c.rasterize_gaussians
    orig_bwd = rast_c.rasterize_gaussians_backward
    counters = {"fwd": 0, "bwd": 0}

    def hooked_fwd(*args, **kwargs):
        counters["fwd"] += 1
        return orig_fwd(*args, **kwargs)

    def hooked_bwd(*args, **kwargs):
        counters["bwd"] += 1
        return orig_bwd(*args, **kwargs)

    rast_c.rasterize_gaussians = hooked_fwd
    rast_c.rasterize_gaussians_backward = hooked_bwd

    per_regime: List[Dict[str, Any]] = []
    hard_failures: List[str] = []
    total_wall = 0.0

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        for spec in specs:
            phantom = SurgicalScenePhantom(spec, device=device)
            train_bundle, test_views, query_spec, gt_test_views = phantom.generate_regime_data()

            # Build public query_spec (strip private evaluation keys!)
            public_query_spec = {
                "query_names": query_spec["query_names"],
                "query_embeds": query_spec["query_embeds"],
                "canonical_embeds": query_spec["canonical_embeds"],
                "relevancy_temperature": query_spec["relevancy_temperature"],
                "relevancy_threshold": query_spec["relevancy_threshold"],
                "safety_pairs": query_spec["safety_pairs"],
            }

            counters["fwd"] = 0
            counters["bwd"] = 0
            t_start = time.perf_counter()
            engine = engine_cls(device=device, seed=42)
            state = engine.reconstruct_scene(train_bundle)
            fwd_train = counters["fwd"]
            bwd_train = counters["bwd"]

            # Validate state structure & genuine upstream GaussianModel
            if not isinstance(state, dict) or "gaussians" not in state or "autoencoder" not in state:
                hard_failures.append(f"{spec.name}: state missing 'gaussians' or 'autoencoder'")
                continue
            gs = state["gaussians"]
            ae = state["autoencoder"]
            if not isinstance(gs, GaussianModel):
                hard_failures.append(f"{spec.name}: state['gaussians'] is not scene.flexible_deform_model.GaussianModel")
                continue
            n_pts = int(gs.get_xyz.shape[0])
            if not (100 <= n_pts <= 60000):
                hard_failures.append(f"{spec.name}: Gaussian count {n_pts} outside [100, 60000]")
                continue
            if not torch.isfinite(gs.get_xyz).all():
                hard_failures.append(f"{spec.name}: Gaussian _xyz contains NaN/Inf")
                continue
            if fwd_train < 10 or bwd_train < 10:
                hard_failures.append(
                    f"{spec.name}: CUDA rasterizer not used in training (fwd={fwd_train}, bwd={bwd_train})"
                )
                continue

            counters["fwd"] = 0
            counters["bwd"] = 0
            result = engine.render_and_query(state, test_views, public_query_spec)
            fwd_test = counters["fwd"]
            elapsed_regime = time.perf_counter() - t_start
            total_wall += elapsed_regime

            if fwd_test < len(test_views):
                hard_failures.append(
                    f"{spec.name}: CUDA rasterizer not used in test rendering (fwd={fwd_test} < {len(test_views)})"
                )
                continue

            pred_views = result.get("views", [])
            if len(pred_views) != len(test_views):
                hard_failures.append(f"{spec.name}: wrong number of output views")
                continue

            # Evaluate metrics across all test views
            psnrs = []
            rgb_rmses = []
            depth_maes = []
            clr_errs = []
            query_times = []

            q_names = query_spec["query_names"]
            name_to_cid = {v: k for k, v in query_spec["class_id_to_name"].items()}
            inter_by_cls = {qn: 0 for qn in q_names}
            union_by_cls = {qn: 0 for qn in q_names}
            regime_ok = True

            for pv, tv, gt in zip(pred_views, test_views, gt_test_views):
                H, W = tv["height"], tv["width"]
                vmask = gt["valid_mask"]
                rgb_p = np.asarray(pv["rgb"], dtype=np.float32)
                dep_p = np.asarray(pv["depth_mm"], dtype=np.float32)
                feat_p = np.asarray(pv["rendered_feature"], dtype=np.float32)

                if rgb_p.shape != (H, W, 3) or dep_p.shape != (H, W) or feat_p.shape != (H, W, 3):
                    hard_failures.append(f"{spec.name} v{tv['view_id']}: output shape mismatch")
                    regime_ok = False
                    break
                if not (np.isfinite(rgb_p).all() and np.isfinite(dep_p).all()):
                    hard_failures.append(f"{spec.name} v{tv['view_id']}: NaN/Inf in rgb or depth")
                    regime_ok = False
                    break
                if rgb_p.min() < -1e-4 or rgb_p.max() > 1.0 + 1e-4:
                    hard_failures.append(f"{spec.name} v{tv['view_id']}: rgb out of [0,1]")
                    regime_ok = False
                    break
                if np.any(dep_p[vmask] <= 0.0):
                    hard_failures.append(f"{spec.name} v{tv['view_id']}: non-positive depth inside valid_mask")
                    regime_ok = False
                    break

                ok_rel, msg_rel, q_sec = _verify_relevancy_consistency(
                    ae, feat_p, pv["relevancy_maps"], pv["masks"], vmask, public_query_spec, device=device
                )
                query_times.append(q_sec)
                if not ok_rel:
                    hard_failures.append(f"{spec.name} v{tv['view_id']}: {msg_rel}")
                    regime_ok = False
                    break

                psnrs.append(_compute_psnr(rgb_p, gt["rgb_clean"], vmask))
                rgb_rmses.append(_compute_rgb_rmse(rgb_p, gt["rgb_clean"], vmask))
                depth_maes.append(_compute_depth_mae(dep_p, gt["depth_clean"], vmask))

                # Accumulate pooled per-class intersection/union
                for qn in q_names:
                    cid = name_to_cid[qn]
                    gt_m = (gt["cls_map"] == cid) & vmask
                    pr_m = np.asarray(pv["masks"][qn], dtype=bool) & vmask
                    inter_by_cls[qn] += int(np.logical_and(gt_m, pr_m).sum())
                    union_by_cls[qn] += int(np.logical_or(gt_m, pr_m).sum())

                # Evaluate 3D safety clearances
                pred_clrs = pv.get("clearances_mm", {})
                for key, gt_d in gt["clearances_mm"].items():
                    if key not in pred_clrs:
                        hard_failures.append(f"{spec.name} v{tv['view_id']}: missing clearance '{key}'")
                        regime_ok = False
                        break
                    val = float(pred_clrs[key])
                    if not math.isfinite(val) or val < 0.0:
                        hard_failures.append(f"{spec.name} v{tv['view_id']}: invalid clearance {val} for '{key}'")
                        regime_ok = False
                        break
                    clr_errs.append(abs(val - gt_d))
                if not regime_ok:
                    break

            if not regime_ok:
                continue

            ious = {
                qn: (inter_by_cls[qn] / union_by_cls[qn] if union_by_cls[qn] > 0 else 1.0)
                for qn in q_names
            }
            macro_miou = float(np.mean(list(ious.values())))
            crit_list = [ious[c] for c in query_spec["critical_classes"] if c in ious]
            crit_miou = float(np.mean(crit_list)) if crit_list else macro_miou
            psnr_mean = float(np.mean(psnrs))
            rgb_rmse_mean = float(np.mean(rgb_rmses))
            depth_mae = float(np.mean(depth_maes))
            clr_mae = float(np.mean(clr_errs)) if clr_errs else 0.0
            q_fps = float(len(query_times) / max(sum(query_times), 1e-6))

            rec = {
                "regime": spec.name,
                "psnr": psnr_mean,
                "rgb_rmse": rgb_rmse_mean,
                "depth_mae_mm": depth_mae,
                "macro_miou": macro_miou,
                "critical_miou": crit_miou,
                "clearance_mae_mm": clr_mae,
                "query_fps": q_fps,
                "wall_s": elapsed_regime,
                "n_gaussians": n_pts,
                "per_class_iou": ious,
            }
            per_regime.append(rec)
            if verbose:
                print(
                    f"[{spec.name:34s}] RMSE={rgb_rmse_mean:.4f} ({psnr_mean:5.2f}dB)  DepMAE={depth_mae:4.2f}mm  "
                    f"mIoU={macro_miou:.3f}  CritIoU={crit_miou:.3f}  ClrMAE={clr_mae:4.2f}mm  "
                    f"FPS={q_fps:6.1f}  N={n_pts:5d}  t={elapsed_regime:4.1f}s",
                    flush=True,
                )
    finally:
        rast_c.rasterize_gaussians = orig_fwd
        rast_c.rasterize_gaussians_backward = orig_bwd

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / 1e6)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)

    if per_regime:
        summary = {
            "n_completed": len(per_regime),
            "n_total": len(specs),
            "hard_failures": hard_failures,
            "pooled_psnr": float(np.mean([r["psnr"] for r in per_regime])),
            "pooled_rgb_rmse": float(np.mean([r["rgb_rmse"] for r in per_regime])),
            "pooled_depth_mae_mm": float(np.mean([r["depth_mae_mm"] for r in per_regime])),
            "pooled_macro_miou": float(np.mean([r["macro_miou"] for r in per_regime])),
            "pooled_critical_miou": float(np.mean([r["critical_miou"] for r in per_regime])),
            "pooled_clearance_mae_mm": float(np.mean([r["clearance_mae_mm"] for r in per_regime])),
            "min_psnr": float(np.min([r["psnr"] for r in per_regime])),
            "max_rgb_rmse": float(np.max([r["rgb_rmse"] for r in per_regime])),
            "max_depth_mae_mm": float(np.max([r["depth_mae_mm"] for r in per_regime])),
            "min_macro_miou": float(np.min([r["macro_miou"] for r in per_regime])),
            "min_critical_miou": float(np.min([r["critical_miou"] for r in per_regime])),
            "max_clearance_mae_mm": float(np.max([r["clearance_mae_mm"] for r in per_regime])),
            "min_query_fps": float(np.min([r["query_fps"] for r in per_regime])),
            "total_wall_s": total_wall,
            "peak_vram_mb": peak_vram_mb,
            "peak_rss_mb": peak_rss_mb,
            "per_regime": per_regime,
        }
    else:
        summary = {
            "n_completed": 0,
            "n_total": len(specs),
            "hard_failures": hard_failures,
            "total_wall_s": total_wall,
            "peak_vram_mb": peak_vram_mb,
            "peak_rss_mb": peak_rss_mb,
            "per_regime": [],
        }
    return summary
