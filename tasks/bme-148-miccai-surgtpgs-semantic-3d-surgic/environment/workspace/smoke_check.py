"""Minimal public sanity smoke checker for SurgicalSceneEngine.

Verifies imports, native CUDA rasterizer execution, API output schema/dtypes,
Section 4.1 relevancy consistency with autoencoder.decode(rendered_feature), and basic
sanity on a single tiny clean scene (`smoke_data/smoke_scene.npz`).
Does NOT cover hidden adversarial clinical regimes or final passing thresholds.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")

import diff_gaussian_rasterization._C as rast_c
from scene.flexible_deform_model import GaussianModel
from surg_scene_engine import SurgicalSceneEngine


def load_smoke_bundle(smoke_dir: str):
    meta_path = os.path.join(smoke_dir, "smoke_meta.json")
    npz_path = os.path.join(smoke_dir, "smoke_scene.npz")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    data = np.load(npz_path)

    train_frames = []
    for i in range(meta["n_train"]):
        train_frames.append(
            {
                "frame_id": i,
                "time": float(meta["train_times"][i]),
                "R": data[f"train_R_{i}"],
                "T": data[f"train_T_{i}"],
                "K": data["K"],
                "FoVx": float(meta["FoVx"]),
                "FoVy": float(meta["FoVy"]),
                "rgb": data[f"train_rgb_{i}"],
                "depth_mm": data[f"train_depth_{i}"],
                "valid_mask": data["valid_mask"].astype(bool),
                "seg_map": data[f"train_seg_{i}"],
                "region_features": data[f"train_rf_{i}"],
            }
        )
    train_bundle = {
        "regime_name": meta["regime_name"],
        "height": int(meta["H"]),
        "width": int(meta["W"]),
        "feature_dim": int(meta["D"]),
        "depth_unit": "mm",
        "znear": float(meta["znear"]),
        "zfar": float(meta["zfar"]),
        "frames": train_frames,
    }

    test_views = []
    gt_views = []
    for i in range(meta["n_test"]):
        test_views.append(
            {
                "view_id": i,
                "time": float(meta["test_times"][i]),
                "height": int(meta["H"]),
                "width": int(meta["W"]),
                "R": data[f"test_R_{i}"],
                "T": data[f"test_T_{i}"],
                "K": data["K"],
                "FoVx": float(meta["FoVx"]),
                "FoVy": float(meta["FoVy"]),
                "znear": float(meta["znear"]),
                "zfar": float(meta["zfar"]),
                "valid_mask": data["valid_mask"].astype(bool),
            }
        )
        gt_views.append(
            {
                "rgb_clean": data[f"gt_rgb_{i}"],
                "depth_clean": data[f"gt_depth_{i}"],
                "cls_map": data[f"gt_cls_{i}"],
                "clearances_mm": meta["gt_clearances"][i],
            }
        )

    query_spec = {
        "query_names": meta["query_names"],
        "query_embeds": data["query_embeds"],
        "canonical_embeds": data["canonical_embeds"],
        "relevancy_temperature": float(meta["relevancy_temperature"]),
        "relevancy_threshold": float(meta["relevancy_threshold"]),
        "safety_pairs": [tuple(p) for p in meta["safety_pairs"]],
    }
    return train_bundle, test_views, query_spec, gt_views, meta


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: CUDA device is required.")
        return 1

    smoke_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_data")
    train_bundle, test_views, query_spec, gt_views, meta = load_smoke_bundle(smoke_dir)

    orig_fwd = rast_c.rasterize_gaussians
    orig_bwd = rast_c.rasterize_gaussians_backward
    cnt = {"fwd": 0, "bwd": 0}

    def h_fwd(*a, **kw):
        cnt["fwd"] += 1
        return orig_fwd(*a, **kw)

    def h_bwd(*a, **kw):
        cnt["bwd"] += 1
        return orig_bwd(*a, **kw)

    rast_c.rasterize_gaussians = h_fwd
    rast_c.rasterize_gaussians_backward = h_bwd

    try:
        t0 = time.perf_counter()
        engine = SurgicalSceneEngine(device="cuda", seed=42)
        state = engine.reconstruct_scene(train_bundle)
        fwd_tr, bwd_tr = cnt["fwd"], cnt["bwd"]
        assert isinstance(state, dict) and "gaussians" in state and "autoencoder" in state, "Missing state keys"
        assert isinstance(state["gaussians"], GaussianModel), "state['gaussians'] must be GaussianModel"
        n_pts = int(state["gaussians"].get_xyz.shape[0])
        assert 100 <= n_pts <= 60000, f"Gaussian count {n_pts} out of range [100, 60000]"
        assert fwd_tr >= 10 and bwd_tr >= 10, f"CUDA rasterizer not called in training (fwd={fwd_tr}, bwd={bwd_tr})"

        cnt["fwd"] = 0
        res = engine.render_and_query(state, test_views, query_spec)
        fwd_te = cnt["fwd"]
        assert fwd_te >= len(test_views), f"CUDA rasterizer not called in test rendering (fwd={fwd_te})"
        views = res["views"]
        assert len(views) == len(test_views), "Output view count mismatch"

        ae = state["autoencoder"]
        ae.eval()
        q_e = F.normalize(torch.from_numpy(query_spec["query_embeds"]).cuda(), dim=-1)
        c_e = F.normalize(torch.from_numpy(query_spec["canonical_embeds"]).cuda(), dim=-1)
        temp = query_spec["relevancy_temperature"]
        thr = query_spec["relevancy_threshold"]

        H, W = train_bundle["height"], train_bundle["width"]
        rmses, dmaes = [], []
        for pv, tv, gt in zip(views, test_views, gt_views):
            vm = tv["valid_mask"]
            rgb = np.asarray(pv["rgb"], dtype=np.float32)
            dep = np.asarray(pv["depth_mm"], dtype=np.float32)
            feat = np.asarray(pv["rendered_feature"], dtype=np.float32)
            assert rgb.shape == (H, W, 3) and dep.shape == (H, W) and feat.shape == (H, W, 3)
            assert np.isfinite(rgb).all() and np.isfinite(dep).all() and np.isfinite(feat).all()
            assert rgb.min() >= -1e-4 and rgb.max() <= 1.0 + 1e-4
            assert np.all(dep[vm] > 0.0), "depth_mm must be > 0 inside valid_mask"

            with torch.no_grad():
                dec = F.normalize(ae.decode(torch.from_numpy(feat).cuda().reshape(-1, 3)).float(), dim=-1)
                pos = torch.matmul(q_e, dec.T)
                neg = torch.matmul(c_e, dec.T).max(dim=0, keepdim=True).values
                exp_rel = torch.sigmoid(temp * (pos - neg)).reshape(len(query_spec["query_names"]), H, W).cpu().numpy()

            for qi, qn in enumerate(query_spec["query_names"]):
                rmap = np.asarray(pv["relevancy_maps"][qn], dtype=np.float32)
                msk = np.asarray(pv["masks"][qn], dtype=bool)
                diff = float(np.max(np.abs(rmap[vm] - exp_rel[qi][vm])))
                assert diff <= 2e-3, f"Relevancy mismatch for {qn}: max_diff={diff:.5f}"
                b = np.abs(rmap - thr) > 1e-5
                assert np.all(msk[b] == ((rmap >= thr) & vm)[b]), f"Mask mismatch for {qn}"
                assert not np.any(msk[~vm]), f"Mask True outside valid_mask for {qn}"

            for inst_n, anat_n in query_spec["safety_pairs"]:
                k = f"{inst_n}::{anat_n}"
                assert k in pv["clearances_mm"] and np.isfinite(pv["clearances_mm"][k]) and pv["clearances_mm"][k] >= 0.0

            rmses.append(float(np.sqrt(np.mean((rgb[vm] - gt["rgb_clean"][vm]) ** 2))))
            dmaes.append(float(np.mean(np.abs(dep[vm] - gt["depth_clean"][vm]))))

        elapsed = time.perf_counter() - t0
        print(
            f"SMOKE CHECK PASSED (schema + CUDA + Section 4.1 consistency): "
            f"N={n_pts}, RGB_RMSE={np.mean(rmses):.4f}, DepMAE={np.mean(dmaes):.2f}mm, "
            f"QueryFPS={res.get('query_fps', 0.0):.1f}, wall={elapsed:.2f}s"
        )
        return 0
    finally:
        rast_c.rasterize_gaussians = orig_fwd
        rast_c.rasterize_gaussians_backward = orig_bwd


if __name__ == "__main__":
    raise SystemExit(main())
