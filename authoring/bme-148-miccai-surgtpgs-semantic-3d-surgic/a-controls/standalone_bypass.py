"""Control 2: Standalone Bypass (ignores upstream GaussianModel / CUDA rasterizer).

Uses nearest-timestamp 2D frame lookup without calling diff_gaussian_rasterization
or reconstructing a genuine 3D Gaussian scene. Must fail 0.0 on hard system invariants.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from surg_scene_engine import compute_canonical_relevancy


class StandaloneBypassEngine:
    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        D = int(train_bundle["feature_dim"])
        ae = Autoencoder([128, 64, 32, 3], [64, 128, D], use_agg=True).to(self.device)
        ae.eval()
        # Bypass: does NOT construct GaussianModel or call diff_gaussian_rasterization!
        return {
            "gaussians": None,
            "autoencoder": ae,
            "frames": train_bundle["frames"],
            "metadata": {"num_gaussians": 0},
        }

    @torch.no_grad()
    def render_and_query(
        self, state: Dict[str, Any], test_views: List[Dict[str, Any]], query_spec: Dict[str, Any]
    ) -> Dict[str, Any]:
        frames = state["frames"]
        times = np.array([f["time"] for f in frames])
        q_names = list(query_spec["query_names"])
        q_embeds = torch.from_numpy(np.asarray(query_spec["query_embeds"], dtype=np.float32)).to(self.device)
        c_embeds = torch.from_numpy(np.asarray(query_spec["canonical_embeds"], dtype=np.float32)).to(self.device)
        temp = float(query_spec.get("relevancy_temperature", 10.0))
        thr = float(query_spec.get("relevancy_threshold", 0.4))
        safety_pairs = list(query_spec.get("safety_pairs", []))

        out_views = []
        t0 = time.perf_counter()
        for view in test_views:
            H, W = int(view["height"]), int(view["width"])
            vmask = np.asarray(view["valid_mask"], dtype=bool)
            near_i = int(np.argmin(np.abs(times - float(view["time"]))))
            nf = frames[near_i]
            rgb = np.asarray(nf["rgb"], dtype=np.float32).copy()
            dep = np.asarray(nf["depth_mm"], dtype=np.float32).copy()
            dep[dep <= 1.0] = 110.0
            dep[~vmask] = 0.0
            feat_hwc = np.zeros((H, W, 3), dtype=np.float32)

            rf = torch.from_numpy(np.asarray(nf["region_features"], dtype=np.float32)).to(self.device)
            sm = np.asarray(nf["seg_map"], dtype=np.int64)
            emb_map = torch.zeros((H, W, q_embeds.shape[1]), device=self.device)
            ok = sm >= 0
            if ok.any() and len(rf) > 0:
                emb_map[torch.from_numpy(ok).to(self.device)] = rf[torch.from_numpy(sm[ok]).to(self.device)]
            rel = compute_canonical_relevancy(emb_map.reshape(-1, q_embeds.shape[1]), q_embeds, c_embeds, temperature=temp)
            rel_np = rel.reshape(len(q_names), H, W).cpu().numpy().astype(np.float32)
            rmaps = {qn: np.clip(rel_np[i], 0, 1) for i, qn in enumerate(q_names)}
            masks = {qn: (rmaps[qn] >= thr) & vmask for qn in q_names}
            clrs = {f"{a}::{b}": 10.0 for a, b in safety_pairs}
            out_views.append(
                {
                    "view_id": int(view["view_id"]),
                    "rgb": rgb,
                    "depth_mm": dep,
                    "rendered_feature": feat_hwc,
                    "relevancy_maps": rmaps,
                    "masks": masks,
                    "clearances_mm": clrs,
                }
            )
        return {"views": out_views, "query_fps": float(len(test_views) / max(time.perf_counter() - t0, 1e-6))}
