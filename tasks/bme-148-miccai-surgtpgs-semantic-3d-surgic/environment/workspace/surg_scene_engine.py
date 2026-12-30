"""Starter semantic 4D surgical scene reconstruction and text-query engine.

This starter skeleton wires up the upstream 3D Gaussian Splatting, flexible
deformation modeling, semantic autoencoder, and CUDA rasterization modules.
It provides a minimal unoptimized baseline intended to be replaced/upgraded
alongside fixes and extensions to the upstream modules in `scene/`,
`gaussian_renderer/`, `autoencoder/`, and `utils/`.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from gaussian_renderer import render_flow
from scene.cameras import Camera
from scene.flexible_deform_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import TV_loss, l1_loss, region_smooth_loss


def compute_canonical_relevancy(
    decoded_embeds: torch.Tensor,
    query_embeds: torch.Tensor,
    canonical_embeds: torch.Tensor,
    temperature: float = 10.0,
) -> torch.Tensor:
    """Compute canonical-phrase calibrated relevancy scores for each query.

    Args:
        decoded_embeds: Unit-normalized decoded pixel embeddings ``[N, D]``.
        query_embeds: Unit-normalized positive query embeddings ``[Q, D]``.
        canonical_embeds: Unit-normalized canonical negative embeddings ``[M, D]``.
        temperature: Pairwise softmax logit scaling factor (default ``10.0``).

    Returns:
        Tensor of shape ``[Q, N]`` with relevancy scores in ``[0, 1]``.
    """
    decoded_embeds = F.normalize(decoded_embeds.float(), dim=-1)
    query_embeds = F.normalize(query_embeds.float(), dim=-1)
    canonical_embeds = F.normalize(canonical_embeds.float(), dim=-1)

    pos_sim = torch.matmul(query_embeds, decoded_embeds.T)  # [Q, N]
    neg_sim = torch.matmul(canonical_embeds, decoded_embeds.T)  # [M, N]

    # Pairwise softmax between each positive query and every canonical negative,
    # taking the minimum across canonical negatives.
    # For each (q, m, n): exp(T * pos) / (exp(T * pos) + exp(T * neg))
    #                   = sigmoid(T * (pos - neg))
    # Minimizing over m is equivalent to taking max_m(neg_sim).
    max_neg = neg_sim.max(dim=0, keepdim=True).values  # [1, N]
    scores = torch.sigmoid(temperature * (pos_sim - max_neg))
    return scores


def make_camera(view: Dict[str, Any], device: str = "cuda") -> Camera:
    """Construct an upstream ``scene.cameras.Camera`` from a scene view dict."""
    H = int(view["height"])
    W = int(view["width"])
    if "rgb" in view and view["rgb"] is not None:
        rgb_np = np.asarray(view["rgb"], dtype=np.float32)
        image = torch.from_numpy(rgb_np).permute(2, 0, 1).contiguous()
    else:
        image = torch.zeros((3, H, W), dtype=torch.float32)

    if "depth_mm" in view and view["depth_mm"] is not None:
        depth = torch.from_numpy(np.asarray(view["depth_mm"], dtype=np.float32)).contiguous()
    else:
        depth = torch.zeros((H, W), dtype=torch.float32)

    valid_mask = np.asarray(view["valid_mask"], dtype=np.float32)
    mask = torch.from_numpy(valid_mask).unsqueeze(0).bool()

    return Camera(
        colmap_id=int(view.get("frame_id", view.get("view_id", 0))),
        R=np.asarray(view["R"], dtype=np.float32),
        T=np.asarray(view["T"], dtype=np.float32),
        FoVx=float(view["FoVx"]),
        FoVy=float(view["FoVy"]),
        image=image,
        depth=depth,
        mask=mask,
        gt_alpha_mask=None,
        image_name=str(view.get("frame_id", view.get("view_id", 0))),
        uid=int(view.get("frame_id", view.get("view_id", 0))),
        data_device=device,
        time=float(view["time"]),
        Znear=float(view.get("znear", 5.0)),
        Zfar=float(view.get("zfar", 300.0)),
        K=None,
        h=H,
        w=W,
    )


def _default_hyper_params() -> SimpleNamespace:
    return SimpleNamespace(
        ch_num=10,
        curve_num=17,
        init_param=0.01,
        include_feature=True,
        lang_in_ch=4,
        lang_out_ch_alpha=3,
        lang_out_ch_beta=3,
        slope=2.5,
    )


def _default_opt_params() -> SimpleNamespace:
    return SimpleNamespace(
        percent_dense=0.01,
        position_lr_init=0.001,
        position_lr_final=0.0001,
        position_lr_delay_mult=1.0,
        position_lr_max_steps=500,
        deformation_lr_init=0.001,
        deformation_lr_final=0.0001,
        deformation_lr_delay_mult=1.0,
        feature_lr=0.005,
        opacity_lr=0.05,
        scaling_lr=0.005,
        rotation_lr=0.002,
        language_feature_lr=0.005,
        language_net_lr=0.002,
        tv_weight_dep=0.01,
        tv_weight_img=0.001,
        tv_weight_lang=0.01,
    )


def _default_pipe_params() -> SimpleNamespace:
    return SimpleNamespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
    )


class SurgicalSceneEngine:
    """Minimal starter 4D semantic surgical Gaussian Splatting engine."""

    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def _seed_all(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _init_pcd_from_frame0(self, frame: Dict[str, Any], max_points: int = 1200) -> BasicPointCloud:
        H, W = frame["rgb"].shape[:2]
        depth = np.asarray(frame["depth_mm"], dtype=np.float32)
        valid = np.asarray(frame["valid_mask"], dtype=bool) & (depth > 1.0)
        K = np.asarray(frame["K"], dtype=np.float32)
        R = np.asarray(frame["R"], dtype=np.float32)
        T = np.asarray(frame["T"], dtype=np.float32)
        rgb = np.asarray(frame["rgb"], dtype=np.float32)

        ys, xs = np.where(valid)
        if len(xs) == 0:
            pts = np.zeros((100, 3), dtype=np.float32)
            pts[:, 2] = 100.0
            cols = np.full((100, 3), 0.5, dtype=np.float32)
            return BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))

        if len(xs) > max_points:
            idx = np.linspace(0, len(xs) - 1, max_points, dtype=np.int64)
            xs, ys = xs[idx], ys[idx]

        z = depth[ys, xs]
        x_cam = (xs.astype(np.float32) - K[0, 2]) / K[0, 0] * z
        y_cam = (ys.astype(np.float32) - K[1, 2]) / K[1, 1] * z
        p_cam = np.stack([x_cam, y_cam, z], axis=-1)
        # p_cam = R.T @ p_world + T  =>  p_world = R @ (p_cam - T)
        p_world = (p_cam - T[None, :]) @ R.T
        cols = rgb[ys, xs]
        return BasicPointCloud(points=p_world.astype(np.float32), colors=cols.astype(np.float32), normals=np.zeros_like(p_world, dtype=np.float32))

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        """Starter reconstruction: minimal autoencoder + 20 basic 3DGS steps."""
        self._seed_all()
        frames = train_bundle["frames"]
        H = int(train_bundle["height"])
        W = int(train_bundle["width"])
        D = int(train_bundle["feature_dim"])

        # 1. Starter semantic autoencoder (unbalanced, minimal epochs)
        ae = Autoencoder([256, 128, 64, 32, 3], [16, 32, 64, 128, 256, D], use_agg=True).to(self.device)
        all_feats = np.concatenate(
            [np.asarray(f["region_features"], dtype=np.float32) for f in frames if len(f["region_features"]) > 0],
            axis=0,
        )
        feat_tensor = torch.from_numpy(all_feats).to(self.device)
        ae_opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
        ae.train()
        for _ in range(30):
            ae_opt.zero_grad(set_to_none=True)
            recon = ae(feat_tensor)
            loss = F.mse_loss(recon, feat_tensor)
            loss.backward()
            ae_opt.step()
        ae.eval()

        # 2. Initialize upstream GaussianModel from frame 0
        hyper = _default_hyper_params()
        opt_cfg = _default_opt_params()
        pipe = _default_pipe_params()
        gaussians = GaussianModel(sh_degree=1, args=hyper)
        pcd = self._init_pcd_from_frame0(frames[0], max_points=1000)
        gaussians.create_from_pcd(pcd, spatial_lr_scale=1.0, time_line=1.0)
        gaussians.training_setup(opt_cfg)

        cams = []
        gt_lang_3d = []
        for f in frames:
            cam_dict = dict(f)
            cam_dict["height"] = H
            cam_dict["width"] = W
            cam_dict["znear"] = train_bundle.get("znear", 5.0)
            cam_dict["zfar"] = train_bundle.get("zfar", 300.0)
            cams.append(make_camera(cam_dict, device=str(self.device)))
            seg_map = np.asarray(f["seg_map"], dtype=np.int64)
            reg_f = torch.from_numpy(np.asarray(f["region_features"], dtype=np.float32)).to(self.device)
            with torch.no_grad():
                enc = ae.encode(reg_f)  # [R, 3]
            lang_map = torch.zeros((H, W, 3), device=self.device, dtype=torch.float32)
            valid_seg = seg_map >= 0
            if valid_seg.any():
                seg_t = torch.from_numpy(seg_map[valid_seg]).to(self.device)
                lang_map[torch.from_numpy(valid_seg).to(self.device)] = enc[seg_t]
            gt_lang_3d.append(lang_map.permute(2, 0, 1).contiguous())

        bg = torch.zeros(3, dtype=torch.float32, device=self.device)

        # 3. Minimal 20-step optimization loop
        for it in range(20):
            idx = it % len(cams)
            cam = cams[idx]
            pkg = render_flow(cam, gaussians, pipe, bg, include_feature=True, use_deform=False)
            gt_img = cam.original_image.to(self.device)
            mask = cam.mask.to(self.device)
            loss = l1_loss(pkg["render"], gt_img, mask) + l1_loss(pkg["render_lang"], gt_lang_3d[idx], mask)
            loss.backward()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

        return {
            "gaussians": gaussians,
            "autoencoder": ae,
            "pipe": pipe,
            "metadata": {
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
                "height": H,
                "width": W,
                "feature_dim": D,
            },
        }

    @torch.no_grad()
    def render_and_query(
        self,
        state: Dict[str, Any],
        test_views: List[Dict[str, Any]],
        query_spec: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Render novel views and run open-vocabulary text-promptable queries."""
        gaussians: GaussianModel = state["gaussians"]
        ae: Autoencoder = state["autoencoder"]
        pipe = state.get("pipe", _default_pipe_params())
        ae.eval()

        query_names: List[str] = list(query_spec["query_names"])
        query_embeds = torch.from_numpy(np.asarray(query_spec["query_embeds"], dtype=np.float32)).to(self.device)
        canonical_embeds = torch.from_numpy(np.asarray(query_spec["canonical_embeds"], dtype=np.float32)).to(self.device)
        temperature = float(query_spec.get("relevancy_temperature", 10.0))
        threshold = float(query_spec.get("relevancy_threshold", 0.4))
        safety_pairs: List[Tuple[str, str]] = list(query_spec.get("safety_pairs", []))

        bg = torch.zeros(3, dtype=torch.float32, device=self.device)
        out_views: List[Dict[str, Any]] = []
        total_query_sec = 0.0

        for view in test_views:
            H = int(view["height"])
            W = int(view["width"])
            cam = make_camera(view, device=str(self.device))
            valid_mask_np = np.asarray(view["valid_mask"], dtype=bool)
            K = np.asarray(view["K"], dtype=np.float32)

            pkg = render_flow(cam, gaussians, pipe, bg, include_feature=True, use_deform=False)
            rgb = pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            depth = pkg["depth"].squeeze(0).clamp(min=0.0).detach().cpu().numpy().astype(np.float32)
            feat_chw = pkg["render_lang"].detach()  # [3, H, W]
            feat_hwc = feat_chw.permute(1, 2, 0).contiguous()  # [H, W, 3]

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            decoded = ae.decode(feat_hwc.reshape(-1, 3))  # [H*W, D]
            rel_scores = compute_canonical_relevancy(
                decoded, query_embeds, canonical_embeds, temperature=temperature
            )  # [Q, H*W]
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_query_sec += time.perf_counter() - t0

            rel_np = rel_scores.reshape(len(query_names), H, W).cpu().numpy().astype(np.float32)
            relevancy_maps: Dict[str, np.ndarray] = {}
            masks: Dict[str, np.ndarray] = {}
            for qi, qname in enumerate(query_names):
                rmap = np.clip(rel_np[qi], 0.0, 1.0)
                relevancy_maps[qname] = rmap
                masks[qname] = (rmap >= threshold) & valid_mask_np

            clearances_mm: Dict[str, float] = {}
            for inst_name, anat_name in safety_pairs:
                key = f"{inst_name}::{anat_name}"
                clearances_mm[key] = self._estimate_clearance_mm(
                    masks.get(inst_name), masks.get(anat_name), depth, K
                )

            out_views.append(
                {
                    "view_id": int(view["view_id"]),
                    "rgb": rgb,
                    "depth_mm": depth,
                    "rendered_feature": feat_hwc.cpu().numpy().astype(np.float32),
                    "relevancy_maps": relevancy_maps,
                    "masks": masks,
                    "clearances_mm": clearances_mm,
                }
            )

        query_fps = float(len(test_views) / max(total_query_sec, 1e-6))
        return {
            "views": out_views,
            "query_fps": query_fps,
        }

    def _estimate_clearance_mm(
        self,
        mask_a: np.ndarray | None,
        mask_b: np.ndarray | None,
        depth_mm: np.ndarray,
        K: np.ndarray,
    ) -> float:
        if mask_a is None or mask_b is None:
            return 0.0
        va = mask_a & (depth_mm > 1.0)
        vb = mask_b & (depth_mm > 1.0)
        ya, xa = np.where(va)
        yb, xb = np.where(vb)
        if len(xa) == 0 or len(xb) == 0:
            return 0.0
        za = depth_mm[ya, xa]
        zb = depth_mm[yb, xb]
        pa = np.stack([(xa - K[0, 2]) / K[0, 0] * za, (ya - K[1, 2]) / K[1, 1] * za, za], axis=-1)
        pb = np.stack([(xb - K[0, 2]) / K[0, 0] * zb, (yb - K[1, 2]) / K[1, 1] * zb, zb], axis=-1)
        if len(pa) > 512:
            pa = pa[np.linspace(0, len(pa) - 1, 512, dtype=np.int64)]
        if len(pb) > 512:
            pb = pb[np.linspace(0, len(pb) - 1, 512, dtype=np.int64)]
        d2 = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=-1)
        return float(np.sqrt(np.min(d2)))
