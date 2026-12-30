"""Control 4: Strong Competent Baseline (gpt-6.2-sol medium caliber).

A genuinely bug-free, full-spec classical/standard implementation of the paper's
base pipeline:
- Fixes all upstream bugs (ch_num=13, l1_loss mask broadcast, per-channel
  region_smooth_loss, smooth Gaussian basis width sigma=0.15, deformation_point indexing).
- Trains the upstream Autoencoder (512 -> 3 -> 512) with Adam + cosine & MSE loss
  on all observed SAM region embeddings.
- Initializes GaussianModel from multi-frame back-projected depth points.
- Optimizes 4D GaussianModel + FDM + LanguageDeformation for 320 iterations using
  L1 RGB + inverse-depth L1 + L1 semantic + TV losses + per-channel region_smooth_loss.
- Renders novel views with upstream render_flow + diff_gaussian_rasterization,
  decodes semantic features, applies Eq. (4) relevancy scoring, and computes 3D clearance.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.flexible_deform_model import GaussianModel
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import TV_loss
from surg_scene_engine import compute_canonical_relevancy, make_camera


def _fixed_l1_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - gt)
    if mask.ndim == 3 and mask.shape[0] == 1:
        m = mask.expand_as(diff)
    elif mask.ndim == 2:
        m = mask.unsqueeze(0).expand_as(diff)
    else:
        m = mask
    vals = diff[m > 0]
    return vals.mean() if vals.numel() > 0 else diff.mean() * 0.0


def _fixed_region_smooth_loss(seg_map: torch.Tensor, feat_chw: torch.Tensor, min_area: int = 120) -> torch.Tensor:
    seg = seg_map.long().reshape(-1)
    valid = seg >= 0
    if not valid.any():
        return feat_chw.new_tensor(0.0)
    seg_v = seg[valid]
    num_r = int(seg_v.max().item()) + 1
    feat_v = feat_chw.reshape(3, -1)[:, valid]
    counts = torch.zeros(num_r, device=feat_chw.device, dtype=feat_chw.dtype)
    counts.scatter_add_(0, seg_v, torch.ones_like(seg_v, dtype=feat_chw.dtype))
    sums = torch.zeros((3, num_r), device=feat_chw.device, dtype=feat_chw.dtype)
    sums.scatter_add_(1, seg_v.unsqueeze(0).expand(3, -1), feat_v)
    means = sums / counts.clamp(min=1.0).unsqueeze(0)
    dev = torch.abs(feat_v - means[:, seg_v]).mean(dim=0)
    reg_dev = torch.zeros(num_r, device=feat_chw.device, dtype=feat_chw.dtype)
    reg_dev.scatter_add_(0, seg_v, dev)
    large = counts >= float(min_area)
    n_large = large.float().sum()
    if n_large < 0.5:
        return feat_chw.new_tensor(0.0)
    return torch.where(large, reg_dev / counts.clamp(min=1.0), torch.zeros_like(reg_dev)).sum() / n_large


def _smooth_gaussian_deform(model: GaussianModel, t_scalar: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed FDM using ch_num=13 and smooth Gaussian basis functions."""
    N = model._xyz.shape[0]
    ch_num = model.args.ch_num
    basis_num = model.args.curve_num
    coefs = model._coefs.reshape(N, ch_num, 3, basis_num)
    weight = coefs[:, :, 0, :]
    mu = coefs[:, :, 1, :]
    sigma = coefs[:, :, 2, :].abs().clamp(min=0.14)
    g = torch.exp(-0.5 * ((t_scalar - mu) / sigma) ** 2)
    deform = (g * weight).sum(dim=-1)  # [N, 13]

    xyz = model.get_xyz + deform[:, :3]
    rot = model._rotation + 0.1 * deform[:, 3:7]
    scl = (model._scaling + 0.05 * deform[:, 7:10]).clamp(min=-2.5, max=2.2)
    lang = model.lang_deformation(model.get_language_feature, deform[:, 10:13], t_scalar)
    return xyz, scl, rot, lang


def _render_standard(cam, pc: GaussianModel, bg: torch.Tensor, use_deform: bool = True):
    screenspace = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device=pc.get_xyz.device) + 0
    try:
        screenspace.retain_grad()
    except Exception:
        pass
    rs = GaussianRasterizationSettings(
        image_height=int(cam.image_height),
        image_width=int(cam.image_width),
        tanfovx=math.tan(cam.FoVx * 0.5),
        tanfovy=math.tan(cam.FoVy * 0.5),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=cam.world_view_transform.cuda(),
        projmatrix=cam.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        campos=cam.camera_center.cuda(),
        prefiltered=False,
        debug=False,
    )
    rast = GaussianRasterizer(raster_settings=rs)
    if use_deform:
        xyz, scl, rot, lang = _smooth_gaussian_deform(pc, float(cam.time))
    else:
        xyz, scl, rot, lang = pc.get_xyz, pc._scaling, pc._rotation, pc.get_language_feature

    scales_act = pc.scaling_activation(scl)
    rots_act = pc.rotation_activation(rot)
    opas_act = pc.opacity_activation(pc._opacity)

    rgb, radii, depth = rast(
        means3D=xyz,
        means2D=screenspace,
        shs=pc.get_features,
        colors_precomp=None,
        opacities=opas_act,
        scales=scales_act,
        rotations=rots_act,
        cov3D_precomp=None,
    )
    feat, _, _ = rast(
        means3D=xyz,
        means2D=screenspace,
        shs=None,
        colors_precomp=lang,
        opacities=opas_act,
        scales=scales_act,
        rotations=rots_act,
        cov3D_precomp=None,
    )
    return {
        "render": rgb,
        "render_lang": feat,
        "depth": depth,
        "viewspace_points": screenspace,
        "visibility_filter": radii > 0,
        "radii": radii,
    }


class StrongCompetentBaselineEngine:
    """Bug-free standard 4DGS + FDM + LanguageDeformation + Autoencoder baseline."""

    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def _seed_all(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _init_pcd_multiframe(self, frames: List[Dict[str, Any]], ae: Autoencoder, max_points: int = 4500) -> Tuple[BasicPointCloud, np.ndarray]:
        """Standard multi-frame depth back-projection with initial semantic features."""
        pts_list, cols_list, lang_list = [], [], []
        sample_idxs = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
        per_frame = max_points // len(sample_idxs)
        for fi in sample_idxs:
            f = frames[int(fi)]
            depth = np.asarray(f["depth_mm"], dtype=np.float32)
            seg = np.asarray(f["seg_map"], dtype=np.int64)
            valid = np.asarray(f["valid_mask"], dtype=bool) & (depth > 5.0)
            ys, xs = np.where(valid)
            if len(xs) == 0:
                continue
            if len(xs) > per_frame:
                sel = np.linspace(0, len(xs) - 1, per_frame, dtype=np.int64)
                xs, ys = xs[sel], ys[sel]
            K = np.asarray(f["K"], dtype=np.float32)
            R = np.asarray(f["R"], dtype=np.float32)
            T = np.asarray(f["T"], dtype=np.float32)
            z = depth[ys, xs]
            p_cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=-1)
            p_w = (p_cam - T[None, :]) @ R.T
            pts_list.append(p_w.astype(np.float32))
            cols_list.append(np.asarray(f["rgb"], dtype=np.float32)[ys, xs])

            rf = torch.from_numpy(np.asarray(f["region_features"], dtype=np.float32)).to(self.device)
            with torch.no_grad():
                enc = ae.encode(rf).cpu().numpy()
            s_ids = seg[ys, xs]
            lf = np.zeros((len(xs), 3), dtype=np.float32)
            ok = s_ids >= 0
            if ok.any() and len(enc) > 0:
                lf[ok] = enc[s_ids[ok]]
            lang_list.append(lf)

        pts = np.concatenate(pts_list, axis=0)
        cols = np.concatenate(cols_list, axis=0)
        langs = np.concatenate(lang_list, axis=0)
        return BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts)), langs

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        self._seed_all()
        frames = train_bundle["frames"]
        H = int(train_bundle["height"])
        W = int(train_bundle["width"])
        D = int(train_bundle["feature_dim"])

        # 1. Standard Autoencoder trained on all observed region features (cosine + MSE)
        ae = Autoencoder([256, 128, 64, 32, 3], [16, 32, 64, 128, 256, D], use_agg=True).to(self.device)
        all_feats = np.concatenate(
            [np.asarray(f["region_features"], dtype=np.float32) for f in frames if len(f["region_features"]) > 0],
            axis=0,
        )
        feat_t = F.normalize(torch.from_numpy(all_feats).to(self.device), dim=-1)
        ae_opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
        ae.train()
        for _ in range(300):
            ae_opt.zero_grad(set_to_none=True)
            out = ae(feat_t)
            loss = F.mse_loss(out, feat_t) + (1.0 - F.cosine_similarity(out, feat_t, dim=-1).mean())
            loss.backward()
            ae_opt.step()
        ae.eval()

        # 2. Initialize upstream GaussianModel with fixed ch_num=13 and smooth basis width
        hyper = SimpleNamespace(
            ch_num=13,
            curve_num=9,
            init_param=0.18,
            include_feature=True,
            lang_in_ch=4,
            lang_out_ch_alpha=3,
            lang_out_ch_beta=3,
            slope=2.5,
        )
        opt_cfg = SimpleNamespace(
            percent_dense=0.01,
            position_lr_init=0.06,
            position_lr_final=0.008,
            position_lr_delay_mult=1.0,
            position_lr_max_steps=400,
            deformation_lr_init=0.025,
            deformation_lr_final=0.003,
            deformation_lr_delay_mult=1.0,
            feature_lr=0.015,
            opacity_lr=0.04,
            scaling_lr=0.01,
            rotation_lr=0.005,
            language_feature_lr=0.025,
            language_net_lr=0.003,
        )
        gaussians = GaussianModel(sh_degree=1, args=hyper)
        pcd, init_langs = self._init_pcd_multiframe(frames, ae, max_points=4500)
        gaussians.create_from_pcd(pcd, spatial_lr_scale=1.0, time_line=1.0)
        with torch.no_grad():
            gaussians._opacity.fill_(1.5)
            gaussians._scaling.clamp_(min=-1.0, max=0.8)
        gaussians.training_setup(opt_cfg)
        with torch.no_grad():
            gaussians._language_feature.copy_(torch.from_numpy(init_langs).to(self.device))

        # Prepare cameras & encoded 3D semantic targets
        cams, gt_langs, seg_maps = [], [], []
        for f in frames:
            cd = dict(f)
            cd["height"], cd["width"] = H, W
            cd["znear"] = train_bundle.get("znear", 5.0)
            cd["zfar"] = train_bundle.get("zfar", 300.0)
            cams.append(make_camera(cd, device=str(self.device)))
            sm = np.asarray(f["seg_map"], dtype=np.int64)
            seg_t = torch.from_numpy(sm).to(self.device)
            seg_maps.append(seg_t)
            rf = torch.from_numpy(np.asarray(f["region_features"], dtype=np.float32)).to(self.device)
            with torch.no_grad():
                enc = ae.encode(rf)
            lmap = torch.zeros((H, W, 3), device=self.device, dtype=torch.float32)
            vseg = seg_t >= 0
            if vseg.any():
                lmap[vseg] = enc[seg_t[vseg]]
            gt_langs.append(lmap.permute(2, 0, 1).contiguous())

        bg = torch.zeros(3, dtype=torch.float32, device=self.device)

        # 3. Standard 400-iteration joint RGB + inv-depth + semantic + TV + region_smooth loop
        n_iters = 400
        for it in range(1, n_iters + 1):
            gaussians.update_learning_rate(it)
            if it == 120:
                gaussians.oneupSHdegree()
            idx = (it - 1) % len(cams)
            cam = cams[idx]
            pkg = _render_standard(cam, gaussians, bg, use_deform=True)
            img = pkg["render"]
            dep = pkg["depth"]
            lang = pkg["render_lang"]
            gt_img = cam.original_image.to(self.device)
            gt_dep = cam.original_depth.to(self.device).unsqueeze(0)
            mask = cam.mask.to(self.device)
            valid_dep = mask & (gt_dep > 5.0) & (dep > 1.0)

            l_rgb = _fixed_l1_loss(img, gt_img, mask)
            if valid_dep.sum() > 20:
                l_dep = torch.abs(1.0 / dep[valid_dep].clamp(min=5.0) - 1.0 / gt_dep[valid_dep].clamp(min=5.0)).mean() * 40.0
            else:
                l_dep = img.new_tensor(0.0)
            l_lang = _fixed_l1_loss(lang, gt_langs[idx], mask & (seg_maps[idx].unsqueeze(0) >= 0))
            l_tv = 0.005 * (TV_loss(img.unsqueeze(0)) + TV_loss(lang.unsqueeze(0)))
            l_rs = 0.01 * _fixed_region_smooth_loss(seg_maps[idx], lang, min_area=120)

            loss = l_rgb + l_dep + l_lang + l_tv + l_rs
            loss.backward()
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

        return {
            "gaussians": gaussians,
            "autoencoder": ae,
            "metadata": {"num_gaussians": int(gaussians.get_xyz.shape[0]), "height": H, "width": W, "feature_dim": D},
        }

    @torch.no_grad()
    def render_and_query(
        self,
        state: Dict[str, Any],
        test_views: List[Dict[str, Any]],
        query_spec: Dict[str, Any],
    ) -> Dict[str, Any]:
        gaussians: GaussianModel = state["gaussians"]
        ae: Autoencoder = state["autoencoder"]
        ae.eval()

        q_names = list(query_spec["query_names"])
        q_embeds = torch.from_numpy(np.asarray(query_spec["query_embeds"], dtype=np.float32)).to(self.device)
        c_embeds = torch.from_numpy(np.asarray(query_spec["canonical_embeds"], dtype=np.float32)).to(self.device)
        temp = float(query_spec.get("relevancy_temperature", 10.0))
        thr = float(query_spec.get("relevancy_threshold", 0.4))
        safety_pairs = list(query_spec.get("safety_pairs", []))
        bg = torch.zeros(3, dtype=torch.float32, device=self.device)

        out_views = []
        tot_q = 0.0
        for view in test_views:
            H, W = int(view["height"]), int(view["width"])
            cam = make_camera(view, device=str(self.device))
            vmask = np.asarray(view["valid_mask"], dtype=bool)
            K = np.asarray(view["K"], dtype=np.float32)

            pkg = _render_standard(cam, gaussians, bg, use_deform=True)
            rgb = pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            depth = pkg["depth"].squeeze(0).clamp(min=5.0).cpu().numpy().astype(np.float32)
            depth[~vmask] = 0.0
            feat_hwc = pkg["render_lang"].permute(1, 2, 0).contiguous()

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec = ae.decode(feat_hwc.reshape(-1, 3))
            rel = compute_canonical_relevancy(dec, q_embeds, c_embeds, temperature=temp)
            torch.cuda.synchronize()
            tot_q += time.perf_counter() - t0

            rel_np = rel.reshape(len(q_names), H, W).cpu().numpy().astype(np.float32)
            rmaps, masks = {}, {}
            for qi, qn in enumerate(q_names):
                rm = np.clip(rel_np[qi], 0.0, 1.0)
                rmaps[qn] = rm
                masks[qn] = (rm >= thr) & vmask

            clrs = {}
            for inst_n, anat_n in safety_pairs:
                clrs[f"{inst_n}::{anat_n}"] = self._calc_clearance(masks.get(inst_n), masks.get(anat_n), depth, K)

            out_views.append(
                {
                    "view_id": int(view["view_id"]),
                    "rgb": rgb,
                    "depth_mm": depth,
                    "rendered_feature": feat_hwc.cpu().numpy().astype(np.float32),
                    "relevancy_maps": rmaps,
                    "masks": masks,
                    "clearances_mm": clrs,
                }
            )
        return {"views": out_views, "query_fps": float(len(test_views) / max(tot_q, 1e-6))}

    def _calc_clearance(self, ma, mb, depth, K) -> float:
        if ma is None or mb is None:
            return 100.0
        ya, xa = np.where(ma & (depth > 1.0))
        yb, xb = np.where(mb & (depth > 1.0))
        if len(xa) == 0 or len(xb) == 0:
            return 100.0
        za, zb = depth[ya, xa], depth[yb, xb]
        pa = np.stack([(xa - K[0, 2]) / K[0, 0] * za, (ya - K[1, 2]) / K[1, 1] * za, za], axis=-1)
        pb = np.stack([(xb - K[0, 2]) / K[0, 0] * zb, (yb - K[1, 2]) / K[1, 1] * zb, zb], axis=-1)
        if len(pa) > 512:
            pa = pa[np.linspace(0, len(pa) - 1, 512, dtype=np.int64)]
        if len(pb) > 512:
            pb = pb[np.linspace(0, len(pb) - 1, 512, dtype=np.int64)]
        d2 = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=-1)
        return float(np.sqrt(np.min(d2)))
