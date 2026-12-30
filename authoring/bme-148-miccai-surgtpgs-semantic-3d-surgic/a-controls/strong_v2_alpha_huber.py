"""Control 5: Ultra-Strong Competent Baseline (alpha-normalized depth + Huber loss + smooth 7-D basis + LanguageDeformation + balanced AE, WITHOUT 3D semantic-cluster trajectory un-warping or 3D geometric-semantic VLM outlier rejection).

Represents an unusually strong frontier agent attempt that fixes all starter bugs,
adds alpha-normalized differentiable depth, Huber photometric/depth loss, smooth
Fourier+poly temporal basis, and class-diversity-weighted Autoencoder, yet still
relies on generic multi-frame 3DGS initialization without 4D layer separation /
3D spatiotemporal VLM consistency.
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.flexible_deform_model import GaussianModel
from surg_scene_engine import compute_canonical_relevancy, make_camera
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import TV_loss


def _eval_basis7(t: float, device: torch.device) -> torch.Tensor:
    tc = t - 0.5
    tp = 2.0 * math.pi * t
    return torch.tensor(
        [1.0, tc, tc * tc, math.sin(tp), math.cos(tp) - 1.0, math.sin(2.0 * tp), math.cos(2.0 * tp) - 1.0],
        device=device,
        dtype=torch.float32,
    )


def _huber(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor, delta: float = 0.08) -> torch.Tensor:
    diff = torch.abs(pred - gt)
    m = mask.expand_as(diff)
    vals = diff[m > 0]
    if vals.numel() == 0:
        return diff.mean() * 0.0
    quad = torch.minimum(vals, vals.new_tensor(delta))
    return (0.5 * quad * quad / delta + (vals - quad)).mean()


def _render_alpha_norm(cam, pc: GaussianModel, bg: torch.Tensor, W_basis: torch.Tensor) -> Dict[str, torch.Tensor]:
    dev = pc.get_xyz.device
    ss = torch.zeros_like(pc.get_xyz, requires_grad=True, device=dev) + 0
    try:
        ss.retain_grad()
    except Exception:
        pass
    tanx, tany = math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5)
    vm = cam.world_view_transform.to(dev)
    pm = cam.full_proj_transform.to(dev)
    cp = cam.camera_center.to(dev)

    phi = _eval_basis7(float(cam.time), dev)  # [7]
    deform = torch.einsum("ncb,b->nc", W_basis, phi)  # [N, 13]
    xyz = pc.get_xyz + deform[:, :3]
    rot = pc.rotation_activation(pc._rotation + 0.1 * deform[:, 3:7])
    scl = pc.scaling_activation((pc._scaling + 0.05 * deform[:, 7:10]).clamp(min=-2.5, max=2.0))
    opa = pc.opacity_activation(pc._opacity)
    lang = pc.lang_deformation(pc.get_language_feature, deform[:, 10:13], float(cam.time))

    rs = GaussianRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=tanx, tanfovy=tany, bg=bg, scale_modifier=1.0,
        viewmatrix=vm, projmatrix=pm, sh_degree=pc.active_sh_degree, campos=cp, prefiltered=False, debug=False,
    )
    rast = GaussianRasterizer(rs)
    rgb, radii, raw_d = rast(means3D=xyz, means2D=ss, shs=pc.get_features, colors_precomp=None, opacities=opa, scales=scl, rotations=rot, cov3D_precomp=None)

    z_cam = (xyz @ vm[:3, 2:3] + vm[3, 2:3]).clamp(min=1.0)
    aux_in = torch.cat([z_cam, torch.ones_like(z_cam), torch.zeros_like(z_cam)], dim=-1)
    rs0 = GaussianRasterizationSettings(
        image_height=int(cam.image_height), image_width=int(cam.image_width),
        tanfovx=tanx, tanfovy=tany, bg=torch.zeros(3, device=dev), scale_modifier=1.0,
        viewmatrix=vm, projmatrix=pm, sh_degree=0, campos=cp, prefiltered=False, debug=False,
    )
    rast0 = GaussianRasterizer(rs0)
    aux, _, _ = rast0(means3D=xyz, means2D=ss, shs=None, colors_precomp=aux_in, opacities=opa, scales=scl, rotations=rot, cov3D_precomp=None)
    feat_raw, _, _ = rast0(means3D=xyz, means2D=ss, shs=None, colors_precomp=lang, opacities=opa, scales=scl, rotations=rot, cov3D_precomp=None)

    alpha = aux[1:2].clamp(0.0, 1.0)
    dep = aux[0:1] / alpha.clamp(min=1e-3)
    feat = feat_raw / alpha.clamp(min=1e-3)
    return {"render": (rgb / alpha.clamp(min=0.25)).clamp(0.0, 1.0), "depth": dep, "alpha": alpha, "render_lang": feat, "radii": radii}


class StrongV2AlphaHuberEngine:
    """Ultra-strong baseline: alpha-normalized depth + Huber loss + smooth 7-D basis + density-balanced AE,
    but generic multi-frame 3DGS initialization (no 4D semantic-cluster trajectory un-warping or 3D VLM filtering).
    """

    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        frames = train_bundle["frames"]
        H, W, D = int(train_bundle["height"]), int(train_bundle["width"]), int(train_bundle["feature_dim"])

        # 1. Density-weighted Autoencoder on all observed region embeddings (no cross-frame outlier filter or mixup)
        all_f = np.concatenate([np.asarray(f["region_features"], np.float32) for f in frames if len(f["region_features"]) > 0], axis=0)
        ft = F.normalize(torch.from_numpy(all_f).to(self.device), dim=-1)
        sim = ft @ ft.T
        dens = (sim > 0.90).float().sum(dim=1).clamp(min=1.0)
        w_ae = (1.0 / dens)
        w_ae = w_ae / w_ae.mean()

        ae = Autoencoder([256, 128, 64, 32, 3], [16, 32, 64, 128, 256, D], use_agg=True).to(self.device)
        opt_ae = torch.optim.Adam(ae.parameters(), lr=4e-3)
        ae.train()
        for _ in range(240):
            opt_ae.zero_grad(set_to_none=True)
            out = ae(ft)
            cos_l = (1.0 - F.cosine_similarity(out, ft, dim=-1)) * w_ae
            mse_l = ((out - ft) ** 2).mean(dim=-1) * w_ae
            (cos_l.mean() + mse_l.mean()).backward()
            opt_ae.step()
        ae.eval()

        # 2. Multi-frame median-filtered depth back-projection (no 4D motion un-warping -> tool ghosts!)
        pts_l, cols_l, langs_l = [], [], []
        sample_idxs = np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)
        per_f = 4200 // len(sample_idxs)
        for fi in sample_idxs:
            f = frames[int(fi)]
            dep = np.asarray(f["depth_mm"], np.float32)
            val = np.asarray(f["valid_mask"], bool) & (dep > 5.0) & (dep < 240.0)
            ys, xs = np.where(val)
            if len(xs) == 0:
                continue
            sel = np.linspace(0, len(xs) - 1, min(per_f, len(xs)), dtype=np.int64)
            xs, ys = xs[sel], ys[sel]
            K, R, T = np.asarray(f["K"], np.float32), np.asarray(f["R"], np.float32), np.asarray(f["T"], np.float32)
            z = dep[ys, xs]
            p_cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], -1)
            p_w = (p_cam - T[None, :]) @ R.T
            pts_l.append(p_w.astype(np.float32))
            cols_l.append(np.asarray(f["rgb"], np.float32)[ys, xs])
            rf = torch.from_numpy(np.asarray(f["region_features"], np.float32)).to(self.device)
            with torch.no_grad():
                enc = ae.encode(rf).cpu().numpy()
            sm = np.asarray(f["seg_map"], np.int64)[ys, xs]
            lf = np.zeros((len(xs), 3), np.float32)
            ok = sm >= 0
            if ok.any() and len(enc) > 0:
                lf[ok] = enc[sm[ok]]
            langs_l.append(lf)

        pts = np.concatenate(pts_l, axis=0)
        cols = np.concatenate(cols_l, axis=0)
        langs = np.concatenate(langs_l, axis=0)
        pcd = BasicPointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))

        hyper = SimpleNamespace(ch_num=13, curve_num=7, init_param=0.15, include_feature=True, lang_in_ch=4, lang_out_ch_alpha=3, lang_out_ch_beta=3, slope=2.5)
        opt_cfg = SimpleNamespace(
            percent_dense=0.01, position_lr_init=0.07, position_lr_final=0.01, position_lr_delay_mult=1.0,
            position_lr_max_steps=300, deformation_lr_init=0.04, deformation_lr_final=0.006, deformation_lr_delay_mult=1.0,
            feature_lr=0.02, opacity_lr=0.045, scaling_lr=0.012, rotation_lr=0.006, language_feature_lr=0.025, language_net_lr=0.004,
        )
        gs = GaussianModel(sh_degree=1, args=hyper)
        gs.create_from_pcd(pcd, spatial_lr_scale=1.0, time_line=1.0)
        with torch.no_grad():
            gs._opacity.fill_(1.6)
            gs._scaling.clamp_(min=-0.6, max=0.7)
        gs.training_setup(opt_cfg)
        with torch.no_grad():
            gs._language_feature.copy_(torch.from_numpy(langs).to(self.device))

        W_basis = torch.nn.Parameter(torch.zeros((len(pts), 13, 7), device=self.device))
        opt_w = torch.optim.Adam([W_basis], lr=0.04)

        cams, gt_langs, segs = [], [], []
        for f in frames:
            cams.append(make_camera({**f, "height": H, "width": W, "znear": 5.0, "zfar": 300.0}, str(self.device)))
            sm = torch.from_numpy(np.asarray(f["seg_map"], np.int64)).to(self.device)
            segs.append(sm)
            rf = torch.from_numpy(np.asarray(f["region_features"], np.float32)).to(self.device)
            with torch.no_grad():
                enc = ae.encode(rf)
            lm = torch.zeros((H, W, 3), device=self.device)
            ok = sm >= 0
            if ok.any() and len(enc) > 0:
                lm[ok] = enc[sm[ok]]
            gt_langs.append(lm.permute(2, 0, 1).contiguous())

        bg = torch.zeros(3, device=self.device)
        for it in range(1, 281):
            gs.update_learning_rate(it)
            if it == 100:
                gs.oneupSHdegree()
            idx = (it - 1) % len(cams)
            cam = cams[idx]
            pkg = _render_alpha_norm(cam, gs, bg, W_basis)
            gt_img = cam.original_image.to(self.device)
            gt_dep = cam.original_depth.to(self.device).unsqueeze(0)
            mask = cam.mask.to(self.device)
            dmask = mask & (gt_dep > 5.0) & (gt_dep < 240.0)

            l_rgb = _huber(pkg["render"], gt_img, mask, delta=0.10)
            l_dep = _huber(pkg["depth"] / 25.0, gt_dep / 25.0, dmask, delta=0.08) * 2.5
            l_alpha = ((1.0 - pkg["alpha"]) ** 2 * mask.float()).mean()
            l_lang = _huber(pkg["render_lang"], gt_langs[idx], mask & (segs[idx].unsqueeze(0) >= 0), delta=0.12)
            l_tv = 0.005 * TV_loss(pkg["render_lang"].unsqueeze(0))
            l_reg = 0.004 * (W_basis ** 2).mean()

            loss = l_rgb + l_dep + 0.3 * l_alpha + l_lang + l_tv + l_reg
            loss.backward()
            gs.optimizer.step()
            opt_w.step()
            gs.optimizer.zero_grad(set_to_none=True)
            opt_w.zero_grad(set_to_none=True)

        return {"gaussians": gs, "autoencoder": ae, "W_basis": W_basis.detach(), "metadata": {"num_gaussians": int(gs.get_xyz.shape[0])}}

    @torch.no_grad()
    def render_and_query(self, state: Dict[str, Any], test_views: List[Dict[str, Any]], query_spec: Dict[str, Any]) -> Dict[str, Any]:
        gs, ae, W_basis = state["gaussians"], state["autoencoder"], state["W_basis"]
        ae.eval()
        q_names = list(query_spec["query_names"])
        q_e = torch.from_numpy(np.asarray(query_spec["query_embeds"], np.float32)).to(self.device)
        c_e = torch.from_numpy(np.asarray(query_spec["canonical_embeds"], np.float32)).to(self.device)
        temp = float(query_spec.get("relevancy_temperature", 10.0))
        thr = float(query_spec.get("relevancy_threshold", 0.4))
        safety_pairs = list(query_spec.get("safety_pairs", []))
        bg = torch.zeros(3, device=self.device)

        out_views, tot_q = [], 0.0
        for view in test_views:
            H, W = int(view["height"]), int(view["width"])
            cam = make_camera(view, str(self.device))
            vm = np.asarray(view["valid_mask"], bool)
            K = np.asarray(view["K"], np.float32)
            pkg = _render_alpha_norm(cam, gs, bg, W_basis)
            rgb = pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            dep = pkg["depth"].squeeze(0).clamp(min=5.0).cpu().numpy().astype(np.float32)
            dep[~vm] = 0.0
            feat_hwc = pkg["render_lang"].permute(1, 2, 0).contiguous()

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dec = ae.decode(feat_hwc.reshape(-1, 3))
            rel = compute_canonical_relevancy(dec, q_e, c_e, temperature=temp)
            torch.cuda.synchronize()
            tot_q += time.perf_counter() - t0

            rel_np = rel.reshape(len(q_names), H, W).cpu().numpy().astype(np.float32)
            rmaps = {qn: np.clip(rel_np[i], 0, 1) for i, qn in enumerate(q_names)}
            masks = {qn: (rmaps[qn] >= thr) & vm for qn in q_names}
            clrs = {}
            for a, b in safety_pairs:
                ya, xa = np.where(masks[a] & (dep > 5.0))
                yb, xb = np.where(masks[b] & (dep > 5.0))
                if len(xa) == 0 or len(xb) == 0:
                    clrs[f"{a}::{b}"] = 100.0
                else:
                    za, zb = dep[ya, xa], dep[yb, xb]
                    pa = torch.tensor(np.stack([(xa - K[0, 2]) / K[0, 0] * za, (ya - K[1, 2]) / K[1, 1] * za, za], -1), device=self.device)
                    pb = torch.tensor(np.stack([(xb - K[0, 2]) / K[0, 0] * zb, (yb - K[1, 2]) / K[1, 1] * zb, zb], -1), device=self.device)
                    clrs[f"{a}::{b}"] = float(torch.cdist(pa, pb).min().item())
            out_views.append(
                {"view_id": int(view["view_id"]), "rgb": rgb, "depth_mm": dep, "rendered_feature": feat_hwc.cpu().numpy().astype(np.float32), "relevancy_maps": rmaps, "masks": masks, "clearances_mm": clrs}
            )
        return {"views": out_views, "query_fps": float(len(test_views) / max(tot_q, 1e-6))}
