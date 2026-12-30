"""Control 3: Decoupled / Static 3DGS (no deformation tracking, no dynamic semantics, no robust outlier rejection).

Genuine 3DGS using upstream GaussianModel + CUDA GaussianRasterizer + Autoencoder,
but treats the surgical scene as static (`use_deform=False`) with standard L1 losses.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from gaussian_renderer import render_flow
from scene.flexible_deform_model import GaussianModel
from surg_scene_engine import compute_canonical_relevancy, make_camera
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import TV_loss


def _l1_masked(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - gt)
    m = mask.expand_as(diff)
    vals = diff[m > 0]
    return vals.mean() if vals.numel() > 0 else diff.mean() * 0.0


class DecoupledStaticEngine:
    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)

        frames = train_bundle["frames"]
        H, W, D = int(train_bundle["height"]), int(train_bundle["width"]), int(train_bundle["feature_dim"])

        # Train standard Autoencoder on all region features
        ae = Autoencoder([256, 128, 64, 32, 3], [16, 32, 64, 128, 256, D], use_agg=True).to(self.device)
        all_f = np.concatenate([np.asarray(f["region_features"], np.float32) for f in frames if len(f["region_features"]) > 0], axis=0)
        ft = F.normalize(torch.from_numpy(all_f).to(self.device), dim=-1)
        opt_ae = torch.optim.Adam(ae.parameters(), lr=4e-3)
        ae.train()
        for _ in range(200):
            opt_ae.zero_grad(set_to_none=True)
            out = ae(ft)
            (F.mse_loss(out, ft) + (1.0 - F.cosine_similarity(out, ft, dim=-1).mean())).backward()
            opt_ae.step()
        ae.eval()

        # Frame-0 depth back-projection (no temporal alignment, no outlier filtering)
        f0 = frames[0]
        dep0 = np.asarray(f0["depth_mm"], np.float32)
        val0 = np.asarray(f0["valid_mask"], bool) & (dep0 > 5.0)
        ys, xs = np.where(val0)
        sel = np.linspace(0, len(xs) - 1, min(3500, len(xs)), dtype=np.int64)
        xs, ys = xs[sel], ys[sel]
        K, R, T = np.asarray(f0["K"], np.float32), np.asarray(f0["R"], np.float32), np.asarray(f0["T"], np.float32)
        z = dep0[ys, xs]
        p_cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=-1)
        p_w = (p_cam - T[None, :]) @ R.T
        cols = np.asarray(f0["rgb"], np.float32)[ys, xs]
        pcd = BasicPointCloud(points=p_w.astype(np.float32), colors=cols, normals=np.zeros_like(p_w, np.float32))

        hyper = SimpleNamespace(ch_num=13, curve_num=9, init_param=0.15, include_feature=True, lang_in_ch=4, lang_out_ch_alpha=3, lang_out_ch_beta=3, slope=2.5)
        opt_cfg = SimpleNamespace(
            percent_dense=0.01, position_lr_init=0.06, position_lr_final=0.01, position_lr_delay_mult=1.0,
            position_lr_max_steps=260, deformation_lr_init=0.0, deformation_lr_final=0.0, deformation_lr_delay_mult=1.0,
            feature_lr=0.018, opacity_lr=0.04, scaling_lr=0.012, rotation_lr=0.005, language_feature_lr=0.025, language_net_lr=0.0,
        )
        pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
        gs = GaussianModel(sh_degree=1, args=hyper)
        gs.create_from_pcd(pcd, spatial_lr_scale=1.0, time_line=1.0)
        with torch.no_grad():
            gs._opacity.fill_(1.6)
            gs._scaling.clamp_(min=-0.8, max=0.8)
        gs.training_setup(opt_cfg)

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
        for it in range(1, 241):
            idx = (it - 1) % len(cams)
            cam = cams[idx]
            pkg = render_flow(cam, gs, pipe, bg, include_feature=True, use_deform=False)
            gt_img = cam.original_image.to(self.device)
            mask = cam.mask.to(self.device)
            loss = (
                _l1_masked(pkg["render"], gt_img, mask)
                + _l1_masked(pkg["render_lang"], gt_langs[idx], mask & (segs[idx].unsqueeze(0) >= 0))
                + 0.005 * TV_loss(pkg["render_lang"].unsqueeze(0))
            )
            loss.backward()
            gs.optimizer.step()
            gs.optimizer.zero_grad(set_to_none=True)

        return {"gaussians": gs, "autoencoder": ae, "pipe": pipe, "metadata": {"num_gaussians": int(gs.get_xyz.shape[0])}}

    @torch.no_grad()
    def render_and_query(self, state: Dict[str, Any], test_views: List[Dict[str, Any]], query_spec: Dict[str, Any]) -> Dict[str, Any]:
        gs, ae, pipe = state["gaussians"], state["autoencoder"], state["pipe"]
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
            pkg = render_flow(cam, gs, pipe, bg, include_feature=True, use_deform=False)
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
                ya, xa = np.where(masks[a] & (dep > 1.0))
                yb, xb = np.where(masks[b] & (dep > 1.0))
                if len(xa) == 0 or len(xb) == 0:
                    clrs[f"{a}::{b}"] = 100.0
                else:
                    za, zb = dep[ya, xa], dep[yb, xb]
                    pa = np.stack([(xa - K[0, 2]) / K[0, 0] * za, (ya - K[1, 2]) / K[1, 1] * za, za], -1)[:512]
                    pb = np.stack([(xb - K[0, 2]) / K[0, 0] * zb, (yb - K[1, 2]) / K[1, 1] * zb, zb], -1)[:512]
                    clrs[f"{a}::{b}"] = float(np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1).min()))
            out_views.append(
                {"view_id": int(view["view_id"]), "rgb": rgb, "depth_mm": dep, "rendered_feature": feat_hwc.cpu().numpy().astype(np.float32), "relevancy_maps": rmaps, "masks": masks, "clearances_mm": clrs}
            )
        return {"views": out_views, "query_fps": float(len(test_views) / max(tot_q, 1e-6))}
