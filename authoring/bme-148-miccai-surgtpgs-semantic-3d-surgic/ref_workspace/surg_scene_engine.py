"""Principled semantic 4D surgical Gaussian Splatting reconstruction & text-query engine."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import Autoencoder
from gaussian_renderer import render_flow
from scene.cameras import Camera
from scene.flexible_deform_model import BASIS_DIM, GaussianModel, evaluate_temporal_basis
from utils.graphics_utils import BasicPointCloud
from utils.loss_utils import TV_loss, cauchy_loss, region_smooth_loss, robust_huber_loss, ssim


def compute_canonical_relevancy(
    decoded_embeds: torch.Tensor,
    query_embeds: torch.Tensor,
    canonical_embeds: torch.Tensor,
    temperature: float = 10.0,
) -> torch.Tensor:
    decoded_embeds = F.normalize(decoded_embeds.float(), dim=-1)
    query_embeds = F.normalize(query_embeds.float(), dim=-1)
    canonical_embeds = F.normalize(canonical_embeds.float(), dim=-1)
    pos_sim = torch.matmul(query_embeds, decoded_embeds.T)
    neg_sim = torch.matmul(canonical_embeds, decoded_embeds.T)
    max_neg = neg_sim.max(dim=0, keepdim=True).values
    return torch.sigmoid(temperature * (pos_sim - max_neg))


def make_camera(view: Dict[str, Any], device: str = "cuda") -> Camera:
    H = int(view["height"])
    W = int(view["width"])
    if "rgb" in view and view["rgb"] is not None:
        image = torch.from_numpy(np.asarray(view["rgb"], dtype=np.float32)).permute(2, 0, 1).contiguous()
    else:
        image = torch.zeros((3, H, W), dtype=torch.float32)

    if "depth_mm" in view and view["depth_mm"] is not None:
        depth = torch.from_numpy(np.asarray(view["depth_mm"], dtype=np.float32)).contiguous()
    else:
        depth = torch.zeros((H, W), dtype=torch.float32)

    mask = torch.from_numpy(np.asarray(view["valid_mask"], dtype=np.float32)).unsqueeze(0).bool()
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


def _clean_depth_map_gpu(
    depth_np: np.ndarray,
    valid_np: np.ndarray,
    device: torch.device,
    znear: float = 5.0,
    zfar: float = 300.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter depth outliers & boundary flying pixels using GPU 5x5 local median and 3x3 jump check."""
    H, W = depth_np.shape
    dep = torch.from_numpy(depth_np.astype(np.float32)).to(device)
    val = torch.from_numpy(valid_np.astype(bool)).to(device) & (dep > float(znear)) & (dep < 0.95 * float(zfar))

    dep_nan = torch.where(val, dep, torch.full_like(dep, float("nan")))
    patches5 = F.unfold(dep_nan.unsqueeze(0).unsqueeze(0), kernel_size=5, padding=2).squeeze(0)
    med5 = torch.nanmedian(patches5, dim=0).values.reshape(H, W)
    valid_count5 = torch.isfinite(patches5).sum(dim=0).reshape(H, W)

    inlier = val & torch.isfinite(med5) & (valid_count5 >= 5) & ((dep - med5).abs() <= 3.0)

    dep_in = torch.where(inlier, dep, torch.full_like(dep, float("nan")))
    patches3 = F.unfold(dep_in.unsqueeze(0).unsqueeze(0), kernel_size=3, padding=1).squeeze(0)
    p3_min = torch.where(torch.isfinite(patches3), patches3, torch.full_like(patches3, 1e9)).min(dim=0).values.reshape(H, W)
    p3_max = torch.where(torch.isfinite(patches3), patches3, torch.full_like(patches3, -1e9)).max(dim=0).values.reshape(H, W)
    no_jump = (p3_max - p3_min) < 6.5

    return inlier.cpu().numpy(), (inlier & no_jump).cpu().numpy()


def _fibonacci_sphere_codes(K: int, device: torch.device) -> torch.Tensor:
    if K <= 1:
        return torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32)
    pts = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(K):
        y = 1.0 - 2.0 * (i + 0.5) / K
        r = math.sqrt(max(1.0 - y * y, 0.0))
        theta = golden * i
        pts.append([math.cos(theta) * r, y, math.sin(theta) * r])
    z = torch.tensor(pts, device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
    opt = torch.optim.SGD([z], lr=0.05)
    for _ in range(50):
        opt.zero_grad()
        zn = F.normalize(z, dim=-1)
        d2 = torch.cdist(zn, zn).pow(2) + torch.eye(K, device=device) * 10.0
        (1.0 / (d2 + 0.05)).sum().backward()
        opt.step()
    return F.normalize(z.detach(), dim=-1)


def _discover_clean_semantic_prototypes(
    frames: List[Dict[str, Any]], device: torch.device
) -> Tuple[torch.Tensor, List[np.ndarray], List[np.ndarray]]:
    """Unsupervised cross-frame VLM consensus outlier rejection & prototype discovery."""
    n_frames = len(frames)
    all_embeds, all_fids, all_areas = [], [], []

    for fi, f in enumerate(frames):
        rf = np.asarray(f["region_features"], dtype=np.float32)
        sm = np.asarray(f["seg_map"], dtype=np.int32)
        vm = np.asarray(f["valid_mask"], dtype=bool)
        if len(rf) == 0:
            continue
        for rid in range(len(rf)):
            area = int(((sm == rid) & vm).sum())
            if area < 5:
                continue
            all_embeds.append(rf[rid])
            all_fids.append(fi)
            all_areas.append(area)

    E = F.normalize(torch.tensor(np.stack(all_embeds, axis=0), device=device, dtype=torch.float32), dim=-1)
    fids = torch.tensor(all_fids, device=device, dtype=torch.long)
    M = E.shape[0]

    sim = E @ E.T
    other_frame = fids[:, None] != fids[None, :]
    sim_other = torch.where(other_frame, sim, torch.full_like(sim, -2.0))

    min_support_frames = max(2, min(3, n_frames // 5))
    frame_match_counts = torch.zeros(M, device=device, dtype=torch.long)
    for fj in range(n_frames):
        col_mask = fids == fj
        if not col_mask.any():
            continue
        max_sim_fj = sim_other[:, col_mask].max(dim=1).values
        frame_match_counts += (max_sim_fj >= 0.84).long()

    is_inlier = (frame_match_counts + 1) >= min_support_frames
    if int(is_inlier.sum().item()) < 3:
        is_inlier = torch.ones(M, device=device, dtype=torch.bool)

    inlier_idxs = torch.where(is_inlier)[0]
    support_scores = frame_match_counts[inlier_idxs].float() + 0.001 * torch.tensor(
        [all_areas[int(i)] for i in inlier_idxs.cpu().tolist()], device=device, dtype=torch.float32
    ).clamp(max=500.0)
    order = inlier_idxs[torch.argsort(support_scores, descending=True)]

    proto_list: List[torch.Tensor] = []
    proto_members: List[List[int]] = []
    merge_thr = 0.84

    for idx_t in order:
        idx = int(idx_t.item())
        vec = E[idx]
        if not proto_list:
            proto_list.append(vec.clone())
            proto_members.append([idx])
            continue
        P_mat = torch.stack(proto_list, dim=0)
        sims = P_mat @ vec
        best_s, best_k = float(sims.max().item()), int(sims.argmax().item())
        if best_s >= merge_thr:
            proto_members[best_k].append(idx)
            proto_list[best_k] = F.normalize(E[proto_members[best_k]].mean(dim=0), dim=-1)
        else:
            proto_list.append(vec.clone())
            proto_members.append([idx])

    valid_protos = []
    for mems in proto_members:
        if len({all_fids[m] for m in mems}) >= min_support_frames:
            valid_protos.append(F.normalize(E[mems].mean(dim=0), dim=-1))
    if not valid_protos:
        valid_protos = proto_list
    prototypes = torch.stack(valid_protos, dim=0)

    # Trimmed-mean prototype refinement
    inlier_E = E[is_inlier]
    assign = (inlier_E @ prototypes.T).argmax(dim=-1)
    refined = []
    for k in range(prototypes.shape[0]):
        mk = assign == k
        if mk.any():
            sub = inlier_E[mk]
            sc = sub @ prototypes[k]
            keep_n = max(1, int(math.ceil(0.8 * sub.shape[0])))
            top_idx = torch.topk(sc, keep_n).indices
            refined.append(F.normalize(sub[top_idx].mean(dim=0), dim=-1))
    prototypes = torch.stack(refined, dim=0)

    frame_region_proto: List[np.ndarray] = []
    frame_region_clean: List[np.ndarray] = []
    for f in frames:
        rf = np.asarray(f["region_features"], dtype=np.float32)
        R_f = len(rf)
        if R_f == 0:
            frame_region_proto.append(np.zeros((0,), dtype=np.int32))
            frame_region_clean.append(np.zeros((0,), dtype=bool))
            continue
        rf_t = F.normalize(torch.from_numpy(rf).to(device), dim=-1)
        sims = rf_t @ prototypes.T
        best_sim, best_k = sims.max(dim=-1)
        clean = best_sim >= 0.84
        p_ids = torch.where(clean, best_k, torch.full_like(best_k, -1))
        frame_region_proto.append(p_ids.cpu().numpy().astype(np.int32))
        frame_region_clean.append(clean.cpu().numpy().astype(bool))

    return prototypes, frame_region_proto, frame_region_clean


def _train_blend_safe_autoencoder(
    prototypes: torch.Tensor,
    frames: List[Dict[str, Any]],
    frame_region_proto: List[np.ndarray],
    D: int,
    device: torch.device,
) -> Tuple[Autoencoder, torch.Tensor]:
    """Fast prototype-balanced, alpha-blend-safe (mixup-regularized) 512-D <-> 3-D Autoencoder."""
    K = prototypes.shape[0]
    target_z = _fibonacci_sphere_codes(K, device)
    mean_proto = F.normalize(prototypes.mean(dim=0, keepdim=True), dim=-1)

    cluster_samples, cluster_targets_z, cluster_targets_p = [], [], []
    for k in range(K):
        vecs = [prototypes[k]]
        for f, rp in zip(frames, frame_region_proto):
            rf = np.asarray(f["region_features"], dtype=np.float32)
            for i in np.where(rp == k)[0]:
                vecs.append(F.normalize(torch.from_numpy(rf[int(i)]).to(device), dim=-1))
        v_stack = torch.stack(vecs, dim=0)
        n_rep = 20
        sel = torch.arange(n_rep, device=device) % v_stack.shape[0]
        cluster_samples.append(v_stack[sel])
        cluster_targets_z.append(target_z[k : k + 1].expand(n_rep, 3))
        cluster_targets_p.append(prototypes[k : k + 1].expand(n_rep, D))

    X_clean = torch.cat(cluster_samples, dim=0)
    Z_clean = torch.cat(cluster_targets_z, dim=0)
    P_clean = torch.cat(cluster_targets_p, dim=0)

    ae = Autoencoder([128, 64, 32, 3], [64, 128, D], use_agg=True, input_dim=D).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1.0e-2)
    n_steps = 130
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-4)

    pair_i, pair_j = [], []
    for i in range(K):
        for j in range(i + 1, K):
            pair_i.append(i)
            pair_j.append(j)
    has_pairs = len(pair_i) > 0
    if has_pairs:
        pi_t = torch.tensor(pair_i, device=device, dtype=torch.long)
        pj_t = torch.tensor(pair_j, device=device, dtype=torch.long)
        lam_grid = torch.tensor([0.22, 0.38, 0.50, 0.62, 0.78], device=device, dtype=torch.float32)
        lam = lam_grid.view(1, -1, 1)
        Z_mix = (lam * target_z[pi_t].unsqueeze(1) + (1.0 - lam) * target_z[pj_t].unsqueeze(1)).reshape(-1, 3)
        P_mix = F.normalize(
            (lam * prototypes[pi_t].unsqueeze(1) + (1.0 - lam) * prototypes[pj_t].unsqueeze(1)).reshape(-1, D), dim=-1
        )

    Z_zero = torch.zeros((1, 3), device=device, dtype=torch.float32)

    ae.train()
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        z_enc = ae.encode(X_clean)
        l_enc = (1.0 - F.cosine_similarity(z_enc, Z_clean, dim=-1)).mean() + F.mse_loss(z_enc, Z_clean)

        dec_clean = ae.decode(Z_clean + torch.randn_like(Z_clean) * 0.04)
        dec_proto = ae.decode(target_z)
        l_dec = (
            (1.0 - F.cosine_similarity(dec_clean, P_clean, dim=-1)).mean()
            + 2.0 * (1.0 - F.cosine_similarity(dec_proto, prototypes, dim=-1)).mean()
            + 0.5 * F.mse_loss(dec_proto, prototypes)
        )
        l_mix = (1.0 - F.cosine_similarity(ae.decode(Z_mix), P_mix, dim=-1)).mean() if has_pairs else l_dec.new_tensor(0.0)
        l_zero = (1.0 - F.cosine_similarity(ae.decode(Z_zero), mean_proto, dim=-1)).mean()
        (l_enc + 2.0 * l_dec + 1.2 * l_mix + 0.2 * l_zero).backward()
        opt.step()
        sched.step()

    ae.eval()
    with torch.no_grad():
        proto_codes = ae.encode(prototypes)
    return ae, proto_codes


def _fit_irls_ridge_basis(
    ts: np.ndarray, Y: np.ndarray, reg_accel: float = 0.08, reg_hi: float = 0.20, n_irls: int = 3
) -> np.ndarray:
    """Huber-IRLS regularized temporal basis regression on well-conditioned 7-D basis."""
    ts_t = torch.tensor(ts, dtype=torch.float32)
    Phi = evaluate_temporal_basis(ts_t).numpy().astype(np.float64)  # [M, 7]
    Y64 = Y.astype(np.float64)
    t_grid = torch.linspace(0.0, 1.0, 21)
    Phi_g = evaluate_temporal_basis(t_grid).numpy().astype(np.float64)
    D2 = Phi_g[2:] - 2.0 * Phi_g[1:-1] + Phi_g[:-2]
    M_acc = (D2.T @ D2) / float(D2.shape[0])
    # [1, tc, tc^2, sin(2pi t), cos(2pi t)-1, sin(4pi t), cos(4pi t)-1]
    diag_reg = np.array([1e-4, 5e-3, 3e-2, 1e-2, 1e-2, 1.2e-1, 1.2e-1], dtype=np.float64)
    R_pen = reg_accel * M_acc + reg_hi * np.diag(diag_reg)

    w = np.ones(len(ts), dtype=np.float64)
    W = np.zeros((BASIS_DIM, Y.shape[1]), dtype=np.float64)
    for _ in range(n_irls):
        Phi_w = Phi * w[:, None]
        A = Phi_w.T @ Phi + R_pen
        rhs = Phi_w.T @ Y64
        W = np.linalg.solve(A, rhs)
        res = np.linalg.norm(Phi @ W - Y64, axis=-1)
        scale = max(float(np.median(res)) * 1.5, 1.2)
        w = np.where(res <= scale, 1.0, scale / (res + 1e-8))
    return W.T.astype(np.float32)  # [C, B]


def _rodrigues_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 0.99999:
        return np.eye(3, dtype=np.float32)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-6:
        return np.eye(3, dtype=np.float32)
    k = axis / s
    K_mat = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return (np.eye(3) + s * K_mat + (1.0 - c) * (K_mat @ K_mat)).astype(np.float32)


def _fast_voxel_fuse(
    pts: np.ndarray, cols: np.ndarray, langs: np.ndarray, voxel_mm: float, max_pts: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast deterministic voxel median/trimmed-mean fusion rejecting transient smoke/glare/bleeding colors."""
    if len(pts) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    q = np.floor(pts / voxel_mm).astype(np.int64)
    q_shift = q - q.min(axis=0, keepdims=True)
    keys = q_shift[:, 0] + q_shift[:, 1] * 4096 + q_shift[:, 2] * (4096 * 4096)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    pts_s, cols_s, langs_s = pts[order], cols[order], langs[order]
    _, idx_start, counts = np.unique(keys_s, return_index=True, return_counts=True)
    n_vox = len(idx_start)

    # Subsample voxels BEFORE median loop if n_vox > max_pts!
    vox_idxs = np.linspace(0, n_vox - 1, max_pts, dtype=np.int64) if n_vox > max_pts else np.arange(n_vox, dtype=np.int64)
    out_pts = np.empty((len(vox_idxs), 3), dtype=np.float32)
    out_cols = np.empty((len(vox_idxs), 3), dtype=np.float32)
    out_langs = np.empty((len(vox_idxs), 3), dtype=np.float32)

    for oi, vi in enumerate(vox_idxs):
        s = int(idx_start[vi])
        c = int(counts[vi])
        if c == 1:
            out_pts[oi] = pts_s[s]
            out_cols[oi] = cols_s[s]
            out_langs[oi] = langs_s[s]
        else:
            e = s + c
            out_pts[oi] = np.median(pts_s[s:e], axis=0)
            out_cols[oi] = np.median(cols_s[s:e], axis=0)
            out_langs[oi] = langs_s[s]  # all points in same cluster share prototype code
    return out_pts, out_cols, out_langs


class SurgicalSceneEngine:
    """Principled 4D semantic surgical Gaussian Splatting engine."""

    def __init__(self, device: str = "cuda", seed: int = 42) -> None:
        self.device = torch.device(device)
        self.seed = int(seed)

    def _seed_all(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _build_canonical_4d_initialization(
        self,
        frames: List[Dict[str, Any]],
        seed_depth_masks: List[np.ndarray],
        frame_region_proto: List[np.ndarray],
        frame_region_clean: List[np.ndarray],
        proto_codes_np: np.ndarray,
    ) -> Tuple[BasicPointCloud, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Unsupervised 3D geometric-semantic outlier rejection + 4D trajectory-aware canonical fusion.

        Also updates `frame_region_clean` in-place to reject 3D-inconsistent VLM-corrupted regions!
        Returns (pcd, init_langs, init_coefs, init_scales, init_entry, dynamic_zone_mask, has_dynamic_zone).
        """
        K_proto = proto_codes_np.shape[0]
        n_frames = len(frames)
        times = np.array([float(f["time"]) for f in frames], dtype=np.float32)

        # World-frame-invariant mean camera origin and optical forward axis (+Z_cam in world coords)
        cam_positions = np.stack([-(np.asarray(f["R"], dtype=np.float32) @ np.asarray(f["T"], dtype=np.float32)) for f in frames], axis=0)
        cam_fwds = np.stack([np.asarray(f["R"], dtype=np.float32)[:, 2] for f in frames], axis=0)
        mean_cam_pos = cam_positions.mean(axis=0).astype(np.float32)
        mean_cam_fwd = cam_fwds.mean(axis=0).astype(np.float32)
        mean_cam_fwd = mean_cam_fwd / (float(np.linalg.norm(mean_cam_fwd)) + 1e-8)

        def proj_depth(pts_arr: np.ndarray) -> np.ndarray:
            return (pts_arr - mean_cam_pos[None, :]) @ mean_cam_fwd

        # Step 1: Extract PER-REGION 3D point clouds (keep regions separate for 3D outlier filtering!)
        # Erode region masks by 1 pixel when extracting seed 3D points to reject 1-px segmentation boundary bleed
        # across sharp foreground-instrument / background-bed depth discontinuities!
        region_records: Dict[int, List[Dict[str, Any]]] = {k: [] for k in range(K_proto)}
        H_img, W_img = frames[0]["rgb"].shape[:2]

        for fi, f in enumerate(frames):
            sm = np.asarray(f["seg_map"], dtype=np.int32)
            rp = frame_region_proto[fi]
            rc = frame_region_clean[fi]
            depth = np.asarray(f["depth_mm"], dtype=np.float32)
            rgb = np.asarray(f["rgb"], dtype=np.float32)
            K_mat = np.asarray(f["K"], dtype=np.float32)
            R_mat = np.asarray(f["R"], dtype=np.float32)
            T_mat = np.asarray(f["T"], dtype=np.float32)
            cam_pos = -(R_mat @ T_mat)
            seed_m = seed_depth_masks[fi]

            # 4-connected + diagonal interior mask where all 3x3 neighbors share the same region ID
            sm_pad = np.pad(sm, 1, mode="edge")
            same_3x3 = np.ones((H_img, W_img), dtype=bool)
            for dy_e in (0, 1, 2):
                for dx_e in (0, 1, 2):
                    if dy_e == 1 and dx_e == 1:
                        continue
                    same_3x3 &= sm_pad[dy_e : dy_e + H_img, dx_e : dx_e + W_img] == sm

            for rid in range(len(rp)):
                if not rc[rid]:
                    continue
                k = int(rp[rid])
                mk_raw = (sm == rid) & seed_m
                raw_cnt = int(mk_raw.sum())
                if raw_cnt < 16:
                    continue
                mk_int = mk_raw & same_3x3
                int_cnt = int(mk_int.sum())
                mk = mk_int if int_cnt >= max(24, int(0.45 * raw_cnt)) else mk_raw
                ys, xs = np.where(mk)
                z = depth[ys, xs]
                p_cam = np.stack([(xs - K_mat[0, 2]) / K_mat[0, 0] * z, (ys - K_mat[1, 2]) / K_mat[1, 1] * z, z], axis=-1)
                p_w = (p_cam - T_mat[None, :]) @ R_mat.T
                cols_r = rgb[ys, xs]
                ray_d = p_w - cam_pos[None, :]
                ray_d = ray_d / (np.linalg.norm(ray_d, axis=-1, keepdims=True) + 1e-8)
                # Trim isolated depth-bleed outliers when interior erosion was skipped (thin structures)
                if mk is mk_raw and len(p_w) >= 24:
                    d_r = proj_depth(p_w)
                    dm_r = float(np.median(d_r))
                    dmad_r = max(float(np.median(np.abs(d_r - dm_r))) * 1.4826, 2.0)
                    keep_r = np.abs(d_r - dm_r) <= max(3.5 * dmad_r, 8.5)
                    if int(keep_r.sum()) >= 16:
                        p_w = p_w[keep_r]
                        cols_r = cols_r[keep_r]
                        ray_d = ray_d[keep_r]
                region_records[k].append(
                    {
                        "fi": fi,
                        "rid": rid,
                        "pts": p_w.astype(np.float32),
                        "cols": cols_r.astype(np.float32),
                        "dirs": ray_d.astype(np.float32),
                        "z_med": float(np.median(proj_depth(p_w))),
                        "centroid": np.median(p_w, axis=0).astype(np.float32),
                    }
                )

        # Step 2: 3D Spatiotemporal Continuity Cross-Consistency Outlier Rejection!
        # True anatomical/instrument structures exhibit smooth 3D continuity across neighboring frames,
        # whereas VLM-corrupted misassigned patches jump randomly across depth & quadrants.
        sorted_t = np.sort(times)
        med_dt = float(np.median(np.diff(sorted_t))) if len(sorted_t) > 1 else 0.2
        dt_thr = max(0.35, 2.6 * med_dt)

        cluster_frame_pts: Dict[int, Dict[int, np.ndarray]] = {k: {} for k in range(K_proto)}
        cluster_frame_cols: Dict[int, Dict[int, np.ndarray]] = {k: {} for k in range(K_proto)}
        cluster_frame_dirs: Dict[int, Dict[int, np.ndarray]] = {k: {} for k in range(K_proto)}

        for k in range(K_proto):
            recs = region_records[k]
            if not recs:
                continue
            n_recs = len(recs)
            c_all = np.stack([r["centroid"] for r in recs], axis=0)  # [R, 3]
            z_all = np.array([r["z_med"] for r in recs], dtype=np.float32)
            t_all = np.array([times[r["fi"]] for r in recs], dtype=np.float32)
            f_all = np.array([r["fi"] for r in recs], dtype=np.int32)

            # Spatiotemporal 3D support: count distinct other frames within 22 mm in 3D and |dt| <= dt_thr
            d3 = np.linalg.norm(c_all[:, None, :] - c_all[None, :, :], axis=-1)
            dt = np.abs(t_all[:, None] - t_all[None, :])
            dz = np.abs(z_all[:, None] - z_all[None, :])
            diff_f = f_all[:, None] != f_all[None, :]
            nbr_mat = diff_f & (d3 <= 22.0) & (dz <= 13.0) & (dt <= dt_thr)
            support = np.array([len(set(f_all[nbr_mat[i]].tolist())) for i in range(n_recs)], dtype=np.int32)

            # Keep regions belonging to the temporally-supported 3D mode (support >= 2 if possible)
            min_sup = 2 if int((support >= 2).sum()) >= 3 else (1 if int((support >= 1).sum()) >= 2 else 0)
            supported_mask = support >= min_sup

            # Refine Z consistency around the supported mode
            z_mode = float(np.median(z_all[supported_mask]))
            z_mad = max(float(np.median(np.abs(z_all[supported_mask] - z_mode))) * 1.4826, 2.5)
            z_thr = min(max(3.5 * z_mad, 9.0), 15.0)

            n_distinct_f = len(set(f_all[supported_mask].tolist()))
            is_compact = (int(supported_mask.sum()) / max(n_distinct_f, 1)) <= 1.8
            if is_compact and int(supported_mask.sum()) >= 4:
                c_med = np.median(c_all[supported_mask], axis=0)
                dists = np.linalg.norm(c_all[supported_mask] - c_med[None, :], axis=-1)
                d_mad = max(float(np.median(dists)) * 1.4826, 5.0)
                d_thr = max(3.5 * d_mad, 26.0)
            else:
                c_med = None
                d_thr = 1e9

            by_frame: Dict[int, List[Dict[str, Any]]] = {}
            for ri, r in enumerate(recs):
                bad_sup = not bool(supported_mask[ri])
                bad_z = abs(r["z_med"] - z_mode) > z_thr
                bad_d = (c_med is not None) and (float(np.linalg.norm(r["centroid"] - c_med)) > d_thr)
                if bad_sup or bad_z or bad_d:
                    frame_region_clean[r["fi"]][r["rid"]] = False
                    frame_region_proto[r["fi"]][r["rid"]] = -1
                    continue
                by_frame.setdefault(r["fi"], []).append(r)

            for fi, rlist in by_frame.items():
                cluster_frame_pts[k][fi] = np.concatenate([r["pts"] for r in rlist], axis=0)
                cluster_frame_cols[k][fi] = np.concatenate([r["cols"] for r in rlist], axis=0)
                cluster_frame_dirs[k][fi] = np.concatenate([r["dirs"] for r in rlist], axis=0)

        # Estimate anterior organ-dome depth reference along mean camera optical axis (world-frame invariant)
        all_scene_d_parts = [
            proj_depth(pts)
            for k in range(K_proto)
            for pts in cluster_frame_pts[k].values()
            if len(pts) > 0
        ]
        if all_scene_d_parts:
            all_scene_d = np.concatenate(all_scene_d_parts, axis=0)
            bed_dome_d = float(np.percentile(all_scene_d, 30.0))
        else:
            bed_dome_d = 110.0

        # Estimate 1-D global soft-tissue respiratory heave strictly along mean camera optical axis
        # inside a fixed world-space central cylinder (||p_perp|| <= 24 mm) immune to camera orbit cropping!
        t_eval = torch.linspace(0.0, 1.0, 17)
        W_bed_resp = np.zeros((3, BASIS_DIM), dtype=np.float32)
        resp_ts, resp_zs = [], []
        for fi in range(n_frames):
            pts_f_list = [
                cluster_frame_pts[k][fi]
                for k in range(K_proto)
                if fi in cluster_frame_pts[k] and len(cluster_frame_pts[k][fi]) > 0
            ]
            if not pts_f_list:
                continue
            pts_f = np.concatenate(pts_f_list, axis=0)
            rel_f = pts_f - mean_cam_pos[None, :]
            d_f = rel_f @ mean_cam_fwd
            p_perp = rel_f - d_f[:, None] * mean_cam_fwd[None, :]
            r_perp = np.linalg.norm(p_perp, axis=-1)
            bed_c = (d_f >= (bed_dome_d - 10.0)) & (r_perp <= 24.0)
            if int(bed_c.sum()) >= 40:
                resp_ts.append(float(times[fi]))
                resp_zs.append(float(np.median(d_f[bed_c])))
        if len(resp_ts) >= 5:
            resp_ts_arr = np.array(resp_ts, dtype=np.float32)
            resp_zs_arr = np.array(resp_zs, dtype=np.float32)
            dz_resp = resp_zs_arr - float(np.median(resp_zs_arr))
            W_z = _fit_irls_ridge_basis(resp_ts_arr, dz_resp[:, None], reg_accel=0.18, reg_hi=0.45)
            Phi_chk = evaluate_temporal_basis(t_eval).numpy()
            amp = float(np.abs(Phi_chk @ W_z.T).max())
            if amp > 5.5:
                W_z = W_z * (5.5 / amp)
            W_bed_resp = (mean_cam_fwd[:, None] * W_z[0:1, :]).astype(np.float32)

        all_pts, all_cols, all_langs, all_coefs, all_scales, all_entry, all_is_tool = [], [], [], [], [], [], []
        dynamic_zone_centers: List[np.ndarray] = []

        for k in range(K_proto):
            f_dict = cluster_frame_pts[k]
            vis_frames = sorted(f_dict.keys())
            if not vis_frames:
                continue

            c_arr = np.stack([np.median(f_dict[fi], axis=0) for fi in vis_frames], axis=0)
            t_arr = np.array([times[fi] for fi in vis_frames], dtype=np.float32)
            d_meds = [float(np.median(proj_depth(f_dict[fi]))) for fi in vis_frames]
            d_p10s = [float(np.percentile(proj_depth(f_dict[fi]), 10.0)) for fi in vis_frames]
            d_med_k = float(np.median(d_meds))
            d_p10_k = float(np.median(d_p10s))
            areas = [len(f_dict[fi]) for fi in vis_frames]
            mean_area = float(np.mean(areas))
            med_area = float(np.median(areas))

            first_t = float(t_arr[0])
            # Physics-grounded separation: instruments float well anterior to the organ dome and extend toward
            # anterior trocar ports, whereas thin vessels rest directly on top of the organ dome.
            is_anterior = (d_med_k < (bed_dome_d - 11.5)) and (d_p10_k < (bed_dome_d - 16.0))
            is_rigid_tool = is_anterior
            # Robust dynamic surface patch detector (immune to a single corrupted VLM frame at t=0 and coarse sampling!):
            early_cut = max(0.18, float(sorted_t[0]) + 0.01)
            early_areas = [areas[i] for i, tv in enumerate(t_arr) if tv <= early_cut]
            late_areas = [areas[i] for i, tv in enumerate(t_arr) if tv >= 0.60]
            early_mean = float(np.mean(early_areas)) if early_areas else 0.0
            late_mean = float(np.mean(late_areas)) if late_areas else 0.0
            is_dynamic_surface_patch = (
                (not is_anterior)
                and (late_mean > 60.0)
                and (late_mean < 0.16 * float(H_img * W_img))
                and (early_mean < 0.20 * late_mean)
                and (float(np.median(t_arr)) > 0.50 or first_t > 0.12)
            )

            if is_dynamic_surface_patch:
                # Record spatial center of dynamic cautery/coagulation zone so underlying bed Gaussians can deform semantically!
                dynamic_zone_centers.append(np.median(c_arr, axis=0))
                continue

            if is_rigid_tool:
                # Filter any residual background-bed boundary-leak points per frame BEFORE shaft/tip tracking & fusion!
                clean_tool_pts: Dict[int, np.ndarray] = {}
                clean_tool_cols: Dict[int, np.ndarray] = {}
                clean_tool_dirs: Dict[int, np.ndarray] = {}
                for fi in vis_frames:
                    pts_raw = f_dict[fi]
                    cols_raw = cluster_frame_cols[k][fi]
                    dirs_raw = cluster_frame_dirs[k][fi]
                    d_raw = proj_depth(pts_raw)
                    fg_m = d_raw < (bed_dome_d - 5.0)
                    if int(fg_m.sum()) >= 20:
                        clean_tool_pts[fi] = pts_raw[fg_m]
                        clean_tool_cols[fi] = cols_raw[fg_m]
                        clean_tool_dirs[fi] = dirs_raw[fg_m]
                    else:
                        clean_tool_pts[fi] = pts_raw
                        clean_tool_cols[fi] = cols_raw
                        clean_tool_dirs[fi] = dirs_raw

                tool_areas = [len(clean_tool_pts[fi]) for fi in vis_frames]
                tool_med_area = float(np.median(tool_areas))

                # Track BOTH distal tip & shaft axis using robust Huber-IRLS ridge regression on non-truncated frames!
                good_idx = [i for i, a in enumerate(tool_areas) if a >= 0.35 * tool_med_area]
                if len(good_idx) < min(4, len(vis_frames)):
                    good_idx = list(range(len(vis_frames)))
                fit_frames = [vis_frames[i] for i in good_idx]
                fit_times = t_arr[good_idx]

                tips, axes = [], []
                prev_ax = None
                for fi in fit_frames:
                    pts = clean_tool_pts[fi]
                    mu = pts.mean(axis=0)
                    centered = pts - mu
                    if len(pts) >= 10:
                        _, _, vt = np.linalg.svd(centered, full_matrices=False)
                        ax = vt[0]
                    else:
                        ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    proj = centered @ ax
                    p_hi = pts[int(np.argmax(proj))]
                    p_lo = pts[int(np.argmin(proj))]
                    if prev_ax is None:
                        if float(proj_depth(p_lo[None, :])[0]) > float(proj_depth(p_hi[None, :])[0]):
                            ax = -ax
                            proj = -proj
                    else:
                        if float(np.dot(ax, prev_ax)) < 0.0:
                            ax = -ax
                            proj = -proj
                    prev_ax = ax.copy()
                    q96 = np.percentile(proj, 96.0)
                    tip = np.median(pts[proj >= q96], axis=0)
                    tips.append(tip.astype(np.float32))
                    axes.append(ax.astype(np.float32))

                tips_arr = np.stack(tips, axis=0)
                axes_arr = np.stack(axes, axis=0)
                W_tip = _fit_irls_ridge_basis(fit_times, tips_arr, reg_accel=0.08, reg_hi=0.20)
                W_ax = _fit_irls_ridge_basis(fit_times, axes_arr, reg_accel=0.10, reg_hi=0.25)

                best_local = int(np.argmax(tool_areas))
                t_ref = float(t_arr[best_local])
                phi_ref = evaluate_temporal_basis(torch.tensor(t_ref)).numpy()
                tip_ref = W_tip @ phi_ref
                ax_ref = W_ax @ phi_ref
                ax_ref = ax_ref / (np.linalg.norm(ax_ref) + 1e-12)

                unwarped_pts, unwarped_cols = [], []
                for idx_loc, fi in enumerate(vis_frames):
                    pts = clean_tool_pts[fi]
                    cols = clean_tool_cols[fi]
                    dirs = clean_tool_dirs[fi]
                    phi_f = evaluate_temporal_basis(torch.tensor(float(t_arr[idx_loc]))).numpy()
                    tip_f = W_tip @ phi_f
                    ax_f = W_ax @ phi_f
                    ax_f = ax_f / (np.linalg.norm(ax_f) + 1e-12)
                    R_to_ref = _rodrigues_between(ax_f, ax_ref)
                    # Front surface + cylindrical interior/rear completion (+2.1 mm along ray) for solid oblique views!
                    p_front = (pts - tip_f[None, :]) @ R_to_ref.T + tip_ref[None, :]
                    p_core = (pts + 2.1 * dirs - tip_f[None, :]) @ R_to_ref.T + tip_ref[None, :]
                    unwarped_pts.append(p_front.astype(np.float32))
                    unwarped_pts.append(p_core.astype(np.float32))
                    unwarped_cols.append(cols)
                    unwarped_cols.append(cols * 0.90)

                u_pts = np.concatenate(unwarped_pts, axis=0)
                u_cols = np.concatenate(unwarped_cols, axis=0)
                u_langs = np.broadcast_to(proto_codes_np[k : k + 1], (len(u_pts), 3)).copy()
                f_pts, f_cols, f_langs = _fast_voxel_fuse(u_pts, u_cols, u_langs, voxel_mm=1.22, max_pts=440)
                n_k = len(f_pts)
                if n_k == 0:
                    continue

                Phi_eval = evaluate_temporal_basis(t_eval).numpy()
                deltas = np.empty((len(t_eval), n_k, 3), dtype=np.float32)
                for m_i in range(len(t_eval)):
                    tip_m = W_tip @ Phi_eval[m_i]
                    ax_m = W_ax @ Phi_eval[m_i]
                    ax_m = ax_m / (np.linalg.norm(ax_m) + 1e-12)
                    R_m = _rodrigues_between(ax_ref, ax_m)
                    p_m = (f_pts - tip_ref[None, :]) @ R_m.T + tip_m[None, :]
                    deltas[m_i] = p_m - f_pts

                diag_reg = np.array([1e-4, 5e-3, 3e-2, 1e-2, 1e-2, 1.2e-1, 1.2e-1], dtype=np.float64)
                A_mat = Phi_eval.T @ Phi_eval + 0.02 * np.diag(diag_reg)
                W_flat = np.linalg.solve(A_mat, Phi_eval.T @ deltas.reshape(len(t_eval), -1))
                W_xyz = W_flat.T.reshape(n_k, 3, BASIS_DIM).astype(np.float32)

                coefs_k = np.zeros((n_k, 13, BASIS_DIM), dtype=np.float32)
                coefs_k[:, :3, :] = W_xyz
                scales_k = np.full((n_k, 3), 0.92, dtype=np.float32)
                # Robust mid-sequence tool entry detection (immune to empty lists, coarse sampling & single corrupted frame)
                early_tool = [areas[i] for i, tv in enumerate(t_arr) if tv <= early_cut]
                late_tool = [areas[i] for i, tv in enumerate(t_arr) if tv >= 0.55]
                early_m = float(np.mean(early_tool)) if early_tool else 0.0
                late_m = float(np.mean(late_tool)) if late_tool else 1.0
                if (early_m < 0.12 * max(late_m, 1.0)) and first_t > 0.14:
                    entry_t = first_t - 0.04
                else:
                    entry_t = -1.0
                entry_k = np.full((n_k,), entry_t, dtype=np.float32)

                all_pts.append(f_pts)
                all_cols.append(f_cols)
                all_langs.append(f_langs)
                all_coefs.append(coefs_k)
                all_scales.append(scales_k)
                all_entry.append(entry_k)
                all_is_tool.append(np.ones(n_k, dtype=bool))
            else:
                # Soft-tissue canonical fusion:
                # Use world-frame-invariant 1-D central respiratory depth heave (zero XY viewport-cropping drift!)
                # on large beds/organs, and bounded 3D fit on compact vessels; differentiable 4DGS then refines
                # spatially-varying respiration + peristalsis + localized traction directly from rays.
                if mean_area >= 1800:
                    W_c = (0.55 * W_bed_resp).astype(np.float32)
                else:
                    W_c = W_bed_resp.copy()
                if mean_area < 450 and len(t_arr) >= 5:
                    good_v = [i for i, a in enumerate(areas) if a >= 0.45 * med_area]
                    if len(good_v) >= 5:
                        c_sub = c_arr[good_v]
                        t_sub = t_arr[good_v]
                        c_med_v = np.median(c_sub, axis=0, keepdims=True)
                        W_fit = _fit_irls_ridge_basis(t_sub, c_sub - c_med_v, reg_accel=0.28, reg_hi=0.60)
                        Phi_chk = evaluate_temporal_basis(t_eval).numpy()
                        disp_chk = Phi_chk @ W_fit.T  # [17, 3]
                        max_d = float(np.linalg.norm(disp_chk, axis=-1).max())
                        if max_d > 6.5:
                            W_fit = W_fit * (6.5 / max_d)
                        W_c = W_fit

                unwarped_pts, unwarped_cols = [], []
                for idx_loc, fi in enumerate(vis_frames):
                    pts = f_dict[fi]
                    cols = cluster_frame_cols[k][fi]
                    phi_f = evaluate_temporal_basis(torch.tensor(float(t_arr[idx_loc]))).numpy()
                    disp_f = W_c @ phi_f
                    unwarped_pts.append((pts - disp_f[None, :]).astype(np.float32))
                    unwarped_cols.append(cols)

                u_pts = np.concatenate(unwarped_pts, axis=0)
                u_cols = np.concatenate(unwarped_cols, axis=0)
                u_langs = np.broadcast_to(proto_codes_np[k : k + 1], (len(u_pts), 3)).copy()

                if mean_area < 550:
                    vox_mm, max_k, s_init = 1.12, 360, 0.96
                elif mean_area < 1800:
                    vox_mm, max_k, s_init = 1.55, 560, 1.32
                else:
                    vox_mm, max_k, s_init = 1.88, 1250, 1.62

                f_pts, f_cols, f_langs = _fast_voxel_fuse(u_pts, u_cols, u_langs, voxel_mm=vox_mm, max_pts=max_k)
                n_k = len(f_pts)
                if n_k == 0:
                    continue
                coefs_k = np.zeros((n_k, 13, BASIS_DIM), dtype=np.float32)
                coefs_k[:, :3, :] = W_c[None, :, :]
                scales_k = np.full((n_k, 3), s_init, dtype=np.float32)
                entry_k = np.full((n_k,), -1.0, dtype=np.float32)

                all_pts.append(f_pts)
                all_cols.append(f_cols)
                all_langs.append(f_langs)
                all_coefs.append(coefs_k)
                all_scales.append(scales_k)
                all_entry.append(entry_k)
                all_is_tool.append(np.zeros(n_k, dtype=bool))

        if not all_pts:
            # Safe degenerate fallback
            f0 = frames[0]
            dep0 = np.asarray(f0["depth_mm"], dtype=np.float32)
            vm0 = np.asarray(f0["valid_mask"], dtype=bool) & (dep0 > 5.0)
            ys, xs = np.where(vm0)
            sel = np.linspace(0, max(len(xs) - 1, 0), min(500, max(len(xs), 1)), dtype=np.int64)
            K0, R0, T0 = np.asarray(f0["K"], np.float32), np.asarray(f0["R"], np.float32), np.asarray(f0["T"], np.float32)
            z0 = dep0[ys[sel], xs[sel]] if len(xs) > 0 else np.full((100,), 110.0, np.float32)
            if len(xs) > 0:
                pc0 = np.stack([(xs[sel] - K0[0, 2]) / K0[0, 0] * z0, (ys[sel] - K0[1, 2]) / K0[1, 1] * z0, z0], axis=-1)
                pts_cat = ((pc0 - T0[None, :]) @ R0.T).astype(np.float32)
                cols_cat = np.asarray(f0["rgb"], np.float32)[ys[sel], xs[sel]]
            else:
                pts_cat = np.tile(mean_cam_pos + 110.0 * mean_cam_fwd, (100, 1)).astype(np.float32)
                cols_cat = np.full((100, 3), 0.5, dtype=np.float32)
            n_fb = len(pts_cat)
            langs_cat = np.broadcast_to(proto_codes_np[0:1], (n_fb, 3)).copy()
            coefs_cat = np.zeros((n_fb, 13, BASIS_DIM), dtype=np.float32)
            scales_cat = np.full((n_fb, 3), 1.5, dtype=np.float32)
            entry_cat = np.full((n_fb,), -1.0, dtype=np.float32)
            is_tool_cat = np.zeros(n_fb, dtype=bool)
        else:
            pts_cat = np.concatenate(all_pts, axis=0)
            cols_cat = np.concatenate(all_cols, axis=0)
            langs_cat = np.concatenate(all_langs, axis=0)
            coefs_cat = np.concatenate(all_coefs, axis=0)
            scales_cat = np.concatenate(all_scales, axis=0)
            entry_cat = np.concatenate(all_entry, axis=0)
            is_tool_cat = np.concatenate(all_is_tool, axis=0)

        # Mark bed Gaussians near any detected dynamic semantic surface zone (world-frame invariant 3D radius!)
        has_dynamic = len(dynamic_zone_centers) > 0
        dyn_mask = np.zeros(len(pts_cat), dtype=bool)
        if has_dynamic:
            for ctr in dynamic_zone_centers:
                d_3d = np.linalg.norm(pts_cat - ctr[None, :], axis=-1)
                dyn_mask |= (~is_tool_cat) & (d_3d < 22.0)

        pcd = BasicPointCloud(points=pts_cat, colors=cols_cat, normals=np.zeros_like(pts_cat))
        return pcd, langs_cat, coefs_cat, scales_cat, entry_cat, dyn_mask, has_dynamic

    def reconstruct_scene(self, train_bundle: Dict[str, Any]) -> Dict[str, Any]:
        self._seed_all()
        frames = train_bundle["frames"]
        H = int(train_bundle["height"])
        W = int(train_bundle["width"])
        D = int(train_bundle["feature_dim"])
        znear = float(train_bundle.get("znear", 5.0))
        zfar = float(train_bundle.get("zfar", 300.0))
        n_frames = len(frames)

        # Stage A: Unsupervised cross-frame VLM outlier rejection + prototype discovery + blend-safe Autoencoder
        prototypes, frame_region_proto, frame_region_clean = _discover_clean_semantic_prototypes(frames, self.device)
        ae, proto_codes = _train_blend_safe_autoencoder(prototypes, frames, frame_region_proto, D, self.device)
        proto_codes_np = proto_codes.detach().cpu().numpy().astype(np.float32)

        # Stage B: Robust depth filtering + 3D geometric-semantic outlier rejection + 4D canonical initialization
        clean_depth_masks: List[np.ndarray] = []
        seed_depth_masks: List[np.ndarray] = []
        for f in frames:
            cm, sm = _clean_depth_map_gpu(
                np.asarray(f["depth_mm"]), np.asarray(f["valid_mask"]), self.device, znear=znear, zfar=zfar
            )
            clean_depth_masks.append(cm)
            seed_depth_masks.append(sm)

        pcd, init_langs, init_coefs, init_scales, init_entry, dyn_mask_np, has_dynamic = self._build_canonical_4d_initialization(
            frames, seed_depth_masks, frame_region_proto, frame_region_clean, proto_codes_np
        )

        hyper = SimpleNamespace(
            ch_num=13,
            curve_num=BASIS_DIM,
            init_param=0.22,
            include_feature=True,
            lang_in_ch=4,
            lang_out_ch_alpha=3,
            lang_out_ch_beta=3,
            slope=2.5,
        )
        n_iters = 200
        opt_cfg = SimpleNamespace(
            percent_dense=0.01,
            position_lr_init=0.085,
            position_lr_final=0.012,
            position_lr_delay_mult=1.0,
            position_lr_max_steps=n_iters,
            deformation_lr_init=0.072,
            deformation_lr_final=0.010,
            deformation_lr_delay_mult=1.0,
            feature_lr=0.026,
            opacity_lr=0.050,
            scaling_lr=0.014,
            rotation_lr=0.007,
            language_feature_lr=0.022,
            language_net_lr=0.010,
        )
        pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)

        gaussians = GaussianModel(sh_degree=1, args=hyper)
        gaussians.enable_color_time_delta = bool(has_dynamic)
        gaussians.create_from_pcd(
            pcd,
            spatial_lr_scale=1.0,
            time_line=1.0,
            init_lang=init_langs,
            init_coefs=init_coefs,
            init_scales=init_scales,
            init_opacity=0.90,
            entry_times=init_entry,
        )
        gaussians.training_setup(opt_cfg)

        init_lang_t = torch.from_numpy(init_langs).to(self.device)
        static_lang_mask = torch.from_numpy(~dyn_mask_np).to(self.device).unsqueeze(-1).float()

        # Semantic-aware spatial kNN graph for local deformation rigidity
        with torch.no_grad():
            xyz0 = gaussians.get_xyz.detach()
            dmat = torch.cdist(xyz0, xyz0)
            dmat.fill_diagonal_(1e9)
            knn_d, knn_idx = torch.topk(dmat, k=6, largest=False, dim=1)
            lang_diff2 = (init_lang_t.unsqueeze(1) - init_lang_t[knn_idx]).pow(2).sum(dim=-1)
            knn_w = torch.exp(-lang_diff2 / 0.16) * torch.exp(-(knn_d * knn_d) / 36.0)
            knn_w = knn_w / knn_w.sum(dim=1, keepdim=True).clamp(min=1e-4)

        # Build per-frame supervision tensors AFTER 3D geometric-semantic outlier rejection!
        cams, gt_langs, lang_weights, seg_maps_t, clean_reg_masks_t, dep_clean_t = [], [], [], [], [], []
        for fi, f in enumerate(frames):
            cd = dict(f)
            cd["height"], cd["width"] = H, W
            cd["znear"] = train_bundle.get("znear", 5.0)
            cd["zfar"] = train_bundle.get("zfar", 300.0)
            cams.append(make_camera(cd, device=str(self.device)))

            sm = np.asarray(f["seg_map"], dtype=np.int64)
            vm = np.asarray(f["valid_mask"], dtype=bool)
            rp = frame_region_proto[fi]
            rc = frame_region_clean[fi]

            lmap = np.zeros((H, W, 3), dtype=np.float32)
            wmap = np.zeros((H, W), dtype=np.float32)
            for rid in range(len(rp)):
                if not rc[rid] or rp[rid] < 0:
                    continue
                rm = (sm == rid) & vm
                area = int(rm.sum())
                if area == 0:
                    continue
                lmap[rm] = proto_codes_np[int(rp[rid])]
                wmap[rm] = float(np.clip((900.0 / max(area, 40)) ** 0.45, 0.7, 3.2))

            gt_langs.append(torch.from_numpy(lmap).permute(2, 0, 1).contiguous().to(self.device))
            lang_weights.append(torch.from_numpy(wmap).unsqueeze(0).to(self.device))
            seg_maps_t.append(torch.from_numpy(sm).to(self.device))
            clean_reg_masks_t.append(torch.from_numpy(rc).to(self.device))
            dep_clean_t.append(torch.from_numpy(clean_depth_masks[fi]).unsqueeze(0).to(self.device))

        bg = torch.zeros(3, dtype=torch.float32, device=self.device)

        # Stage C: Fast end-to-end differentiable 4DGS optimization on GPU
        for it in range(1, n_iters + 1):
            gaussians.update_learning_rate(it)
            if it == 100:
                gaussians.oneupSHdegree()

            epoch = (it - 1) // n_frames
            pos_in_ep = (it - 1) % n_frames
            idx = (pos_in_ep * 7 + epoch * 3) % n_frames

            cam = cams[idx]
            pkg = render_flow(cam, gaussians, pipe, bg, include_feature=True, use_deform=True)
            img = pkg["render"]
            dep = pkg["depth"]
            alpha = pkg["alpha"]
            lang = pkg["render_lang"]

            gt_img = cam.original_image.to(self.device)
            gt_dep = cam.original_depth.to(self.device).unsqueeze(0)
            mask = cam.mask.to(self.device)
            mask_f = mask.float()

            # 1. Spatially-smoothed Patch-IRLS photometric loss
            if it <= 48:
                l_rgb = robust_huber_loss(img, gt_img, delta=0.12, weight_map=mask_f)
            else:
                with torch.no_grad():
                    pix_err = torch.abs(img - gt_img).mean(dim=0, keepdim=True) * mask_f
                    patch_err = F.avg_pool2d(pix_err.unsqueeze(0), kernel_size=9, stride=1, padding=4).squeeze(0)
                    w_photo = mask_f / (1.0 + (patch_err / 0.11).pow(4))
                l_rgb = (torch.abs(img - gt_img) * w_photo).sum() / w_photo.sum().clamp(min=1.0)
                if it % 4 == 0:
                    l_rgb = l_rgb + 0.12 * (1.0 - ssim(img * w_photo, gt_img * w_photo))

            # 2. Alpha-normalized differentiable metric depth loss + viewport alpha coverage
            dmask = dep_clean_t[idx] & mask
            if int(dmask.sum().item()) > 30:
                l_dep = robust_huber_loss(dep / 25.0, gt_dep / 25.0, delta=0.07, weight_map=dmask.float()) * 2.8
            else:
                l_dep = img.new_tensor(0.0)
            l_alpha = ((1.0 - alpha) ** 2 * mask_f).sum() / mask_f.sum().clamp(min=1.0)

            # 3. Rare-structure-weighted semantic loss + vectorized per-channel Region-Aware Smoothness L_RS
            lw = lang_weights[idx]
            if lw.sum() > 1.0:
                if it <= 48:
                    l_lang = robust_huber_loss(lang, gt_langs[idx], delta=0.14, weight_map=lw) * 1.4
                else:
                    l_lang = cauchy_loss(lang, gt_langs[idx], scale=0.11, weight_map=lw) * 10.0
            else:
                l_lang = img.new_tensor(0.0)

            l_tv = 0.004 * TV_loss(lang.unsqueeze(0)) + 0.002 * TV_loss(img.unsqueeze(0))
            if it % 2 == 0:
                l_rs = 0.045 * region_smooth_loss(
                    seg_maps_t[idx], lang, min_pixels=60, clean_region_mask=clean_reg_masks_t[idx]
                )
            else:
                l_rs = img.new_tensor(0.0)

            # 4. Semantic-layer integrity + spatiotemporal physics regularization
            l_lang_anchor = 0.65 * ((gaussians._language_feature - init_lang_t).pow(2) * static_lang_mask).mean()
            W_all = gaussians._coefs.reshape(-1, 13, BASIS_DIM)
            W_lang_gate = W_all[:, 10:13, :]
            l_gate_static = 0.50 * (W_lang_gate.pow(2) * static_lang_mask.unsqueeze(-1)).mean()
            l_temp = 0.006 * gaussians.temporal_smoothness_loss()

            if it % 2 == 0:
                W_pos = W_all[:, :3, :]
                diff_knn = (W_pos.unsqueeze(1) - W_pos[knn_idx]).pow(2).sum(dim=(-1, -2))
                l_knn = 0.032 * (diff_knn * knn_w).sum(dim=1).mean()
            else:
                l_knn = img.new_tensor(0.0)

            sc = gaussians.get_scaling
            l_scale = 0.003 * (F.relu(sc - 2.4).pow(2).mean() + F.relu(0.28 - sc).pow(2).mean())
            l_ctd = 0.015 * (gaussians._color_time_delta.abs() * (1.0 + 4.0 * static_lang_mask)).mean()

            loss = (
                l_rgb + l_dep + 0.35 * l_alpha + l_lang + l_tv + l_rs
                + l_lang_anchor + l_gate_static + l_temp + l_knn + l_scale + l_ctd
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_([gaussians._xyz, gaussians._coefs, gaussians._scaling], max_norm=4.0)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

        return {
            "gaussians": gaussians,
            "autoencoder": ae,
            "pipe": pipe,
            "metadata": {
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
                "num_prototypes": int(prototypes.shape[0]),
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
        gaussians: GaussianModel = state["gaussians"]
        ae: Autoencoder = state["autoencoder"]
        pipe = state.get("pipe", SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False))
        ae.eval()

        q_names: List[str] = list(query_spec["query_names"])
        q_embeds = torch.from_numpy(np.asarray(query_spec["query_embeds"], dtype=np.float32)).to(self.device)
        c_embeds = torch.from_numpy(np.asarray(query_spec["canonical_embeds"], dtype=np.float32)).to(self.device)
        temp = float(query_spec.get("relevancy_temperature", 10.0))
        thr = float(query_spec.get("relevancy_threshold", 0.4))
        safety_pairs: List[Tuple[str, str]] = list(query_spec.get("safety_pairs", []))

        bg = torch.zeros(3, dtype=torch.float32, device=self.device)
        out_views: List[Dict[str, Any]] = []
        total_query_sec = 0.0

        for view in test_views:
            H = int(view["height"])
            W = int(view["width"])
            cam = make_camera(view, device=str(self.device))
            valid_mask_np = np.asarray(view["valid_mask"], dtype=bool)
            K_mat = np.asarray(view["K"], dtype=np.float32)

            pkg = render_flow(cam, gaussians, pipe, bg, include_feature=True, use_deform=True)
            rgb = pkg["render"].clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            depth = pkg["depth"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            bad_d = valid_mask_np & (depth <= 1.0)
            if bad_d.any():
                good_d = valid_mask_np & (depth > 1.0)
                depth[bad_d] = float(np.median(depth[good_d])) if good_d.any() else 110.0
            depth[~valid_mask_np] = 0.0
            rgb[~valid_mask_np] = 0.0

            feat_hwc = pkg["render_lang"].permute(1, 2, 0).contiguous()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            decoded = ae.decode(feat_hwc.reshape(-1, 3))
            rel_scores = compute_canonical_relevancy(decoded, q_embeds, c_embeds, temperature=temp)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_query_sec += time.perf_counter() - t0

            rel_np = rel_scores.reshape(len(q_names), H, W).cpu().numpy().astype(np.float32)
            relevancy_maps: Dict[str, np.ndarray] = {}
            masks: Dict[str, np.ndarray] = {}
            for qi, qname in enumerate(q_names):
                rmap = np.clip(rel_np[qi], 0.0, 1.0)
                relevancy_maps[qname] = rmap
                masks[qname] = (rmap >= thr) & valid_mask_np

            clearances_mm: Dict[str, float] = {}
            for inst_name, anat_name in safety_pairs:
                key = f"{inst_name}::{anat_name}"
                clearances_mm[key] = self._estimate_robust_clearance_mm(
                    masks.get(inst_name),
                    masks.get(anat_name),
                    relevancy_maps.get(inst_name),
                    relevancy_maps.get(anat_name),
                    depth,
                    K_mat,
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

    def _clean_mask_for_clearance(self, mask: np.ndarray, rel: np.ndarray, depth_mm: np.ndarray) -> np.ndarray:
        """Keep spatially cohesive, non-flying-silhouette pixels while preserving thin instrument tips & vessels."""
        if int(mask.sum()) <= 8:
            return mask
        # 1. Reject intermediate alpha-blended flying depth pixels strictly between foreground & background
        #    while preserving true foreground silhouette tip pixels (depth ~= d_min) and true bed pixels (depth ~= d_max)!
        d_pad = np.pad(depth_mm, 1, mode="edge")
        d_min = d_pad[1:-1, 1:-1].copy()
        d_max = d_pad[1:-1, 1:-1].copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                sl = d_pad[dy : dy + depth_mm.shape[0], dx : dx + depth_mm.shape[1]]
                d_min = np.minimum(d_min, sl)
                d_max = np.maximum(d_max, sl)
        non_flying = np.minimum(depth_mm - d_min, d_max - depth_mm) <= 2.5

        m_f = mask.astype(np.float32)
        nbr = np.zeros_like(m_f)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nbr += np.roll(np.roll(m_f, dy, axis=0), dx, axis=1)

        clean = mask & non_flying & (nbr >= 4.0) & (rel >= 0.55)
        if int(clean.sum()) < 10:
            clean = mask & non_flying & (nbr >= 3.0) & (rel >= 0.45)
        if int(clean.sum()) < 8:
            clean = mask

        # 2. Reject any residual depth-bleed outliers far behind/ahead of the structure's 3D depth core
        zs = depth_mm[clean & (depth_mm > 5.0)]
        if len(zs) >= 12:
            z_med = float(np.median(zs))
            z_mad = max(float(np.median(np.abs(zs - z_med))) * 1.4826, 2.5)
            z_ok = np.abs(depth_mm - z_med) <= max(2.8 * z_mad, 12.0)
            refined = clean & z_ok
            if int(refined.sum()) >= 6:
                clean = refined
        return clean

    def _estimate_robust_clearance_mm(
        self,
        mask_a: np.ndarray | None,
        mask_b: np.ndarray | None,
        rel_a: np.ndarray | None,
        rel_b: np.ndarray | None,
        depth_mm: np.ndarray,
        K: np.ndarray,
    ) -> float:
        if mask_a is None or mask_b is None:
            return 100.0
        ma = self._clean_mask_for_clearance(
            mask_a, rel_a if rel_a is not None else mask_a.astype(np.float32), depth_mm
        ) & (depth_mm > 5.0)
        mb = self._clean_mask_for_clearance(
            mask_b, rel_b if rel_b is not None else mask_b.astype(np.float32), depth_mm
        ) & (depth_mm > 5.0)
        ya, xa = np.where(ma)
        yb, xb = np.where(mb)
        if len(xa) == 0 or len(xb) == 0:
            return 100.0
        za = depth_mm[ya, xa]
        zb = depth_mm[yb, xb]
        pa = torch.tensor(
            np.stack([(xa - K[0, 2]) / K[0, 0] * za, (ya - K[1, 2]) / K[1, 1] * za, za], axis=-1),
            device=self.device,
            dtype=torch.float32,
        )
        pb = torch.tensor(
            np.stack([(xb - K[0, 2]) / K[0, 0] * zb, (yb - K[1, 2]) / K[1, 1] * zb, zb], axis=-1),
            device=self.device,
            dtype=torch.float32,
        )
        dmat = torch.cdist(pa, pb)
        min_per_a = dmat.min(dim=1).values
        if min_per_a.numel() >= 15:
            return float(torch.quantile(min_per_a, 0.02).item())
        return float(min_per_a.min().item())
