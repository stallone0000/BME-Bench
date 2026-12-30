"""Upgraded deformable 3D Gaussian model with smooth hybrid temporal basis,
semantic-aware deformation tracking, and spatiotemporal regularization.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn

from scene.lang_deform import LanguageDeformation
from simple_knn._C import distCUDA2
from utils.general_utils import (
    build_rotation,
    build_scaling_rotation,
    get_expon_lr_func,
    inverse_sigmoid,
    strip_symmetric,
)
from utils.graphics_utils import BasicPointCloud
from utils.sh_utils import RGB2SH

try:
    from plyfile import PlyData, PlyElement
except ImportError:
    PlyData = None
    PlyElement = None


def evaluate_temporal_basis(t: torch.Tensor) -> torch.Tensor:
    """Evaluate well-conditioned smooth hybrid polynomial + Fourier basis Phi(t) (7 dims).

    Low condition number even across wide temporal dropout gaps and short-horizon extrapolation.
    """
    scalar = t.ndim == 0
    if scalar:
        t = t.unsqueeze(0)
    tc = t - 0.5
    two_pi = 2.0 * math.pi
    feats = [
        torch.ones_like(t),
        tc,
        tc * tc,
        torch.sin(two_pi * t),
        torch.cos(two_pi * t) - 1.0,
        torch.sin(2.0 * two_pi * t),
        torch.cos(2.0 * two_pi * t) - 1.0,
    ]
    out = torch.stack(feats, dim=-1)  # [M, 7]
    return out[0] if scalar else out


BASIS_DIM = 7


class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            return strip_symmetric(actual_covariance)

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree, args):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self.args = args
        if getattr(self.args, "ch_num", 10) < 13:
            self.args.ch_num = 13

        self._deformation_table = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._coefs = torch.empty(0)
        self._opacity = torch.empty(0)
        self._language_feature = None
        self._language_opa = None
        self._color_time_delta = None
        self._entry_time = None
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 1.0

        if getattr(self.args, "include_feature", True):
            self.lang_deformation = LanguageDeformation(args)
        self.setup_functions()

        # Precompute temporal 2nd-derivative smoothness Gram matrix on dense grid
        t_grid = torch.linspace(0.0, 1.0, 21)
        phi = evaluate_temporal_basis(t_grid)  # [21, B]
        d2 = phi[2:] - 2.0 * phi[1:-1] + phi[:-2]  # [19, B]
        self._smooth_gram_cpu = (d2.T @ d2) / float(d2.shape[0])
        self._smooth_gram = None

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_language_feature(self):
        if self._language_feature is not None:
            return self._language_feature
        raise ValueError("language feature not initialized")

    @property
    def get_language_opa(self):
        if self._language_opa is not None:
            return self._language_opa
        raise ValueError("language feature not initialized")

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(
        self,
        pcd: BasicPointCloud,
        spatial_lr_scale: float,
        time_line: float,
        init_lang: Optional[np.ndarray] = None,
        init_coefs: Optional[np.ndarray] = None,
        init_scales: Optional[np.ndarray] = None,
        init_opacity: float = 0.85,
        entry_times: Optional[np.ndarray] = None,
    ):
        self.spatial_lr_scale = spatial_lr_scale
        device = torch.device("cuda")
        fused_point_cloud = torch.tensor(np.asarray(pcd.points), dtype=torch.float32, device=device)
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors), dtype=torch.float32, device=device))
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2), dtype=torch.float32, device=device)
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        N = fused_point_cloud.shape[0]
        if init_scales is not None:
            scales = torch.log(torch.tensor(init_scales, dtype=torch.float32, device=device).clamp(min=0.2, max=4.0))
        else:
            dist2 = torch.clamp(distCUDA2(fused_point_cloud), min=0.04, max=9.0)
            scales = torch.log(torch.sqrt(dist2) * 0.65)[..., None].repeat(1, 3)

        rots = torch.zeros((N, 4), dtype=torch.float32, device=device)
        rots[:, 0] = 1.0

        ch_num = int(getattr(self.args, "ch_num", 13))
        if init_coefs is not None:
            _coefs = torch.tensor(init_coefs, dtype=torch.float32, device=device).reshape(N, ch_num * BASIS_DIM)
        else:
            _coefs = torch.zeros((N, ch_num * BASIS_DIM), dtype=torch.float32, device=device)
        self._coefs = nn.Parameter(_coefs.requires_grad_(True))

        op_val = float(np.clip(init_opacity, 0.05, 0.98))
        opacities = inverse_sigmoid(torch.full((N, 1), op_val, dtype=torch.float32, device=device))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._color_time_delta = nn.Parameter(torch.zeros((N, 3), dtype=torch.float32, device=device).requires_grad_(True))

        if init_lang is not None:
            lf = torch.tensor(init_lang, dtype=torch.float32, device=device)
        else:
            lf = torch.zeros((N, 3), dtype=torch.float32, device=device)
        self._language_feature = nn.Parameter(lf.requires_grad_(True))
        self._language_opa = nn.Parameter(torch.zeros((N, 1), dtype=torch.float32, device=device).requires_grad_(True))

        if entry_times is not None:
            self._entry_time = torch.tensor(entry_times, dtype=torch.float32, device=device)
        else:
            self._entry_time = torch.full((N,), -1.0, dtype=torch.float32, device=device)

        self.max_radii2D = torch.zeros((N,), dtype=torch.float32, device=device)
        self._deformation_table = torch.ones((N,), dtype=torch.bool, device=device)
        self.lang_deformation = self.lang_deformation.to(device)
        self._smooth_gram = self._smooth_gram_cpu.to(device)

    def training_setup(self, training_args):
        device = self._xyz.device
        N = self._xyz.shape[0]
        self.percent_dense = getattr(training_args, "percent_dense", 0.01)
        self.xyz_gradient_accum = torch.zeros((N, 1), device=device)
        self.denom = torch.zeros((N, 1), device=device)
        self._deformation_accum = torch.zeros((N, 3), device=device)

        if getattr(self.args, "include_feature", True):
            if self._language_feature is None or self._language_feature.shape[0] != N:
                self._language_feature = nn.Parameter(torch.zeros((N, 3), device=device).requires_grad_(True))
                self._language_opa = nn.Parameter(torch.zeros((N, 1), device=device).requires_grad_(True))
            if self._color_time_delta is None or self._color_time_delta.shape[0] != N:
                self._color_time_delta = nn.Parameter(torch.zeros((N, 3), device=device).requires_grad_(True))

            l = [
                {"params": [self._xyz], "lr": training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
                {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc"},
                {"params": [self._features_rest], "lr": training_args.feature_lr / 10.0, "name": "f_rest"},
                {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
                {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
                {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
                {"params": [self._coefs], "lr": training_args.deformation_lr_init * self.spatial_lr_scale, "name": "coefs"},
                {"params": [self._language_feature], "lr": training_args.language_feature_lr, "name": "language_feature"},
                {"params": [self._language_opa], "lr": training_args.opacity_lr, "name": "language_opa"},
                {"params": [self._color_time_delta], "lr": training_args.feature_lr * 0.5, "name": "color_time_delta"},
                {"params": list(self.lang_deformation.parameters()), "lr": training_args.language_net_lr, "name": "language_net"},
            ]
        else:
            l = [
                {"params": [self._xyz], "lr": training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
                {"params": [self._features_dc], "lr": training_args.feature_lr, "name": "f_dc"},
                {"params": [self._features_rest], "lr": training_args.feature_lr / 10.0, "name": "f_rest"},
                {"params": [self._opacity], "lr": training_args.opacity_lr, "name": "opacity"},
                {"params": [self._scaling], "lr": training_args.scaling_lr, "name": "scaling"},
                {"params": [self._rotation], "lr": training_args.rotation_lr, "name": "rotation"},
                {"params": [self._coefs], "lr": training_args.deformation_lr_init * self.spatial_lr_scale, "name": "coefs"},
            ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=getattr(training_args, "position_lr_delay_mult", 1.0),
            max_steps=getattr(training_args, "position_lr_max_steps", 600),
        )
        self.deformation_scheduler_args = get_expon_lr_func(
            lr_init=training_args.deformation_lr_init * self.spatial_lr_scale,
            lr_final=training_args.deformation_lr_final * self.spatial_lr_scale,
            lr_delay_mult=getattr(training_args, "deformation_lr_delay_mult", 1.0),
            max_steps=getattr(training_args, "position_lr_max_steps", 600),
        )

    def update_learning_rate(self, iteration: int):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group["lr"] = self.xyz_scheduler_args(iteration)
            elif param_group["name"] == "coefs":
                param_group["lr"] = self.deformation_scheduler_args(iteration)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor[update_filter, :2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def gaussian_deformation(self, t, ch_num: int = 13, subset_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Evaluate smooth hybrid polynomial + Fourier + Gaussian RBF deformation at timestamp t."""
        if not torch.is_tensor(t):
            t_tensor = torch.tensor(float(t), dtype=self._coefs.dtype, device=self._coefs.device)
        else:
            t_tensor = t.to(device=self._coefs.device, dtype=self._coefs.dtype)
        phi = evaluate_temporal_basis(t_tensor)  # [B]
        coefs_all = self._coefs.reshape(self._xyz.shape[0], ch_num, BASIS_DIM)
        if subset_mask is not None and not subset_mask.all():
            coefs_all = coefs_all[subset_mask]
        # [N_sub, ch_num, B] @ [B] -> [N_sub, ch_num]
        return torch.einsum("ncb,b->nc", coefs_all, phi)

    def temporal_smoothness_loss(self) -> torch.Tensor:
        """Penalize integrated squared temporal acceleration of 3D position & semantic gate trajectories."""
        ch_num = int(getattr(self.args, "ch_num", 13))
        W = self._coefs.reshape(self._xyz.shape[0], ch_num, BASIS_DIM)
        if self._smooth_gram is None:
            self._smooth_gram = self._smooth_gram_cpu.to(W.device)
        # Position acceleration [N, 3, B]
        W_pos = W[:, :3, :]
        acc_pos = torch.einsum("ncb,bd,ncd->nc", W_pos, self._smooth_gram, W_pos).mean()
        # High-frequency harmonic damping for clean gap interpolation & extrapolation
        W_hi = W[:, :3, 5:]
        hi_reg = (W_hi * W_hi).mean()
        # Scale/rot/lang gate smoothness
        W_other = W[:, 3:, :]
        acc_other = torch.einsum("ncb,bd,ncd->nc", W_other, self._smooth_gram, W_other).mean()
        return acc_pos + 0.20 * hi_reg + 0.5 * acc_other

    def deformation(
        self,
        xyz: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        time,
        lang_fea: Optional[torch.Tensor] = None,
        subset_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        ch_num = int(getattr(self.args, "ch_num", 13))
        deform = self.gaussian_deformation(time, ch_num=ch_num, subset_mask=subset_mask)

        xyz_out = xyz + deform[:, :3]
        rot_out = rotations + 0.12 * deform[:, 3:7]
        scl_out = scales + 0.06 * deform[:, 7:10]

        opacity_gate = None
        if self._entry_time is not None:
            et = self._entry_time if (subset_mask is None or subset_mask.all()) else self._entry_time[subset_mask]
            has_entry = et > 0.0
            if has_entry.any():
                t_val = float(time.item()) if torch.is_tensor(time) else float(time)
                gate_val = torch.sigmoid(26.0 * (t_val - et))
                opacity_gate = torch.where(has_entry, gate_val, torch.ones_like(gate_val)).unsqueeze(-1)

        if lang_fea is not None:
            deform_lang = deform[:, 10:13]
            lang_out = self.lang_deformation(lang_fea, deform_lang, time)
            color_delta = None
            if self._color_time_delta is not None:
                ctd = self._color_time_delta if (subset_mask is None or subset_mask.all()) else self._color_time_delta[subset_mask]
                # Gate color shift by temporal deviation of semantic feature
                lang_shift_mag = (lang_out - lang_fea).norm(dim=-1, keepdim=True).clamp(0.0, 1.5)
                color_delta = ctd * lang_shift_mag
            if return_aux:
                return xyz_out, scl_out, rot_out, lang_out, opacity_gate, color_delta
            return xyz_out, scl_out, rot_out, lang_out

        return xyz_out, scl_out, rot_out
