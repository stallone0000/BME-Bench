"""Private Role-A 12-Regime Verifier & Calibration Harness (for dev + unseen-seed + controls)."""
import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F

from xray_gaussian_rasterization_voxelization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    GaussianVoxelizationSettings,
    GaussianVoxelizer,
)

sys.path.insert(0, "/workspace")
from cbct4d.dataset.dataset_readers import angle2pose
from cbct4d.utils.graphics_utils import getWorld2View2, getProjectionMatrix
from cbct4d.utils.gaussian_utils import build_rotation, strip_symmetric


THRESHOLDS = {
    "mean_vol_rmse_e3": 2.12,
    "worst_vol_rmse_e3": 2.85,
    "mean_moving_dssim": 0.238,
    "worst_moving_dssim": 0.310,
    "mean_heldout_proj_nrmse_pct": 2.38,
    "worst_heldout_proj_nrmse_pct": 3.38,
    "mean_dvf_epe_mm": 2.65,
    "worst_dvf_epe_mm": 4.05,
    "mean_tumor_tre_mm": 3.78,
    "worst_tumor_tre_mm": 7.20,
    "mean_jac_det_mae": 0.060,
    "worst_jac_det_mae": 0.084,
    "min_jac_det": 0.30,
    "max_jac_det": 2.50,
    "max_fd_jac_err": 5e-3,
    "max_gauge_mm": 0.25,
}


def smooth_ellipsoid(pts, center, radii, sharpness=18.0):
    d = (pts - center) / radii
    return torch.sigmoid(sharpness * (1.0 - (d * d).sum(dim=-1)))


def eval_thorax_reference(pts, anatomy_cfg):
    dev = pts.device
    c = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
    sx, sy = anatomy_cfg.get("torso_scale", (0.74, 0.56))
    torso = smooth_ellipsoid(pts, c([0.0, 0.0, 0.0]), c([sx, sy, 0.88]), sharpness=22.0)
    mu = anatomy_cfg.get("soft_mu", 0.0185) * torso

    lung_r = smooth_ellipsoid(pts, c([-0.28 * sx / 0.74, 0.03, 0.16]), c([0.27, 0.30, 0.52]), sharpness=16.0)
    lung_l = smooth_ellipsoid(pts, c([0.27 * sx / 0.74, 0.04, 0.19]), c([0.24, 0.28, 0.48]), sharpness=16.0)
    dome_z = anatomy_cfg.get("dome_z", -0.42)
    dome_r = smooth_ellipsoid(pts, c([-0.24, 0.00, dome_z]), c([0.36, 0.36, 0.32]), sharpness=16.0)
    dome_l = smooth_ellipsoid(pts, c([0.24, -0.02, dome_z - 0.06]), c([0.32, 0.34, 0.28]), sharpness=16.0)
    lung_mask = torch.clamp(lung_r * (1.0 - dome_r) + lung_l * (1.0 - dome_l), 0.0, 1.0)
    vasc = 0.0032 * (
        smooth_ellipsoid(pts, c([-0.20, 0.05, 0.10]), c([0.06, 0.07, 0.22]), sharpness=12.0)
        + smooth_ellipsoid(pts, c([0.19, 0.04, 0.14]), c([0.05, 0.06, 0.20]), sharpness=12.0)
    )
    mu = mu * (1.0 - 0.73 * lung_mask) + vasc * lung_mask

    liver = smooth_ellipsoid(pts, c([-0.18, 0.02, dome_z - 0.04]), c([0.42, 0.36, 0.29]), sharpness=18.0) * torso
    mu = mu + 0.0040 * liver

    heart = smooth_ellipsoid(pts, c([0.13, 0.15, -0.03]), c([0.19, 0.17, 0.20]), sharpness=18.0)
    mu = torch.where(heart > 0.01, mu * (1.0 - heart) + 0.0225 * heart, mu)

    spine = smooth_ellipsoid(pts, c([0.0, -0.34 * sy / 0.56, 0.0]), c([0.12, 0.11, 0.80]), sharpness=22.0)
    canal = smooth_ellipsoid(pts, c([0.0, -0.38 * sy / 0.56, 0.0]), c([0.045, 0.045, 0.80]), sharpness=22.0)
    mu = mu + 0.0145 * spine * (1.0 - 0.7 * canal)

    rib_ring = smooth_ellipsoid(pts, c([0.0, 0.0, 0.0]), c([sx - 0.05, sy - 0.05, 0.75]), sharpness=28.0) * (
        1.0 - smooth_ellipsoid(pts, c([0.0, 0.0, 0.0]), c([sx - 0.12, sy - 0.12, 0.78]), sharpness=28.0)
    )
    rib_z_pattern = torch.sigmoid(10.0 * (torch.cos(2.0 * math.pi * (pts[..., 2] - 0.08) / 0.28) - 0.65))
    mu = mu + 0.0125 * rib_ring * rib_z_pattern * torso

    trachea = smooth_ellipsoid(pts, c([0.0, -0.04, 0.48]), c([0.055, 0.055, 0.30]), sharpness=20.0)
    mu = mu * (1.0 - 0.85 * trachea)

    for tpos, trad, tmu in anatomy_cfg["tumors"]:
        tumor = smooth_ellipsoid(pts, c(tpos), c(trad), sharpness=20.0)
        mu = mu + tmu * tumor
    return mu


def get_regime_specs(seed_offset=0):
    rng = np.random.RandomState(1000 + seed_offset)
    ph = lambda: float(rng.uniform(0.0, 2.0 * math.pi))
    return [
        {
            "name": "reg01_regular_baseline",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 0.0, "off_v_mm": 0.0, "nonunif": 0.0,
            "noise_std": 0.0007, "glitch_rate": 0.0, "stripe_prob": 0.0,
            "motion_type": "regular_2mode", "phase0": ph(), "amp_scale": 1.0,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.42, "tumors": [((-0.26, 0.06, -0.06), (0.095, 0.085, 0.095), 0.020)]},
        },
        {
            "name": "reg02_amplitude_drift",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 0.0, "off_v_mm": 0.0, "nonunif": 0.08,
            "noise_std": 0.0010, "glitch_rate": 0.0, "stripe_prob": 0.0,
            "motion_type": "amp_drift_3mode", "phase0": ph(), "amp_scale": 1.15,
            "anatomy": {"torso_scale": (0.72, 0.58), "dome_z": -0.40, "tumors": [((-0.24, 0.08, -0.10), (0.090, 0.085, 0.090), 0.021)]},
        },
        {
            "name": "reg03_three_mode_cardiac",
            "nt": 64, "arc": 2.0 * math.pi, "off_u_mm": 0.0, "off_v_mm": 0.0, "nonunif": 0.0,
            "noise_std": 0.0009, "glitch_rate": 0.0, "stripe_prob": 0.0,
            "motion_type": "three_mode_cardiac", "phase0": ph(), "amp_scale": 1.1,
            "anatomy": {"torso_scale": (0.75, 0.55), "dome_z": -0.43, "tumors": [((-0.27, 0.05, -0.05), (0.092, 0.085, 0.092), 0.020), ((0.18, 0.14, 0.04), (0.075, 0.075, 0.075), 0.019)]},
        },
        {
            "name": "reg04_half_fan_offset",
            "nt": 64, "arc": 2.0 * math.pi, "off_u_mm": 47.0, "off_v_mm": 5.6, "nonunif": 0.08,
            "noise_std": 0.0011, "glitch_rate": 0.01, "stripe_prob": 0.0,
            "motion_type": "amp_drift_3mode", "phase0": ph(), "amp_scale": 1.05,
            "anatomy": {"torso_scale": (0.76, 0.56), "dome_z": -0.41, "tumors": [((-0.28, 0.07, -0.08), (0.095, 0.088, 0.095), 0.020)]},
        },
        {
            "name": "reg05_sparse_views",
            "nt": 42, "arc": 2.0 * math.pi, "off_u_mm": 13.4, "off_v_mm": 0.0, "nonunif": 0.06,
            "noise_std": 0.0012, "glitch_rate": 0.01, "stripe_prob": 0.0,
            "motion_type": "hysteresis_3mode", "phase0": ph(), "amp_scale": 1.05,
            "anatomy": {"torso_scale": (0.73, 0.57), "dome_z": -0.42, "tumors": [((-0.25, 0.04, -0.04), (0.090, 0.085, 0.090), 0.021)]},
        },
        {
            "name": "reg06_low_dose_glitches",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 16.8, "off_v_mm": 0.0, "nonunif": 0.0,
            "noise_std": 0.0024, "glitch_rate": 0.025, "stripe_prob": 0.02,
            "motion_type": "hysteresis_3mode", "phase0": ph(), "amp_scale": 1.05,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.42, "tumors": [((-0.26, 0.06, -0.07), (0.095, 0.085, 0.095), 0.021)]},
        },
        {
            "name": "reg07_strong_anisotropic_shear",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 0.0, "off_v_mm": 0.0, "nonunif": 0.05,
            "noise_std": 0.0010, "glitch_rate": 0.0, "stripe_prob": 0.0,
            "motion_type": "strong_shear", "phase0": ph(), "amp_scale": 1.10,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.40, "tumors": [((-0.27, 0.08, -0.10), (0.095, 0.085, 0.095), 0.020)]},
        },
        {
            "name": "reg08_deep_inhale_transient",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 11.2, "off_v_mm": 0.0, "nonunif": 0.10,
            "noise_std": 0.0011, "glitch_rate": 0.015, "stripe_prob": 0.0,
            "motion_type": "deep_transient", "phase0": ph(), "amp_scale": 1.10,
            "anatomy": {"torso_scale": (0.73, 0.55), "dome_z": -0.44, "tumors": [((-0.25, 0.05, -0.08), (0.092, 0.085, 0.092), 0.021)]},
        },
        {
            "name": "reg09_peripheral_nodule_large",
            "nt": 60, "arc": 2.0 * math.pi, "off_u_mm": 20.2, "off_v_mm": -4.5, "nonunif": 0.08,
            "noise_std": 0.0014, "glitch_rate": 0.015, "stripe_prob": 0.01,
            "motion_type": "large_excursion", "phase0": ph(), "amp_scale": 1.15,
            "anatomy": {"torso_scale": (0.75, 0.56), "dome_z": -0.41, "tumors": [((-0.34, 0.10, -0.12), (0.078, 0.075, 0.078), 0.022)]},
        },
        {
            "name": "reg10_short_scan_nonuniform",
            "nt": 54, "arc": 1.38 * math.pi, "off_u_mm": 13.4, "off_v_mm": 0.0, "nonunif": 0.12,
            "noise_std": 0.0012, "glitch_rate": 0.01, "stripe_prob": 0.0,
            "motion_type": "hysteresis_3mode", "phase0": ph(), "amp_scale": 1.0,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.42, "tumors": [((-0.24, 0.06, -0.06), (0.095, 0.088, 0.095), 0.020)]},
        },
        {
            "name": "reg11_dual_target_async_lungs",
            "nt": 64, "arc": 2.0 * math.pi, "off_u_mm": 24.6, "off_v_mm": 0.0, "nonunif": 0.06,
            "noise_std": 0.0015, "glitch_rate": 0.02, "stripe_prob": 0.01,
            "motion_type": "async_bilateral_3mode", "phase0": ph(), "amp_scale": 1.05,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.42, "tumors": [((-0.27, 0.06, -0.08), (0.088, 0.082, 0.088), 0.020), ((0.26, 0.08, -0.02), (0.082, 0.080, 0.082), 0.020)]},
        },
        {
            "name": "reg12_combined_clinical_stress",
            "nt": 52, "arc": 2.0 * math.pi, "off_u_mm": 40.3, "off_v_mm": 4.5, "nonunif": 0.10,
            "noise_std": 0.0020, "glitch_rate": 0.025, "stripe_prob": 0.02,
            "motion_type": "three_mode_cardiac", "phase0": ph(), "amp_scale": 1.12,
            "anatomy": {"torso_scale": (0.74, 0.56), "dome_z": -0.41, "tumors": [((-0.26, 0.07, -0.09), (0.090, 0.085, 0.090), 0.021), ((0.17, 0.13, 0.03), (0.075, 0.075, 0.075), 0.019)]},
        },
    ]


class GroundTruthMotion:
    def __init__(self, t_train, spec, device="cuda"):
        self.device = device
        self.mtype = spec["motion_type"]
        self.ph = spec["phase0"]
        self.amp = spec["amp_scale"]
        self._w_means = self._raw_temporal(t_train).mean(dim=0)

    def _raw_temporal(self, t):
        ph = self.ph
        if self.mtype == "regular_2mode":
            w1 = torch.sin(2 * math.pi * 1.6 * t + ph)
            w2 = 0.75 * torch.cos(2 * math.pi * 1.6 * t + ph)
            w3 = 0.25 * torch.sin(2 * math.pi * 3.2 * t + 0.5 * ph)
        elif self.mtype == "amp_drift_3mode":
            env = 1.0 + 0.35 * torch.sin(2 * math.pi * 0.65 * t + 0.3 * ph)
            w1 = env * torch.sin(2 * math.pi * 1.75 * t + ph) + 0.38 * (t - 0.5)
            w2 = (0.95 + 0.25 * torch.cos(2 * math.pi * 0.8 * t)) * torch.cos(2 * math.pi * 1.75 * t + ph) - 0.22 * (t - 0.5)
            w3 = 0.75 * torch.sin(2 * math.pi * 3.4 * t + 1.1)
        elif self.mtype == "three_mode_cardiac":
            env = 1.0 + 0.32 * torch.sin(2 * math.pi * 0.7 * t + 0.2 * ph)
            w1 = env * torch.sin(2 * math.pi * 1.7 * t + ph) + 0.32 * (t - 0.5)
            w2 = 1.05 * torch.cos(2 * math.pi * 1.7 * t + ph + 0.25 * torch.sin(2 * math.pi * t)) - 0.20 * (t - 0.5)
            w3 = 0.90 * torch.sin(2 * math.pi * 2.65 * t + 0.5 * ph)
        elif self.mtype == "hysteresis_3mode":
            w1 = (1.0 + 0.30 * torch.cos(2 * math.pi * 0.6 * t)) * torch.sin(2 * math.pi * 1.8 * t + ph) + 0.32 * (t - 0.5)
            w2 = 1.05 * torch.cos(2 * math.pi * 1.8 * t + ph) - 0.24 * (t - 0.5)
            w3 = 0.70 * torch.sin(2 * math.pi * 2.7 * t + 0.7 * ph)
        elif self.mtype == "strong_shear":
            w1 = 1.20 * torch.sin(2 * math.pi * 1.6 * t + ph) + 0.30 * (t - 0.5)
            w2 = 1.10 * torch.sin(2 * math.pi * 2.3 * t + 0.6 + ph)
            w3 = 0.70 * torch.cos(2 * math.pi * 2.8 * t + 0.4)
        elif self.mtype == "deep_transient":
            pulse1 = 1.40 * torch.exp(-0.5 * ((t - 0.56) / 0.085) ** 2)
            pulse2 = -0.60 * torch.exp(-0.5 * ((t - 0.24) / 0.075) ** 2)
            w1 = 0.90 * torch.sin(2 * math.pi * 1.6 * t + ph) + pulse1 + pulse2 + 0.25 * (t - 0.5)
            w2 = 0.85 * torch.cos(2 * math.pi * 1.6 * t + ph) + 0.70 * pulse1
            w3 = 0.65 * torch.sin(2 * math.pi * 2.7 * t + 0.3)
        elif self.mtype == "large_excursion":
            w1 = 1.25 * torch.sin(2 * math.pi * 1.7 * t + ph) + 0.40 * (t - 0.5)
            w2 = 1.05 * torch.cos(2 * math.pi * 1.7 * t + ph) - 0.25 * (t - 0.5)
            w3 = 0.65 * torch.sin(2 * math.pi * 2.7 * t + 0.9)
        elif self.mtype == "async_bilateral_3mode":
            w1 = torch.sin(2 * math.pi * 1.65 * t + ph) + 0.30 * (t - 0.5)
            w2 = 1.05 * torch.sin(2 * math.pi * 2.15 * t + ph + 1.1) - 0.20 * (t - 0.5)
            w3 = 0.85 * torch.cos(2 * math.pi * 2.8 * t + 0.5)
        else:
            raise ValueError(self.mtype)
        return torch.stack([w1, w2, w3], dim=-1)

    def temporal_weights(self, t):
        return self._raw_temporal(t) - self._w_means

    def spatial_basis(self, x0):
        x, y, z = x0[..., 0], x0[..., 1], x0[..., 2]
        a = self.amp
        env_body = torch.exp(-0.5 * ((x / 0.62) ** 2 + ((y - 0.06) / 0.44) ** 2 + ((z + 0.12) / 0.62) ** 2))
        env_diaph = torch.exp(-0.5 * ((x / 0.55) ** 2 + ((y - 0.04) / 0.42) ** 2 + ((z + 0.22) / 0.42) ** 2))
        env_chest = torch.exp(-0.5 * ((x / 0.58) ** 2 + ((y - 0.22) / 0.34) ** 2 + ((z - 0.05) / 0.52) ** 2))
        env_card = torch.exp(-0.5 * (((x - 0.15) / 0.28) ** 2 + ((y - 0.14) / 0.26) ** 2 + ((z + 0.02) / 0.28) ** 2))
        env_left = torch.exp(-0.5 * (((x - 0.26) / 0.30) ** 2 + ((y - 0.05) / 0.36) ** 2 + ((z + 0.12) / 0.42) ** 2))
        env_right = torch.exp(-0.5 * (((x + 0.26) / 0.30) ** 2 + ((y - 0.05) / 0.36) ** 2 + ((z + 0.12) / 0.42) ** 2))

        if self.mtype == "strong_shear":
            u1 = torch.stack([0.045 * x * env_diaph + 0.042 * (z + 0.15) * env_body, 0.052 * env_chest, -0.140 * env_diaph - 0.050 * z * env_body], dim=-1)
            u2 = torch.stack([-0.050 * (y - 0.05) * env_body, 0.082 * env_chest, 0.055 * x * env_diaph], dim=-1)
            u3 = torch.stack([0.068 * env_card, -0.058 * env_card, 0.048 * env_card], dim=-1)
        elif self.mtype == "async_bilateral_3mode":
            u1 = torch.stack([0.030 * env_right, 0.045 * env_right, -0.135 * env_right], dim=-1)
            u2 = torch.stack([-0.035 * env_left, 0.065 * env_left, -0.125 * env_left], dim=-1)
            u3 = torch.stack([0.045 * env_chest, 0.075 * env_chest, 0.035 * env_card], dim=-1)
        else:
            u1 = torch.stack([0.032 * x * env_body, 0.042 * env_chest, -0.128 * env_diaph], dim=-1)
            u2 = torch.stack([-0.036 * env_body * (1.0 - 0.4 * torch.tanh(2.5 * x)), 0.080 * env_chest, 0.040 * env_body * torch.tanh(1.5 * (y + 0.1))], dim=-1)
            u3 = torch.stack([0.056 * env_card, -0.050 * env_card, 0.042 * env_card], dim=-1)
        return a * torch.stack([u1, u2, u3], dim=-2)

    def forward_disp(self, x0, t_scalar):
        t = torch.tensor(float(t_scalar), dtype=torch.float32, device=self.device)
        return torch.einsum("r,...rc->...c", self.temporal_weights(t), self.spatial_basis(x0))

    def forward_jac(self, x0, t_scalar):
        with torch.enable_grad():
            x0_req = x0.detach().clone().requires_grad_(True)
            disp = self.forward_disp(x0_req, t_scalar)
            cols = [
                torch.autograd.grad(disp[..., c].sum(), x0_req, retain_graph=(c < 2))[0]
                for c in range(3)
            ]
            J_u = torch.stack(cols, dim=-2)
            return torch.eye(3, device=x0.device).expand_as(J_u) + J_u

    @torch.no_grad()
    def inverse_map(self, x_euler, t_scalar, n_iters=7):
        x0 = x_euler.clone()
        for _ in range(n_iters):
            x0 = x0 - 0.85 * ((x0 + self.forward_disp(x0, t_scalar)) - x_euler)
        return x0


def make_verifier_camera(scanner_cfg_w, angle, off_u_w, off_v_w, device="cuda"):
    c2w = angle2pose(scanner_cfg_w["DSO"], float(angle))
    w2c = np.linalg.inv(c2w)
    R_cam = w2c[:3, :3].T
    T_cam = w2c[:3, 3]
    FovX = float(np.arctan2(scanner_cfg_w["sDetector"][0] / 2.0, scanner_cfg_w["DSD"]) * 2.0)
    FovY = float(np.arctan2(scanner_cfg_w["sDetector"][1] / 2.0, scanner_cfg_w["DSD"]) * 2.0)
    viewmat = torch.tensor(getWorld2View2(R_cam, T_cam), dtype=torch.float32, device=device).T.contiguous()
    projmat = getProjectionMatrix(FovX, FovY, float(off_u_w), -float(off_v_w), 1, scanner_cfg_w).T.to(device).contiguous()
    full_proj = (viewmat @ projmat).contiguous()
    rset = GaussianRasterizationSettings(
        image_height=int(scanner_cfg_w["nDetector"][1]),
        image_width=int(scanner_cfg_w["nDetector"][0]),
        tanfovx=math.tan(FovX / 2.0),
        tanfovy=math.tan(FovY / 2.0),
        scale_modifier=1.0,
        viewmatrix=viewmat,
        projmatrix=full_proj,
        prefiltered=False,
        mode=1,
        debug=False,
    )
    return {
        "c2w": torch.tensor(c2w, dtype=torch.float32, device=device),
        "projmat": projmat,
        "rast": GaussianRasterizer(rset),
        "H": int(scanner_cfg_w["nDetector"][1]),
        "W": int(scanner_cfg_w["nDetector"][0]),
    }


@torch.no_grad()
def build_ref_grid(anatomy_cfg, n_hi=128, device="cuda"):
    g = (torch.arange(n_hi, device=device, dtype=torch.float32) + 0.5) * (2.0 / n_hi) - 1.0
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    vol = eval_thorax_reference(torch.stack([gx, gy, gz], dim=-1), anatomy_cfg)
    return vol.permute(2, 1, 0)[None, None].contiguous()


@torch.no_grad()
def sample_ref_grid(ref_grid, x0):
    return F.grid_sample(
        ref_grid, x0.reshape(1, 1, 1, -1, 3), mode="bilinear", padding_mode="zeros", align_corners=False
    ).reshape(x0.shape[:-1])


@torch.no_grad()
def render_gt_projection_world(cam, motion, t_scalar, scanner_cfg_w, ref_grid, n_steps=112):
    H, W = cam["H"], cam["W"]
    P_orig = cam["projmat"].T
    dev = cam["c2w"].device
    ix = torch.arange(W, device=dev, dtype=torch.float32)
    iy = torch.arange(H, device=dev, dtype=torch.float32)
    yy, xx = torch.meshgrid(iy, ix, indexing="ij")
    rx = ((2.0 * xx + 1.0) / W - 1.0 - P_orig[0, 2]) / P_orig[0, 0]
    ry = ((2.0 * yy + 1.0) / H - 1.0 - P_orig[1, 2]) / P_orig[1, 1]
    dirs_cam = torch.stack([rx, ry, torch.ones_like(rx)], dim=-1)
    dirs_cam = dirs_cam / dirs_cam.norm(dim=-1, keepdim=True)
    src = cam["c2w"][:3, 3]
    dirs = dirs_cam @ cam["c2w"][:3, :3].T
    s_vals = torch.linspace(scanner_cfg_w["DSO"] - 1.45, scanner_cfg_w["DSO"] + 1.45, n_steps, device=dev)
    ds = (s_vals[1] - s_vals[0]).item()
    pts = src[None, None, None, :] + dirs[:, :, None, :] * s_vals[None, None, :, None]
    x0 = motion.inverse_map(pts, t_scalar, n_iters=7)
    return sample_ref_grid(ref_grid, x0).sum(dim=-1) * ds


@torch.no_grad()
def eval_gt_volume(motion, t_scalar, ref_grid, n_vox=64, device="cuda"):
    g = (torch.arange(n_vox, device=device, dtype=torch.float32) + 0.5) * (2.0 / n_vox) - 1.0
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1)
    return sample_ref_grid(ref_grid, motion.inverse_map(pts, t_scalar, n_iters=8))


def voxelize_deformed_verifier(xyz, density, scaling, rotation, disp, K, n_vox=64):
    vset = GaussianVoxelizationSettings(
        scale_modifier=1.0,
        nVoxel_x=n_vox, nVoxel_y=n_vox, nVoxel_z=n_vox,
        sVoxel_x=2.0, sVoxel_y=2.0, sVoxel_z=2.0,
        center_x=0.0, center_y=0.0, center_z=0.0,
        prefiltered=False, debug=False,
    )
    vox = GaussianVoxelizer(vset)
    R = build_rotation(rotation)
    L = K @ (R * scaling.unsqueeze(1))
    cov = L @ L.transpose(1, 2)
    eigV = torch.linalg.eigvalsh(cov).clamp_min(1e-8).sqrt()
    cov6 = strip_symmetric(cov).contiguous()
    vol, _ = vox(
        means3D=(xyz + disp).contiguous(),
        opacities=density.contiguous(),
        scales=eigV.contiguous(),
        cov3D_precomp=cov6,
    )
    return vol


def compute_ssim_3d_masked(vol_pred, vol_gt, mask):
    nz = vol_gt.shape[2]
    vals = []
    vmax = float(vol_gt[mask].max().item()) + 1e-8
    c1, c2 = (0.01 * vmax) ** 2, (0.03 * vmax) ** 2
    for z in range(nz):
        mz = mask[:, :, z]
        if mz.sum() < 25:
            continue
        p = vol_pred[:, :, z][None, None]
        g = vol_gt[:, :, z][None, None]
        mu1 = F.avg_pool2d(p, 5, 1, 2)
        mu2 = F.avg_pool2d(g, 5, 1, 2)
        s1 = F.avg_pool2d(p * p, 5, 1, 2) - mu1 * mu1
        s2 = F.avg_pool2d(g * g, 5, 1, 2) - mu2 * mu2
        s12 = F.avg_pool2d(p * g, 5, 1, 2) - mu1 * mu2
        smap = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
        vals.append(smap[0, 0][mz].mean().item())
    return float(np.mean(vals)) if vals else 0.0


def run_structural_and_unit_checks():
    from cbct4d.ffd import FFD
    from cbct4d.dataset import Scene
    from cbct4d.gaussian import GaussianModel, render, query

    dev = torch.device("cuda")
    # 1. FFD exactness + analytical Jacobian + autograd check
    ffd = FFD([64, 64, 64], [2.0 / 64.0] * 3, [8.0, 8.0, 8.0], n_channels=3, return_jacobian=True).to(dev)
    assert ffd.grid_dim == (11, 11, 11), f"Bad grid_dim {ffd.grid_dim}"
    torch.manual_seed(11)
    ctrl = (0.09 * torch.randn(11, 11, 11, 3, device=dev)).requires_grad_(True)
    pts = (torch.rand(64, 3, device=dev) * 1.6 - 0.8).requires_grad_(True)
    disp, K = ffd(pts, ctrl)
    assert disp.shape == (64, 3) and K.shape == (64, 3, 3)
    assert torch.isfinite(disp).all() and torch.isfinite(K).all()
    (disp.pow(2).sum() + K.pow(2).sum()).backward()
    assert ctrl.grad is not None and ctrl.grad.norm().item() > 0
    assert pts.grad is not None and pts.grad.norm().item() > 0

    eps = 1e-3
    K_fd = torch.zeros_like(K)
    with torch.no_grad():
        for j in range(3):
            step = torch.zeros(1, 3, device=dev); step[0, j] = eps
            dp, _ = ffd(pts + step, ctrl)
            dm, _ = ffd(pts - step, ctrl)
            K_fd[:, :, j] = (dp - dm) / (2.0 * eps)
        K_fd = K_fd + torch.eye(3, device=dev).unsqueeze(0)
    fd_err = ((K.detach() - K_fd).norm() / K_fd.norm()).item()
    assert fd_err < 1e-3, f"FFD unit Jacobian error {fd_err}"

    # Verify exact B-spline constant reproduction (partition of unity!)
    with torch.no_grad():
        c_const = torch.ones(11, 11, 11, 3, device=dev) * torch.tensor([0.13, -0.27, 0.41], device=dev)
        d_c, k_c = ffd(pts.detach(), c_const)
        assert (d_c - torch.tensor([0.13, -0.27, 0.41], device=dev)).abs().max().item() < 1e-5
        assert (k_c - torch.eye(3, device=dev)).abs().max().item() < 1e-5

    # 2. Upstream GaussianModel + render + query integration
    scene = Scene("/workspace/smoke_data/smoke_scan.npz", data_device="cuda", shuffle=False)
    cams = scene.getTrainCameras()
    gm = GaussianModel(scale_bound=(0.02, 0.20))
    gm.create_from_pcd(np.random.RandomState(0).uniform(-0.5, 0.5, (64, 3)), np.full((64, 1), 0.01), device="cuda")
    gm.setup_v_grid(scene.scanner_cfg, [8, 8, 8], num_rank=2, unified=True, bspline=True)
    gm.setup_t_grid(len(cams), 4, num_rank=2, train_timestamps=scene.timestamps)
    r = render(cams[0], gm, stage="fine")
    q = query(gm, scene.scanner_cfg["offOrigin"], [32, 32, 32], scene.scanner_cfg["sVoxel"], t_or_idx=float(cams[0].t))
    assert torch.isfinite(r["render"]).all() and torch.isfinite(q["vol"]).all()
    print(f"[UNIT PASS] FFD exactness/Jac/autograd (fd_err={fd_err:.2e}) + GaussianModel render/query OK")


def evaluate_suite(seed_offset=0, max_regimes=12, out_json=None):
    t_suite_start = time.time()
    try:
        run_structural_and_unit_checks()
    except Exception as e:
        print(f"[FAIL] Structural/unit checks failed: {e}")
        return {"passed": False, "reason": f"unit_check_failed: {e}"}

    from cbct4d.ffd import FFD
    from cbct4d.reconstruct import evaluate_deformation

    # Instrument FFD.forward to verify evaluate_deformation genuinely runs through cbct4d.ffd.FFD
    ffd_call_count = [0]
    orig_ffd_forward = FFD.forward
    orig_ffd_basis = getattr(FFD, "forward_basis", None)

    def _wrapped_forward(self, *args, **kwargs):
        ffd_call_count[0] += 1
        return orig_ffd_forward(self, *args, **kwargs)

    FFD.forward = _wrapped_forward
    if orig_ffd_basis is not None:
        def _wrapped_basis(self, *args, **kwargs):
            ffd_call_count[0] += 1
            return orig_ffd_basis(self, *args, **kwargs)
        FFD.forward_basis = _wrapped_basis

    dev = torch.device("cuda")
    scene_scale = 2.0 / 224.0
    scanner_cfg_w = {
        "DSD": 1536.0 * scene_scale,
        "DSO": 1000.0 * scene_scale,
        "nVoxel": [64, 64, 64],
        "dVoxel": [2.0 / 64.0] * 3,
        "sVoxel": [2.0, 2.0, 2.0],
        "nDetector": [80, 80],
        "dDetector": [3.5 * scene_scale] * 2,
        "sDetector": [80 * 3.5 * scene_scale] * 2,
        "offOrigin": [0.0, 0.0, 0.0],
        "mode": "cone",
    }

    specs = get_regime_specs(seed_offset=seed_offset)[:max_regimes]
    regime_records = []
    invariant_failures = []
    total_solver_time = 0.0

    g = (torch.arange(64, device=dev, dtype=torch.float32) + 0.5) * (2.0 / 64.0) - 1.0
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    fov_mask = (gx * gx + gy * gy) <= (0.82 * 0.82)
    grid_pts = torch.stack([gx, gy, gz], dim=-1)

    with tempfile.TemporaryDirectory() as tmp_root:
        for r_idx, spec in enumerate(specs):
            nt = spec["nt"]
            u = torch.linspace(0.0, 1.0, nt, device=dev)
            if spec["nonunif"] > 0:
                t_train = (u + spec["nonunif"] * torch.sin(2.0 * math.pi * u) - 0.35 * spec["nonunif"] * torch.sin(4.0 * math.pi * u)).clamp(0.0, 1.0)
                t_train[0] = 0.0
                t_train[-1] = 1.0
            else:
                t_train = u
            angles = (u.cpu().numpy() * spec["arc"]) % (2.0 * np.pi)
            off_u_w = spec["off_u_mm"] * scene_scale
            off_v_w = spec["off_v_mm"] * scene_scale

            motion = GroundTruthMotion(t_train, spec, device=dev)
            ref_grid = build_ref_grid(spec["anatomy"], n_hi=128, device=dev)
            cams_tr = [make_verifier_camera(scanner_cfg_w, a, off_u_w, off_v_w, dev) for a in angles]
            projs_clean_w = torch.stack(
                [render_gt_projection_world(c, motion, t.item(), scanner_cfg_w, ref_grid) for c, t in zip(cams_tr, t_train)],
                dim=0,
            )

            rng = torch.Generator(device=dev).manual_seed(700 + seed_offset * 31 + r_idx)
            sigma_map = spec["noise_std"] * (0.55 + 0.85 * (projs_clean_w / 0.03).clamp(0, 2).sqrt())
            projs_meas_w = (projs_clean_w + torch.randn(projs_clean_w.shape, generator=rng, device=dev) * sigma_map).clamp_min(0.0)
            if spec["glitch_rate"] > 0:
                gmask = torch.rand(projs_meas_w.shape, generator=rng, device=dev) < spec["glitch_rate"]
                spikes = torch.where(
                    torch.rand(projs_meas_w.shape, generator=rng, device=dev) < 0.5,
                    torch.zeros_like(projs_meas_w),
                    projs_clean_w.max() * (1.8 + 1.8 * torch.rand(projs_meas_w.shape, generator=rng, device=dev)),
                )
                projs_meas_w = torch.where(gmask, spikes, projs_meas_w)
            if spec["stripe_prob"] > 0:
                for k in range(nt):
                    if torch.rand(1, generator=rng, device=dev).item() < 0.45:
                        col = int(torch.randint(4, 76, (1,), generator=rng, device=dev).item())
                        projs_meas_w[k, :, col] = projs_clean_w.max() * 2.2 if (k % 2 == 0) else 0.0

            # Convert projections to physical dimensionless line integrals (divide by scene_scale)
            projs_phys = (projs_meas_w / scene_scale).cpu().numpy().astype(np.float32)
            off_det_mm = np.zeros((2, nt), dtype=np.float32)
            off_det_mm[0, :] = spec["off_u_mm"]
            off_det_mm[1, :] = spec["off_v_mm"]

            scan_path = os.path.join(tmp_root, f"{spec['name']}.npz")
            out_dir = os.path.join(tmp_root, f"out_{spec['name']}")
            os.makedirs(out_dir, exist_ok=True)
            np.savez(
                scan_path,
                projections=projs_phys,
                angles=angles.astype(np.float32),
                timestamps=t_train.cpu().numpy().astype(np.float32),
                DSD=np.float32(1536.0),
                DSO=np.float32(1000.0),
                nVoxel=np.array([64, 64, 64], dtype=np.int32),
                dVoxel=np.array([3.5, 3.5, 3.5], dtype=np.float32),
                nDetector=np.array([80, 80], dtype=np.int32),
                dDetector=np.array([3.5, 3.5], dtype=np.float32),
                offOrigin=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                offDetector=off_det_mm,
                mode=np.array("cone"),
            )

            # Held-out test projections
            t_test = torch.linspace(0.08, 0.92, 6, device=dev)
            ang_test = (t_test.cpu().numpy() * spec["arc"] + 0.17) % (2.0 * np.pi)
            cams_te = [make_verifier_camera(scanner_cfg_w, a, off_u_w, off_v_w, dev) for a in ang_test]
            projs_te_w = torch.stack(
                [render_gt_projection_world(c, motion, t.item(), scanner_cfg_w, ref_grid) for c, t in zip(cams_te, t_test)],
                dim=0,
            )
            t_eval = np.linspace(0.0, 1.0, 8, dtype=np.float32)

            # Run solver CLI in subprocess
            torch.cuda.empty_cache()
            t0 = time.time()
            proc = subprocess.run(
                [sys.executable, "-m", "cbct4d.reconstruct", "--input", scan_path, "--output", out_dir, "--seed", "0"],
                capture_output=True, text=True, check=False,
            )
            dt_solve = time.time() - t0
            total_solver_time += dt_solve
            if proc.returncode != 0:
                invariant_failures.append(f"{spec['name']}: CLI exit {proc.returncode}: {proc.stderr[-300:]}")
                print(f"[FAIL] {spec['name']} CLI exit {proc.returncode}")
                continue

            model_path = os.path.join(out_dir, "model.npz")
            if not os.path.isfile(model_path):
                invariant_failures.append(f"{spec['name']}: missing model.npz")
                continue

            m = np.load(model_path, allow_pickle=False)
            xyz_np = np.asarray(m["xyz"], dtype=np.float32)
            dens_np = np.asarray(m["density"], dtype=np.float32)
            scale_np = np.asarray(m["scaling"], dtype=np.float32)
            rot_np = np.asarray(m["rotation"], dtype=np.float32)
            n_g = xyz_np.shape[0]
            if not (100 <= n_g <= 8000):
                invariant_failures.append(f"{spec['name']}: N_g={n_g} out of [100,8000]")
            if not (np.isfinite(xyz_np).all() and np.isfinite(dens_np).all() and np.isfinite(scale_np).all() and np.isfinite(rot_np).all()):
                invariant_failures.append(f"{spec['name']}: non-finite Gaussian parameters")
            if float(dens_np.min()) < 0.0 or float(scale_np.min()) <= 0.0:
                invariant_failures.append(f"{spec['name']}: invalid density/scaling bounds")
            qnorm = np.linalg.norm(rot_np, axis=-1)
            if float(np.abs(qnorm - 1.0).max()) > 1e-3:
                invariant_failures.append(f"{spec['name']}: unnormalized quaternions")

            xyz_t = torch.tensor(xyz_np, device=dev)
            dens_t = torch.tensor(dens_np, device=dev)
            scale_t = torch.tensor(scale_np, device=dev)
            rot_t = torch.tensor(rot_np, device=dev)

            # Evaluate deformation on Gaussian centers + moving ROI + tumors + FD probe points
            calls_before = ffd_call_count[0]
            disp_g_te, K_g_te = evaluate_deformation(out_dir, xyz_np, t_test.cpu().numpy().astype(np.float32))
            if ffd_call_count[0] == calls_before:
                invariant_failures.append(f"{spec['name']}: evaluate_deformation bypassed cbct4d.ffd.FFD")

            # Held-out novel view projection NRMSE via verifier's CUDA GaussianRasterizer
            proj_nrmses = []
            m2_dummy = torch.zeros_like(xyz_t)
            with torch.no_grad():
                for k, (cam, gt_p) in enumerate(zip(cams_te, projs_te_w)):
                    dg = torch.tensor(disp_g_te[k], device=dev)
                    Kg = torch.tensor(K_g_te[k], device=dev)
                    pred_p, _ = cam["rast"](
                        means3D=(xyz_t + dg).contiguous(),
                        means2D=m2_dummy,
                        opacities=dens_t.contiguous(),
                        scales=scale_t.contiguous(),
                        rotations=rot_t.contiguous(),
                        deformJacobians=Kg.contiguous(),
                    )
                    rmse_p = torch.sqrt(((pred_p[0] - gt_p) ** 2).mean()).item()
                    proj_nrmses.append(100.0 * rmse_p / float(gt_p.max().item()))

            # Moving ROI & tumor mask
            ref_vol = sample_ref_grid(ref_grid, grid_pts)
            max_gt_disp = torch.zeros(64, 64, 64, device=dev)
            for tv in t_eval:
                max_gt_disp = torch.maximum(max_gt_disp, motion.forward_disp(grid_pts, float(tv)).norm(dim=-1))
            moving_mask = (max_gt_disp > 0.035) & (ref_vol > 0.002) & fov_mask
            moving_pts = grid_pts[moving_mask]
            moving_pts_np = moving_pts.cpu().numpy().astype(np.float32)
            tumor_pts_np = np.array([tp for tp, _, _ in spec["anatomy"]["tumors"]], dtype=np.float32)
            tumor_pts = torch.tensor(tumor_pts_np, device=dev)

            # Canonical zero-temporal-mean gauge check on 64 interior moving points
            probe_sub = moving_pts_np[:: max(1, len(moving_pts_np) // 64)][:64]
            disp_gauge, _ = evaluate_deformation(out_dir, probe_sub, t_train.cpu().numpy().astype(np.float32))
            max_gauge_mm = float(np.linalg.norm(disp_gauge.mean(axis=0), axis=-1).max() / scene_scale)
            if max_gauge_mm > THRESHOLDS["max_gauge_mm"]:
                invariant_failures.append(f"{spec['name']}: gauge_mm={max_gauge_mm:.3f} > {THRESHOLDS['max_gauge_mm']}")

            # Exact analytical Jacobian vs central FD check on 32 interior points at 2 timestamps
            fd_pts = probe_sub[:32]
            t_fd = np.array([0.25, 0.72], dtype=np.float32)
            _, K_fd_pred = evaluate_deformation(out_dir, fd_pts, t_fd)
            eps = 1e-3
            K_fd_num = np.zeros_like(K_fd_pred)
            for j in range(3):
                step = np.zeros((1, 3), dtype=np.float32); step[0, j] = eps
                dp, _ = evaluate_deformation(out_dir, fd_pts + step, t_fd)
                dm, _ = evaluate_deformation(out_dir, fd_pts - step, t_fd)
                K_fd_num[:, :, :, j] = (dp - dm) / (2.0 * eps)
            K_fd_num += np.eye(3, dtype=np.float32)[None, None, :, :]
            fd_jac_err = float(np.linalg.norm(K_fd_pred - K_fd_num) / (np.linalg.norm(K_fd_num) + 1e-12))
            if fd_jac_err > THRESHOLDS["max_fd_jac_err"]:
                invariant_failures.append(f"{spec['name']}: fd_jac_err={fd_jac_err:.5f} > {THRESHOLDS['max_fd_jac_err']}")

            # Evaluate 4D volumes, moving DSSIM, DVF EPE, Tumor TRE, Jacobian MAE & safety
            disp_g_ev, K_g_ev = evaluate_deformation(out_dir, xyz_np, t_eval)
            disp_m_ev, K_m_ev = evaluate_deformation(out_dir, moving_pts_np, t_eval)
            disp_t_ev, _ = evaluate_deformation(out_dir, tumor_pts_np, t_eval)

            vol_rmses_e3, mov_dssims, epes_mm, tres_mm, jac_maes = [], [], [], [], []
            min_det, max_det, folded_cnt, total_cnt = 1e9, -1e9, 0, 0
            with torch.no_grad():
                for k, tv in enumerate(t_eval):
                    vol_gt = eval_gt_volume(motion, float(tv), ref_grid, n_vox=64, device=dev)
                    vol_pred = voxelize_deformed_verifier(
                        xyz_t, dens_t, scale_t, rot_t,
                        torch.tensor(disp_g_ev[k], device=dev),
                        torch.tensor(K_g_ev[k], device=dev),
                        n_vox=64,
                    )
                    rmse_fov = torch.sqrt(((vol_pred[fov_mask] - vol_gt[fov_mask]) ** 2).mean()).item() * 1000.0
                    vol_rmses_e3.append(rmse_fov)
                    mov_dssims.append(1.0 - compute_ssim_3d_masked(vol_pred, vol_gt, moving_mask))

                    disp_pm = torch.tensor(disp_m_ev[k], device=dev)
                    K_pm = torch.tensor(K_m_ev[k], device=dev)
                    disp_gm = motion.forward_disp(moving_pts, float(tv))
                    K_gm = motion.forward_jac(moving_pts, float(tv))
                    epes_mm.append((disp_pm - disp_gm).norm(dim=-1).mean().item() / scene_scale)

                    det_p = torch.linalg.det(K_pm)
                    det_g = torch.linalg.det(K_gm)
                    jac_maes.append((det_p - det_g).abs().mean().item())
                    min_det = min(min_det, float(det_p.min().item()))
                    max_det = max(max_det, float(det_p.max().item()))
                    folded_cnt += int((det_p <= 0.0).sum().item())
                    total_cnt += int(det_p.numel())

                    disp_tp = torch.tensor(disp_t_ev[k], device=dev)
                    disp_tg = motion.forward_disp(tumor_pts, float(tv))
                    tres_mm.append((disp_tp - disp_tg).norm(dim=-1).mean().item() / scene_scale)

            if folded_cnt > 0 or min_det < THRESHOLDS["min_jac_det"] or max_det > THRESHOLDS["max_jac_det"]:
                invariant_failures.append(f"{spec['name']}: detK=[{min_det:.3f},{max_det:.3f}] folded={folded_cnt}")

            rec = {
                "name": spec["name"],
                "time_s": round(dt_solve, 2),
                "n_g": int(n_g),
                "vol_rmse_e3": float(np.mean(vol_rmses_e3)),
                "moving_dssim": float(np.mean(mov_dssims)),
                "heldout_proj_nrmse_pct": float(np.mean(proj_nrmses)),
                "dvf_epe_mm": float(np.mean(epes_mm)),
                "tumor_tre_mm": float(np.mean(tres_mm)),
                "jac_det_mae": float(np.mean(jac_maes)),
                "min_jac_det": float(min_det),
                "max_jac_det": float(max_det),
                "folded_voxels": int(folded_cnt),
                "fd_jac_err": float(fd_jac_err),
                "gauge_mm": float(max_gauge_mm),
            }
            regime_records.append(rec)
            print(
                f"  {rec['name']:30s} | {rec['time_s']:4.1f}s | vRMSE={rec['vol_rmse_e3']:.3f} | "
                f"mDSSIM={rec['moving_dssim']:.3f} | pNRMSE={rec['heldout_proj_nrmse_pct']:.2f}% | "
                f"EPE={rec['dvf_epe_mm']:.2f}mm | TRE={rec['tumor_tre_mm']:.2f}mm | jMAE={rec['jac_det_mae']:.3f} | "
                f"det=[{rec['min_jac_det']:.2f},{rec['max_jac_det']:.2f}] | fd={rec['fd_jac_err']:.1e} | gauge={rec['gauge_mm']:.3f}mm"
            )

    if len(regime_records) < len(specs):
        summary = {"passed": False, "invariant_failures": invariant_failures, "regimes": regime_records}
        if out_json:
            with open(out_json, "w") as f:
                json.dump(summary, f, indent=2)
        return summary

    agg = {
        "mean_vol_rmse_e3": float(np.mean([r["vol_rmse_e3"] for r in regime_records])),
        "worst_vol_rmse_e3": float(np.max([r["vol_rmse_e3"] for r in regime_records])),
        "mean_moving_dssim": float(np.mean([r["moving_dssim"] for r in regime_records])),
        "worst_moving_dssim": float(np.max([r["moving_dssim"] for r in regime_records])),
        "mean_heldout_proj_nrmse_pct": float(np.mean([r["heldout_proj_nrmse_pct"] for r in regime_records])),
        "worst_heldout_proj_nrmse_pct": float(np.max([r["heldout_proj_nrmse_pct"] for r in regime_records])),
        "mean_dvf_epe_mm": float(np.mean([r["dvf_epe_mm"] for r in regime_records])),
        "worst_dvf_epe_mm": float(np.max([r["dvf_epe_mm"] for r in regime_records])),
        "mean_tumor_tre_mm": float(np.mean([r["tumor_tre_mm"] for r in regime_records])),
        "worst_tumor_tre_mm": float(np.max([r["tumor_tre_mm"] for r in regime_records])),
        "mean_jac_det_mae": float(np.mean([r["jac_det_mae"] for r in regime_records])),
        "worst_jac_det_mae": float(np.max([r["jac_det_mae"] for r in regime_records])),
        "min_jac_det": float(np.min([r["min_jac_det"] for r in regime_records])),
        "max_jac_det": float(np.max([r["max_jac_det"] for r in regime_records])),
        "total_solver_time_s": float(total_solver_time),
        "total_wall_time_s": float(time.time() - t_suite_start),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / 1e6),
        "peak_ram_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
    }

    metric_failures = []
    headrooms = {}
    for k in [
        "mean_vol_rmse_e3", "worst_vol_rmse_e3",
        "mean_moving_dssim", "worst_moving_dssim",
        "mean_heldout_proj_nrmse_pct", "worst_heldout_proj_nrmse_pct",
        "mean_dvf_epe_mm", "worst_dvf_epe_mm",
        "mean_tumor_tre_mm", "worst_tumor_tre_mm",
        "mean_jac_det_mae", "worst_jac_det_mae",
    ]:
        thr = THRESHOLDS[k]
        val = agg[k]
        hr_pct = 100.0 * (thr - val) / thr
        headrooms[k] = round(hr_pct, 2)
        if val > thr:
            metric_failures.append(f"{k}: {val:.4f} > {thr:.4f}")

    # Count per-regime worst-case failures
    regime_fail_count = 0
    for r in regime_records:
        if (
            r["vol_rmse_e3"] > THRESHOLDS["worst_vol_rmse_e3"]
            or r["moving_dssim"] > THRESHOLDS["worst_moving_dssim"]
            or r["heldout_proj_nrmse_pct"] > THRESHOLDS["worst_heldout_proj_nrmse_pct"]
            or r["dvf_epe_mm"] > THRESHOLDS["worst_dvf_epe_mm"]
            or r["tumor_tre_mm"] > THRESHOLDS["worst_tumor_tre_mm"]
            or r["jac_det_mae"] > THRESHOLDS["worst_jac_det_mae"]
            or r["min_jac_det"] < THRESHOLDS["min_jac_det"]
        ):
            regime_fail_count += 1

    passed = (len(invariant_failures) == 0) and (len(metric_failures) == 0)
    print("\n================= SUITE SUMMARY =================")
    for k, hr in headrooms.items():
        status = "PASS" if agg[k] <= THRESHOLDS[k] else "FAIL"
        print(f"  {k:30s}: {agg[k]:7.4f}  (limit <= {THRESHOLDS[k]:7.4f}) | headroom={hr:+6.2f}% [{status}]")
    print(f"  min_jac_det={agg['min_jac_det']:.3f}, max_jac_det={agg['max_jac_det']:.3f}, solver_time={agg['total_solver_time_s']:.1f}s, wall={agg['total_wall_time_s']:.1f}s, VRAM={agg['peak_vram_mb']:.1f}MB")
    print(f"  invariant_failures={len(invariant_failures)}, metric_failures={len(metric_failures)}, regimes_violating_worst_cap={regime_fail_count}/{len(regime_records)}")
    print(f"  FINAL VERDICT: {'PASS (1.0)' if passed else 'FAIL (0.0)'}")

    summary = {
        "passed": passed,
        "seed_offset": seed_offset,
        "aggregate": agg,
        "headrooms_pct": headrooms,
        "invariant_failures": invariant_failures,
        "metric_failures": metric_failures,
        "regimes_violating_worst_cap": regime_fail_count,
        "regimes": regime_records,
    }
    if out_json:
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--max-regimes", type=int, default=12)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    res = evaluate_suite(seed_offset=args.seed_offset, max_regimes=args.max_regimes, out_json=args.out_json)
    sys.exit(0 if res["passed"] else 1)
