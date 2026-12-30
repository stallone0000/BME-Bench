"""Independent hidden 12-regime thoracic respiratory CT benchmark generator & metrics.

Strictly implements the data model, physical conventions, reference renderer,
and binary grading rules defined in CONTRACT.md.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Independent Reference Renderer (exact CONTRACT.md numerical definition)
# ---------------------------------------------------------------------------

class RefSpatialTransform(nn.Module):
    def __init__(self, size):
        super().__init__()
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors, indexing="ij")
        grid = torch.stack(grids).unsqueeze(0).to(torch.float32)
        self.register_buffer("grid", grid)

    def forward(self, src, flow, mode="bilinear"):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            if shape[i] > 1:
                new_locs[:, i, ...] = 2.0 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
            else:
                new_locs[:, i, ...] = 0.0
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return F.grid_sample(src, new_locs, mode=mode, align_corners=True, padding_mode="border")


def ref_integrate_svf(v, stn, steps=7):
    if steps <= 0:
        return v
    flow = v / (2 ** steps)
    for _ in range(steps):
        flow = flow + stn(flow, flow, mode="bilinear")
    return flow


@torch.no_grad()
def ref_render(ct: np.ndarray, velocity: np.ndarray, spacing: np.ndarray):
    stn = RefSpatialTransform(ct.shape)
    scale = torch.from_numpy(np.ascontiguousarray(spacing, dtype=np.float32)).reshape(1, 3, 1, 1, 1)
    svf_t = torch.from_numpy(np.ascontiguousarray(velocity, dtype=np.float32)) / scale
    flow_t = ref_integrate_svf(svf_t, stn, steps=7)
    moving_t = torch.from_numpy(np.ascontiguousarray(ct, dtype=np.float32))[None, None].expand(
        len(velocity), -1, -1, -1, -1
    )
    warped_t = stn(moving_t, flow_t)
    return (flow_t * scale).numpy(), warped_t[:, 0].numpy()


# ---------------------------------------------------------------------------
# Exact Jacobian & Metric Evaluation (CONTRACT.md)
# ---------------------------------------------------------------------------

def compute_jacobian(disp_mm: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Compute J = det(I + d(disp)/d(x)) with centred interior and one-sided face differences."""
    u = np.asarray(disp_mm, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    Q, _, D, H, W = u.shape
    jac = np.zeros((Q, 3, 3, D, H, W), dtype=np.float64)

    jac[:, :, 0, 0, :, :] = (u[:, :, 1, :, :] - u[:, :, 0, :, :]) / sp[0]
    jac[:, :, 0, -1, :, :] = (u[:, :, -1, :, :] - u[:, :, -2, :, :]) / sp[0]
    if D > 2:
        jac[:, :, 0, 1:-1, :, :] = (u[:, :, 2:, :, :] - u[:, :, :-2, :, :]) / (2.0 * sp[0])

    jac[:, :, 1, :, 0, :] = (u[:, :, :, 1, :] - u[:, :, :, 0, :]) / sp[1]
    jac[:, :, 1, :, -1, :] = (u[:, :, :, -1, :] - u[:, :, :, -2, :]) / sp[1]
    if H > 2:
        jac[:, :, 1, :, 1:-1, :] = (u[:, :, :, 2:, :] - u[:, :, :, :-2, :]) / (2.0 * sp[1])

    jac[:, :, 2, :, :, 0] = (u[:, :, :, :, 1] - u[:, :, :, :, 0]) / sp[2]
    jac[:, :, 2, :, :, -1] = (u[:, :, :, :, -1] - u[:, :, :, :, -2]) / sp[2]
    if W > 2:
        jac[:, :, 2, :, :, 1:-1] = (u[:, :, :, :, 2:] - u[:, :, :, :, :-2]) / (2.0 * sp[2])

    for a in range(3):
        jac[:, a, a] += 1.0

    j00, j01, j02 = jac[:, 0, 0], jac[:, 0, 1], jac[:, 0, 2]
    j10, j11, j12 = jac[:, 1, 0], jac[:, 1, 1], jac[:, 1, 2]
    j20, j21, j22 = jac[:, 2, 0], jac[:, 2, 1], jac[:, 2, 2]
    return (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )


CEILINGS = {
    "pooled": {
        "landmark": 0.0695,
        "ct": 5.8,
        "logvol": 0.00855,
        "transition": 0.019,
    },
    "regime": {
        "landmark": 0.0845,
        "ct": 7.12,
        "logvol": 0.0108,
        "transition": 0.02747,
    },
}


def evaluate_prediction(case: dict, pred_vel: np.ndarray) -> dict:
    """Evaluate a single phantom prediction against ground truth."""
    ct = case["scan"]["ct"]
    spacing = case["scan"]["spacing"]
    K = case["K"]
    D = ct.shape[0]
    Q = case["scan"]["query"].shape[0]
    expected_shape = (Q, 3, *ct.shape)

    if not isinstance(pred_vel, np.ndarray) or pred_vel.dtype != np.float32 or pred_vel.shape != expected_shape:
        return {"ok": False, "error": f"bad shape/dtype: {type(pred_vel)} {getattr(pred_vel, 'dtype', None)} {getattr(pred_vel, 'shape', None)}"}
    if not np.isfinite(pred_vel).all():
        return {"ok": False, "error": "non-finite predicted velocity"}

    max_abs_v = float(np.max(np.abs(pred_vel)))
    vel_bound_ok = max_abs_v <= 40.0

    disp_pred, ct_pred = ref_render(ct, pred_vel, spacing)
    if not (np.isfinite(disp_pred).all() and np.isfinite(ct_pred).all()):
        return {"ok": False, "error": "non-finite rendered displacement/CT"}

    J_pred = compute_jacobian(disp_pred, spacing)
    j_min = float(np.min(J_pred))
    j_max = float(np.max(J_pred))
    jac_bound_ok = (j_min > 0.0) and (j_max < 4.0)

    disp_true = case["disp_true"]
    ct_true = case["ct_true"]
    J_true = case["J_true"]
    M = case["support_mask"]
    lm = case["landmarks"]

    e = disp_pred.astype(np.float64) - disp_true.astype(np.float64)

    e_lm = e[:, :, lm[:, 0], lm[:, 1], lm[:, 2]]
    lm_rms = float(np.sqrt(np.mean(np.sum(e_lm ** 2, axis=1))))

    ct_diff = ct_pred[:, M].astype(np.float64) - ct_true[:, M].astype(np.float64)
    ct_rms = float(np.sqrt(np.mean(ct_diff ** 2)))

    if jac_bound_ok:
        logvol_diff = np.log(J_pred[:, M]) - np.log(J_true[:, M])
        logvol_rms = float(np.sqrt(np.mean(logvol_diff ** 2)))
    else:
        logvol_rms = float("inf")

    seams = list(range(K, D, K))
    jump = e[:, :, seams, :, :] - e[:, :, [d - 1 for d in seams], :, :]
    trans_rms = float(np.sqrt(np.mean(np.sum(jump ** 2, axis=1))))

    dup_err = 0.0
    for i, j in case.get("duplicate_query_pairs", []):
        dup_err = max(dup_err, float(np.max(np.abs(pred_vel[i] - pred_vel[j]))))

    return {
        "ok": vel_bound_ok and jac_bound_ok and np.isfinite(logvol_rms),
        "vel_bound_ok": vel_bound_ok,
        "jac_bound_ok": jac_bound_ok,
        "max_abs_v": max_abs_v,
        "j_min": j_min,
        "j_max": j_max,
        "landmark": lm_rms,
        "ct": ct_rms,
        "logvol": logvol_rms,
        "transition": trans_rms,
        "dup_query_max_diff": dup_err,
    }


# ---------------------------------------------------------------------------
# 12 Adversarial Biomedical Regimes (24 Independent Phantoms)
# ---------------------------------------------------------------------------

REGIME_SPECS = [
    # 1. Baseline nominal
    dict(
        name="R01_baseline_nominal",
        shapes=[(3, 12, 22, 24, 24), (3, 12, 23, 24, 26)],
        spacings=[(2.0, 2.0, 2.0), (2.2, 1.8, 1.8)],
        amp_scale=1.25,
        shear_scale=1.0,
        drift_scale=1.4,
        scatter_int=0.020,
        scatter_face=0.26,
        blob_count=2,
        blob_amp=1.4,
        nav_per_state=(45, 60),
        nav_sigma=0.030,
        nav_outlier_rate=0.08,
        nav_outlier_amp=4.5,
        code_cond=1.8,
        query_extrap=1.05,
        ct_contrast=0.95,
    ),
    # 2. Deep diaphragmatic excursion & strong nonlinearity (||exp(v) - v|| >> 0.4 mm)
    dict(
        name="R02_deep_excursion_nonlinear",
        shapes=[(3, 14, 26, 26, 26), (3, 12, 23, 26, 24)],
        spacings=[(2.2, 2.0, 2.0), (2.0, 2.1, 2.1)],
        amp_scale=1.70,
        shear_scale=1.05,
        drift_scale=1.5,
        scatter_int=0.019,
        scatter_face=0.25,
        blob_count=2,
        blob_amp=1.4,
        nav_per_state=(50, 65),
        nav_sigma=0.028,
        nav_outlier_rate=0.08,
        nav_outlier_amp=5.0,
        code_cond=1.9,
        query_extrap=1.08,
        ct_contrast=0.90,
    ),
    # 3. Tangential pleural sliding shear across sharp lung transition
    dict(
        name="R03_pleural_sliding_shear",
        shapes=[(3, 12, 23, 28, 26), (3, 14, 25, 26, 28)],
        spacings=[(1.9, 1.8, 1.8), (2.0, 1.8, 1.8)],
        amp_scale=1.25,
        shear_scale=2.2,
        drift_scale=1.3,
        scatter_int=0.020,
        scatter_face=0.24,
        blob_count=2,
        blob_amp=1.4,
        nav_per_state=(48, 62),
        nav_sigma=0.030,
        nav_outlier_rate=0.08,
        nav_outlier_amp=4.5,
        code_cond=2.0,
        query_extrap=1.05,
        ct_contrast=0.95,
        sharp_pleura=True,
    ),
    # 4. Long 5-6 slab stack with heavy quadratic + mixed drift chain
    dict(
        name="R04_long_stack_drift_chain",
        shapes=[(6, 10, 33, 22, 22), (5, 10, 29, 24, 22)],
        spacings=[(2.3, 2.0, 2.0), (2.4, 1.9, 1.9)],
        amp_scale=1.25,
        shear_scale=1.0,
        drift_scale=3.0,
        scatter_int=0.019,
        scatter_face=0.26,
        blob_count=2,
        blob_amp=1.5,
        nav_per_state=(68, 84),
        nav_sigma=0.028,
        nav_outlier_rate=0.08,
        nav_outlier_amp=5.0,
        code_cond=2.0,
        query_extrap=1.05,
        ct_contrast=0.90,
    ),
    # 5. Heavy heteroscedastic crop-face scatter (targets Transition RMS)
    dict(
        name="R05_heavy_crop_face_noise",
        shapes=[(4, 12, 28, 24, 24), (4, 14, 32, 24, 24)],
        spacings=[(2.1, 1.9, 1.9), (2.0, 2.0, 2.0)],
        amp_scale=1.20,
        shear_scale=1.0,
        drift_scale=1.5,
        scatter_int=0.018,
        scatter_face=0.48,
        blob_count=2,
        blob_amp=1.3,
        nav_per_state=(52, 66),
        nav_sigma=0.028,
        nav_outlier_rate=0.08,
        nav_outlier_amp=4.5,
        code_cond=1.9,
        query_extrap=1.05,
        ct_contrast=0.90,
    ),
    # 6. Prominent localized spatially coherent slab artifacts
    dict(
        name="R06_coherent_slab_artifacts",
        shapes=[(4, 12, 27, 26, 26), (3, 12, 23, 26, 26)],
        spacings=[(2.0, 1.9, 1.9), (2.2, 1.8, 1.8)],
        amp_scale=1.20,
        shear_scale=1.0,
        drift_scale=1.5,
        scatter_int=0.019,
        scatter_face=0.25,
        blob_count=3,
        blob_amp=1.8,
        nav_per_state=(54, 68),
        nav_sigma=0.028,
        nav_outlier_rate=0.08,
        nav_outlier_amp=5.0,
        code_cond=1.9,
        query_extrap=1.05,
        ct_contrast=0.90,
    ),
    # 7. Sparse uneven navigators with high gross vector outlier rate + valid zeros
    dict(
        name="R07_sparse_outlier_navigators",
        shapes=[(3, 12, 22, 26, 26), (3, 12, 24, 24, 26)],
        spacings=[(2.1, 1.9, 1.9), (2.0, 2.0, 2.0)],
        amp_scale=1.20,
        shear_scale=1.0,
        drift_scale=1.6,
        scatter_int=0.019,
        scatter_face=0.25,
        blob_count=2,
        blob_amp=1.3,
        nav_per_state=(26, 60),
        nav_sigma=0.028,
        nav_outlier_rate=0.18,
        nav_outlier_amp=8.0,
        code_cond=1.8,
        query_extrap=1.0,
        ct_contrast=0.95,
        include_valid_zeros=True,
    ),
    # 8. Strongly anisotropic voxel spacing within [1, 4] mm
    dict(
        name="R08_anisotropic_spacing",
        shapes=[(3, 10, 19, 28, 28), (4, 10, 24, 26, 26)],
        spacings=[(3.5, 1.4, 1.4), (1.4, 3.0, 2.6)],
        amp_scale=1.25,
        shear_scale=1.1,
        drift_scale=1.6,
        scatter_int=0.019,
        scatter_face=0.25,
        blob_count=2,
        blob_amp=1.5,
        nav_per_state=(54, 68),
        nav_sigma=0.028,
        nav_outlier_rate=0.09,
        nav_outlier_amp=5.0,
        code_cond=2.0,
        query_extrap=1.05,
        ct_contrast=0.95,
    ),
    # 9. Ill-conditioned hysteresis + amplitude extrapolation + duplicate/negated queries
    dict(
        name="R09_extrapolation_hysteresis",
        shapes=[(4, 12, 26, 24, 24), (3, 12, 22, 26, 24)],
        spacings=[(2.1, 1.9, 1.9), (2.0, 2.0, 2.0)],
        amp_scale=1.20,
        shear_scale=1.15,
        drift_scale=1.4,
        scatter_int=0.018,
        scatter_face=0.23,
        blob_count=2,
        blob_amp=1.2,
        nav_per_state=(62, 76),
        nav_sigma=0.026,
        nav_outlier_rate=0.08,
        nav_outlier_amp=5.0,
        code_cond=3.5,
        query_extrap=1.25,
        ct_contrast=0.90,
        duplicate_query=True,
    ),
    # 10. Boundary padding & non-square H!=W (extreme padding K-1 vs zero padding)
    dict(
        name="R10_padding_and_aspect",
        shapes=[(2, 16, 17, 20, 32), (5, 10, 30, 30, 20)],
        spacings=[(2.3, 1.8, 1.6), (2.0, 1.6, 2.2)],
        amp_scale=1.25,
        shear_scale=1.05,
        drift_scale=1.5,
        scatter_int=0.019,
        scatter_face=0.25,
        blob_count=2,
        blob_amp=1.4,
        nav_per_state=(64, 78),
        nav_sigma=0.028,
        nav_outlier_rate=0.08,
        nav_outlier_amp=4.5,
        code_cond=2.0,
        query_extrap=1.05,
        ct_contrast=0.95,
    ),
    # 11. High-contrast vessels/ribs/nodule pathology & strong diaphragm compression
    dict(
        name="R11_high_contrast_pathology",
        shapes=[(3, 14, 25, 28, 28), (3, 12, 23, 28, 28)],
        spacings=[(2.0, 1.7, 1.7), (1.9, 1.8, 1.8)],
        amp_scale=1.30,
        shear_scale=1.2,
        drift_scale=1.4,
        scatter_int=0.018,
        scatter_face=0.24,
        blob_count=2,
        blob_amp=1.3,
        nav_per_state=(58, 72),
        nav_sigma=0.026,
        nav_outlier_rate=0.08,
        nav_outlier_amp=4.5,
        code_cond=1.8,
        query_extrap=1.05,
        ct_contrast=1.25,
        add_nodule=True,
    ),
    # 12. Combined multi-mechanism adversarial stress
    dict(
        name="R12_combined_adversarial",
        shapes=[(5, 12, 34, 26, 26), (4, 12, 27, 26, 28)],
        spacings=[(2.5, 1.7, 1.8), (2.3, 1.7, 1.7)],
        amp_scale=1.35,
        shear_scale=1.5,
        drift_scale=2.2,
        scatter_int=0.018,
        scatter_face=0.38,
        blob_count=2,
        blob_amp=1.7,
        nav_per_state=(68, 84),
        nav_sigma=0.025,
        nav_outlier_rate=0.14,
        nav_outlier_amp=7.0,
        code_cond=2.4,
        query_extrap=1.12,
        ct_contrast=0.80,
        sharp_pleura=False,
    ),
]


def _poly2_basis(coords_norm: np.ndarray) -> np.ndarray:
    z, y, x = coords_norm[:, 0], coords_norm[:, 1], coords_norm[:, 2]
    return np.stack(
        [np.ones_like(z), z, y, x, z * z, z * y, z * x, y * y, y * x, x * x],
        axis=-1,
    )


def _build_thoracic_anatomy(
    D: int, H: int, W: int, spacing: np.ndarray, rng: np.random.Generator,
    ct_contrast: float = 1.0, sharp_pleura: bool = False, add_nodule: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    zz = np.linspace(-1.0, 1.0, D, dtype=np.float64)[:, None, None]
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float64)[None, :, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float64)[None, None, :]

    cx = rng.uniform(-0.05, 0.05)
    cy = rng.uniform(-0.05, 0.05)
    rx_body = rng.uniform(0.84, 0.90)
    ry_body = rng.uniform(0.76, 0.84)

    body_r2 = ((xx - cx) / rx_body) ** 2 + ((yy - cy) / ry_body) ** 2
    body_soft = 1.0 / (1.0 + np.exp((body_r2 - 1.0) * 14.0))

    diaph_z = 0.42 + 0.14 * ((xx - cx) ** 2 + (yy - cy - 0.05) ** 2) + rng.uniform(-0.05, 0.05)

    lx_off = rng.uniform(0.32, 0.37)
    rx_off = rng.uniform(0.32, 0.37)
    l_ell = (
        ((xx - cx - lx_off) / 0.34) ** 2
        + ((yy - cy - 0.02) / 0.48) ** 2
        + ((zz + 0.14) / 0.72) ** 2
    )
    r_ell = (
        ((xx - cx + rx_off) / 0.34) ** 2
        + ((yy - cy - 0.02) / 0.48) ** 2
        + ((zz + 0.14) / 0.72) ** 2
    )
    lung_ell_sdf = np.minimum(l_ell, r_ell) - 1.0
    diaph_sdf = (zz - diaph_z) / 0.28
    beta = 10.0 if sharp_pleura else 7.0
    lung_sdf = np.maximum(lung_ell_sdf, diaph_sdf) + np.log1p(
        np.exp(-beta * np.abs(lung_ell_sdf - diaph_sdf))
    ) / beta

    steepness = 11.0 if sharp_pleura else 7.0
    lung = 1.0 / (1.0 + np.exp(lung_sdf * steepness))
    lung = np.clip(lung * body_soft, 0.0, 1.0)

    ct = -1000.0 + body_soft * 1045.0
    ct = ct * (1.0 - lung) + (-740.0 + 35.0 * np.sin(3.5 * zz + 2.0 * xx)) * lung

    spine_r2 = ((xx - cx) / 0.14) ** 2 + ((yy - cy - 0.50) / 0.16) ** 2
    spine = np.exp(-3.5 * spine_r2) * (1.0 - lung) * body_soft
    ct += (380.0 * ct_contrast) * spine

    rib_ring = np.exp(-((np.sqrt(body_r2) - 0.86) / 0.065) ** 2)
    rib_z = 0.5 + 0.5 * np.cos(2.0 * math.pi * (3.5 * zz + rng.uniform(0, 1)))
    ribs = rib_ring * (rib_z ** 2) * (1.0 - lung) * body_soft
    ct += (290.0 * ct_contrast) * ribs

    heart_r2 = ((xx - cx + 0.07) / 0.22) ** 2 + ((yy - cy + 0.18) / 0.24) ** 2 + ((zz - 0.08) / 0.38) ** 2
    heart = np.exp(-2.8 * heart_r2) * (1.0 - lung) * body_soft
    ct += (45.0 * ct_contrast) * heart

    n_vessels = 7 if not add_nodule else 10
    for _ in range(n_vessels):
        side = rng.choice([-1.0, 1.0])
        vx0 = cx + side * rng.uniform(0.18, 0.45)
        vy0 = cy + rng.uniform(-0.22, 0.22)
        vz0 = rng.uniform(-0.45, 0.25)
        dvx = side * rng.uniform(0.12, 0.30)
        dvy = rng.uniform(-0.22, 0.22)
        dvz = rng.uniform(-0.20, 0.30)
        t_param = (
            (xx - vx0) * dvx + (yy - vy0) * dvy + (zz - vz0) * dvz
        ) / (dvx ** 2 + dvy ** 2 + dvz ** 2 + 1e-6)
        t_param = np.clip(t_param, 0.0, 1.0)
        dist2 = (
            (xx - (vx0 + t_param * dvx)) ** 2
            + (yy - (vy0 + t_param * dvy)) ** 2
            + (zz - (vz0 + t_param * dvz)) ** 2
        )
        width = rng.uniform(0.055, 0.095)
        vessel = np.exp(-dist2 / (2.0 * width ** 2)) * lung
        ct += (rng.uniform(220.0, 420.0) * ct_contrast) * vessel

    phase = rng.uniform(0, 2 * math.pi, size=4)
    tex = (
        np.sin(4.5 * zz + 3.2 * yy + phase[0]) * np.cos(3.8 * xx + phase[1])
        + 0.6 * np.sin(5.2 * xx - 4.1 * zz + phase[2]) * np.cos(4.7 * yy + phase[3])
    )
    ct += (28.0 * ct_contrast) * tex * body_soft

    if add_nodule:
        for _ in range(2):
            side = rng.choice([-1.0, 1.0])
            nx = cx + side * rng.uniform(0.25, 0.42)
            ny = cy + rng.uniform(-0.18, 0.18)
            nz = rng.uniform(-0.25, 0.22)
            nr2 = ((xx - nx) / 0.11) ** 2 + ((yy - ny) / 0.11) ** 2 + ((zz - nz) / 0.13) ** 2
            nodule = np.exp(-2.2 * nr2) * lung
            ct += (620.0 * ct_contrast) * nodule

    liver = (1.0 / (1.0 + np.exp(-(zz - diaph_z) * 14.0))) * body_soft * (1.0 - lung)
    ct += (55.0 * ct_contrast) * liver

    ct = np.where(body_soft > 0.15, np.maximum(ct, -850.0), -1000.0)
    return ct.astype(np.float32), lung.astype(np.float32)


def _build_velocity_modes(
    D: int, H: int, W: int, spacing: np.ndarray, lung: np.ndarray,
    rng: np.random.Generator, amp_scale: float, shear_scale: float
) -> np.ndarray:
    """Build 3 physiologically realistic compartment-aware velocity modes (3, 3, D, H, W) in mm.

    Key biomechanics:
    - Large smooth craniocaudal & anteroposterior respiratory excursion inside lungs
      with significant spatial velocity gradient -> large nonlinear exp(v) - v (~0.4-1.5 mm)!
    - Tangential pleural sliding across the soft lung boundary (strong shear in d-component
      along lateral/anterior pleura without creating unphysical normal-direction Jacobian collapse).
    """
    zz = np.linspace(-1.0, 1.0, D, dtype=np.float64)[:, None, None]
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float64)[None, :, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float64)[None, None, :]
    f_l = lung.astype(np.float64)
    f_w = 1.0 - f_l

    # Physical domain extents in mm
    Lz = max((D - 1) * float(spacing[0]), 20.0)
    Ly = max((H - 1) * float(spacing[1]), 20.0)
    Lx = max((W - 1) * float(spacing[2]), 20.0)

    def smooth_comp(scale_d: float, scale_h: float, scale_w: float) -> np.ndarray:
        out = np.zeros((3, D, H, W), dtype=np.float64)
        scales = [scale_d, scale_h, scale_w]
        for a in range(3):
            p = rng.uniform(0, 2 * math.pi, size=3)
            out[a] = scales[a] * (
                rng.normal(0.0, 0.25)
                + rng.normal(0.0, 0.45) * np.sin(1.4 * zz + p[0]) * np.cos(0.6 * yy)
                + rng.normal(0.0, 0.35) * np.cos(1.3 * yy + p[1]) * np.cos(0.6 * zz)
                + rng.normal(0.0, 0.35) * np.sin(1.3 * xx + p[2]) * np.cos(0.6 * zz)
            )
        return out

    # Target physical strain ~ 0.16-0.25 * amp_scale along z so exp(v)-v is genuinely large (~0.4-1.5 mm!)
    base_vz = min(0.14 * Lz, 7.5) * amp_scale
    base_vy = min(0.09 * Ly, 4.2) * amp_scale
    base_vx = min(0.07 * Lx, 3.2) * amp_scale

    modes = np.zeros((3, 3, D, H, W), dtype=np.float64)

    # Mode 0: Primary inhalation/exhalation — strong craniocaudal diaphragm motion + anterior expansion
    # Shared smooth background (prevents normal-direction pinch across pleura) + tangential sliding jump in lung!
    shared_m0 = smooth_comp(0.25 * base_vz, 0.30 * base_vy, 0.25 * base_vx)
    # Smooth global craniocaudal ramp (zero at apex, strong inferior at diaphragm, tapering below)
    diaph_wave = np.sin(0.85 * math.pi * (zz + 0.35)) * np.exp(-0.35 * (zz - 0.15) ** 2)
    shared_m0[0] += 0.65 * base_vz * (0.45 + 0.65 * (zz + 0.4) * np.exp(-0.3 * zz ** 2))
    shared_m0[1] += -0.60 * base_vy * (0.55 - 0.50 * yy) * np.cos(0.75 * zz)
    shared_m0[2] += 0.45 * base_vx * xx * np.cos(0.65 * zz)

    # Tangential pleural sliding difference (primarily along d-axis inside lung vs chest wall!)
    slide_d0 = (0.55 * base_vz * shear_scale) * (0.6 + 0.5 * np.sin(1.2 * zz + 0.4)) * (0.85 + 0.15 * np.cos(1.3 * xx))
    slide_h0 = (-0.20 * base_vy * min(shear_scale, 1.5)) * np.cos(1.1 * zz)
    slide_w0 = (0.15 * base_vx * min(shear_scale, 1.5)) * xx * np.cos(1.0 * zz)

    modes[0] = shared_m0.copy()
    modes[0, 0] += f_l * slide_d0 - f_w * (0.25 * slide_d0)
    modes[0, 1] += f_l * slide_h0
    modes[0, 2] += f_l * slide_w0

    # Mode 1: Respiratory hysteresis / phase lag & anteroposterior-craniocaudal coupling
    shared_m1 = smooth_comp(0.30 * base_vz, 0.35 * base_vy, 0.30 * base_vx)
    shared_m1[0] += 0.55 * base_vz * np.cos(1.5 * zz + 0.3) * (0.7 + 0.3 * yy)
    shared_m1[1] += 0.55 * base_vy * np.sin(1.4 * zz + 0.5) * (0.8 + 0.2 * xx)
    shared_m1[2] += 0.40 * base_vx * np.sin(1.3 * zz) * np.cos(1.1 * yy)
    slide_d1 = (0.35 * base_vz * shear_scale) * np.cos(1.4 * zz - 0.3)
    modes[1] = shared_m1.copy()
    modes[1, 0] += f_l * slide_d1

    # Mode 2: Left-right asymmetry & upper/lower lobe differential shear
    shared_m2 = smooth_comp(0.28 * base_vz, 0.30 * base_vy, 0.35 * base_vx)
    shared_m2[0] += 0.55 * base_vz * xx * (0.65 + 0.35 * np.sin(1.3 * zz))
    shared_m2[1] += 0.40 * base_vy * xx * np.cos(1.2 * yy)
    shared_m2[2] += 0.45 * base_vx * (0.6 * np.sin(1.4 * zz) - 0.4 * yy)
    slide_d2 = (0.30 * base_vz * shear_scale) * xx * np.cos(1.2 * zz)
    modes[2] = shared_m2.copy()
    modes[2, 0] += f_l * slide_d2

    return modes.astype(np.float32)


def _build_code_and_query(
    rng: np.random.Generator, code_cond: float, query_extrap: float, duplicate_query: bool = False
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    A = rng.normal(size=(8, 3))
    U, _, _ = np.linalg.svd(A, full_matrices=False)
    B = rng.normal(size=(3, 3))
    V, _, _ = np.linalg.svd(B)
    s_vals = np.array([1.0, 1.0 / math.sqrt(code_cond), 1.0 / code_cond]) * 2.4
    code = (U * s_vals[None, :]) @ V.T
    code = code / (np.sqrt(np.mean(np.sum(code ** 2, axis=1))) + 1e-8) * 1.15

    q_raw = rng.normal(size=(5, 3))
    q_raw = q_raw / (np.linalg.norm(q_raw, axis=1, keepdims=True) + 1e-8)
    radii = rng.uniform(0.70, 1.15, size=(5, 1)) * query_extrap
    query = q_raw * radii
    query[0] = np.array([1.10, 0.35, -0.25]) * query_extrap
    query[1] = np.array([-0.95, 0.45, 0.30]) * query_extrap

    dup_pairs = []
    if duplicate_query:
        query[3] = query[1].copy()
        query[4] = -query[0].copy()
        dup_pairs.append((1, 3))

    return code.astype(np.float32), query.astype(np.float32), dup_pairs


def generate_phantom(regime_idx: int, phantom_idx: int, master_seed: int = 20260719) -> dict:
    spec = REGIME_SPECS[regime_idx]
    seed = master_seed + 1009 * regime_idx + 137 * phantom_idx
    rng = np.random.default_rng(seed)

    S, L, D, H, W = spec["shapes"][phantom_idx]
    K = L // 2
    assert L % 2 == 0 and 2 <= S <= 6 and 8 <= L <= 20 and 8 <= H <= 48 and 8 <= W <= 48
    assert L + (S - 2) * K < D <= L + (S - 1) * K
    spacing = np.array(spec["spacings"][phantom_idx], dtype=np.float32)

    ct, lung = _build_thoracic_anatomy(
        D, H, W, spacing, rng,
        ct_contrast=spec["ct_contrast"],
        sharp_pleura=spec.get("sharp_pleura", False),
        add_nodule=spec.get("add_nodule", False),
    )

    code, query, dup_pairs = _build_code_and_query(
        rng, spec["code_cond"], spec["query_extrap"],
        duplicate_query=spec.get("duplicate_query", False),
    )

    modes = _build_velocity_modes(D, H, W, spacing, lung, rng, spec["amp_scale"], spec["shear_scale"])
    for _ in range(10):
        v_cal = np.einsum("tm,madhw->tadhw", code, modes).astype(np.float32)
        v_qry = np.einsum("qm,madhw->qadhw", query, modes).astype(np.float32)
        disp_qry, ct_qry = ref_render(ct, v_qry, spacing)
        J_qry = compute_jacobian(disp_qry, spacing)
        disp_cal, _ = ref_render(ct, v_cal, spacing)
        J_cal = compute_jacobian(disp_cal, spacing)
        max_v = max(float(np.max(np.abs(v_cal))), float(np.max(np.abs(v_qry))))
        min_j = min(float(np.min(J_qry)), float(np.min(J_cal)))
        max_j = max(float(np.max(J_qry)), float(np.max(J_cal)))
        if max_v <= 24.0 and min_j >= 0.42 and max_j <= 2.45:
            break
        modes = (modes * 0.85).astype(np.float32)

    nonlin_rms = float(np.sqrt(np.mean(np.sum((disp_qry - v_qry) ** 2, axis=1))))

    T = 8
    raw = np.zeros((S, T, 3, L, H, W), dtype=np.float32)

    z_glob = np.linspace(-1.0, 1.0, D, dtype=np.float64)
    y_glob = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    x_glob = np.linspace(-1.0, 1.0, W, dtype=np.float64)

    j_idx = np.arange(L, dtype=np.float64)
    dist_face = np.minimum(j_idx, L - 1 - j_idx)
    face_profile = np.exp(-dist_face / 1.15)
    sigma_j = spec["scatter_int"] + (spec["scatter_face"] - spec["scatter_int"]) * face_profile

    drift_scale = spec["drift_scale"]
    poly_scales = np.array([1.0, 0.8, 0.7, 0.7, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5]) * drift_scale

    for s in range(S):
        d0 = s * K
        valid_len = min(L, D - d0)
        # On the two outer volume faces (s=0, j=0 and s=S-1, j=valid_len-1), keep moderate scatter
        # so border one-sided Jacobian doesn't have an unrecoverable irreducible floor, while ALL
        # internal crop faces (at overlap boundaries d=m*K!) get full scatter_face!
        sigma_s = sigma_j[:valid_len].copy()
        if s == 0:
            sigma_s[0] = min(sigma_s[0], spec["scatter_int"] * 2.5)
            sigma_s[1] = min(sigma_s[1], spec["scatter_int"] * 1.6)
        if s == S - 1:
            sigma_s[valid_len - 1] = min(sigma_s[valid_len - 1], spec["scatter_int"] * 2.5)
            if valid_len > 1:
                sigma_s[valid_len - 2] = min(sigma_s[valid_len - 2], spec["scatter_int"] * 1.6)
        # Use slab-local normalized z in [-1, 1] for drift generation (still exact degree-<=2 in global coords!)
        zz_s = z_glob[d0:d0 + valid_len]
        ZZ, YY, XX = np.meshgrid(zz_s, y_glob, x_glob, indexing="ij")
        coords = np.stack([ZZ.ravel(), YY.ravel(), XX.ravel()], axis=-1)
        B_poly = _poly2_basis(coords)

        for t in range(T):
            for a in range(3):
                v_slice = v_cal[t, a, d0:d0 + valid_len].astype(np.float64)
                coeffs = rng.normal(0.0, poly_scales)
                drift = (B_poly @ coeffs).reshape(valid_len, H, W)
                noise = rng.normal(0.0, 1.0, size=(valid_len, H, W)) * sigma_s[:, None, None]
                raw[s, t, a, :valid_len] = (v_slice + drift + noise).astype(np.float32)

    n_blobs = spec["blob_count"] * S
    jj_grid, hh_grid, ww_grid = np.meshgrid(
        np.arange(L, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    for _ in range(n_blobs):
        s = int(rng.integers(0, S))
        t = int(rng.integers(0, T))
        a = int(rng.integers(0, 3))
        valid_len = min(L, D - s * K)
        cj = rng.uniform(0.5, valid_len - 1.5)
        ch = rng.uniform(2.0, H - 3.0)
        cw = rng.uniform(2.0, W - 3.0)
        rj = rng.uniform(1.4, 2.8)
        rh = rng.uniform(2.0, 4.0)
        rw = rng.uniform(2.0, 4.0)
        amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2) * spec["blob_amp"]
        blob = amp * np.exp(
            -0.5 * (((jj_grid[:valid_len] - cj) / rj) ** 2
                    + ((hh_grid[:valid_len] - ch) / rh) ** 2
                    + ((ww_grid[:valid_len] - cw) / rw) ** 2)
        )
        raw[s, t, a, :valid_len] += blob.astype(np.float32)

    for s in range(S):
        valid_len = min(L, D - s * K)
        if valid_len < L:
            raw[s, :, :, valid_len:] = 0.0

    nav = np.zeros((T, 3, D, H, W), dtype=np.float32)
    valid = np.zeros((T, D, H, W), dtype=np.float32)
    support_M = ct > -900.0
    m_coords = np.argwhere(support_M)

    n_lo, n_hi = spec["nav_per_state"]
    for t in range(T):
        if spec.get("include_valid_zeros", False) and t < 2:
            n_pts = int(rng.integers(n_lo, (n_lo + n_hi) // 2))
        else:
            n_pts = int(rng.integers(n_lo, n_hi + 1))
        n_pts = min(n_pts, len(m_coords))
        chosen = rng.choice(len(m_coords), size=n_pts, replace=False)
        pts = m_coords[chosen]
        dd, hh, ww = pts[:, 0], pts[:, 1], pts[:, 2]
        valid[t, dd, hh, ww] = 1.0

        true_end = disp_cal[t, :, dd, hh, ww].astype(np.float64)
        if true_end.shape[0] == n_pts and true_end.shape[1] == 3:
            true_end = true_end.T
        meas = true_end + rng.normal(0.0, spec["nav_sigma"], size=(3, n_pts))

        n_out = max(1, int(round(spec["nav_outlier_rate"] * n_pts)))
        out_idx = rng.choice(n_pts, size=n_out, replace=False)
        dirs = rng.normal(size=(3, n_out))
        dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
        mags = rng.uniform(0.5, 1.3, size=(1, n_out)) * spec["nav_outlier_amp"]
        meas[:, out_idx] += dirs * mags

        nav[t, :, dd, hh, ww] = meas.T.astype(np.float32)

    if spec.get("include_valid_zeros", False):
        norms = np.linalg.norm(disp_cal[0], axis=0)
        cand = np.argwhere(support_M & (norms < 0.04))
        if len(cand) > 0:
            p = cand[0]
            valid[0, p[0], p[1], p[2]] = 1.0
            nav[0, :, p[0], p[1], p[2]] = 0.0

    lung_coords = np.argwhere(lung > 0.5)
    assert len(lung_coords) >= 75, f"Insufficient lung voxels: {len(lung_coords)}"
    lm_idx = rng.choice(len(lung_coords), size=75, replace=False)
    landmarks = lung_coords[lm_idx]

    scan = {
        "ct": ct,
        "lung": lung,
        "spacing": spacing,
        "code": code,
        "query": query,
        "raw": raw,
        "nav": nav,
        "valid": valid,
    }
    return {
        "regime_idx": regime_idx,
        "regime_name": spec["name"],
        "phantom_idx": phantom_idx,
        "S": S,
        "L": L,
        "K": K,
        "scan": scan,
        "v_true_cal": v_cal,
        "v_true_query": v_qry,
        "disp_true": disp_qry,
        "ct_true": ct_qry,
        "J_true": J_qry,
        "support_mask": support_M,
        "landmarks": landmarks,
        "nonlin_rms": nonlin_rms,
        "duplicate_query_pairs": dup_pairs,
    }


def generate_all_cases(master_seed: int = 20260719) -> list[dict]:
    cases = []
    for r in range(len(REGIME_SPECS)):
        for p in range(2):
            cases.append(generate_phantom(r, p, master_seed=master_seed))
    return cases
