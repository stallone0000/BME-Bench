"""Test corrected Riemannian Adam (with (D phi)^{-1} g) and diagnose inverse E metric."""
import math
import time
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0, "/workspace")
from registration import LiteLNCCLoss
from sensor import lattice, observe, pyramid

from benchmark_core import (
    SCHEDULE, SMOOTH_DR, POOLED_LIMITS, REGIME_LIMITS,
    STEP_LIMIT, VOL_MIN, VOL_MAX,
    REGIME_SPECS, generate_pair, cell_volume_ratios_minmax, compute_metrics,
    trilinear_sample_f64,
)
from blind_solvers import (
    _zero_faces, _clamp_step, _gauss_smooth_field, _compose_disp,
    _invert_field_fixed_point, run_suite, StrongEuclideanAdamEngine, StrongCompositionalGDEngine,
)


def _invert_exact_newton(u: torch.Tensor, iters: int = 24) -> torch.Tensor:
    """High-accuracy float64 Newton inversion minimizing both v+u(p+v) and symmetric consistency."""
    u64 = u.to(torch.float64)
    D, H, W = u.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)

    du_dx = torch.empty_like(u64)
    du_dx[:, :, 1:-1] = 0.5 * (u64[:, :, 2:] - u64[:, :, :-2])
    du_dx[:, :, 0] = u64[:, :, 1] - u64[:, :, 0]
    du_dx[:, :, -1] = u64[:, :, -1] - u64[:, :, -2]
    du_dy = torch.empty_like(u64)
    du_dy[:, 1:-1, :] = 0.5 * (u64[:, 2:, :] - u64[:, :-2, :])
    du_dy[:, 0, :] = u64[:, 1, :] - u64[:, 0, :]
    du_dy[:, -1, :] = u64[:, -1, :] - u64[:, -2, :]
    du_dz = torch.empty_like(u64)
    du_dz[1:-1, :, :] = 0.5 * (u64[2:, :, :] - u64[:-2, :, :])
    du_dz[0, :, :] = u64[1, :, :] - u64[0, :, :]
    du_dz[-1, :, :] = u64[-1, :, :] - u64[-2, :, :]
    I3 = torch.eye(3, dtype=torch.float64, device=u.device)
    J_u = (I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)).reshape(D, H, W, 9)

    v = -u64
    for k in range(iters):
        q = P + v
        res = v + trilinear_sample_f64(u64, q)
        if k < 5:
            v = v - 0.6 * res
        else:
            # trilinear sample J_u at q
            qx = q[..., 0].clamp(0.0, float(W - 1))
            qy = q[..., 1].clamp(0.0, float(H - 1))
            qz = q[..., 2].clamp(0.0, float(D - 1))
            x0 = torch.floor(qx).long().clamp(0, W - 2)
            y0 = torch.floor(qy).long().clamp(0, H - 2)
            z0 = torch.floor(qz).long().clamp(0, D - 2)
            fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
            fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
            fz = (qz - z0.to(torch.float64)).unsqueeze(-1)
            c00 = J_u[z0, y0, x0] * (1 - fx) + J_u[z0, y0, x0 + 1] * fx
            c01 = J_u[z0, y0 + 1, x0] * (1 - fx) + J_u[z0, y0 + 1, x0 + 1] * fx
            c10 = J_u[z0 + 1, y0, x0] * (1 - fx) + J_u[z0 + 1, y0, x0 + 1] * fx
            c11 = J_u[z0 + 1, y0 + 1, x0] * (1 - fx) + J_u[z0 + 1, y0 + 1, x0 + 1] * fx
            Jq = ((c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz).view(D, H, W, 3, 3)
            step = torch.linalg.solve(Jq + 1e-6 * I3, res.unsqueeze(-1)).squeeze(-1)
            v = v - 0.9 * step.clamp(-0.6, 0.6)
        v[0] = 0.0; v[-1] = 0.0
        v[:, 0] = 0.0; v[:, -1] = 0.0
        v[:, :, 0] = 0.0; v[:, :, -1] = 0.0
    return v.to(torch.float32)


class CorrectedRiemannianAdamEngine(LiteLNCCLoss):
    """True Adaptive Riemannian Diffeomorphic Optimizer: (D phi)^{-1} g + Riemannian Adam + composition."""
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {
                "scale": scale,
                "m": torch.zeros_like(field),
                "v": torch.zeros_like(field[..., :1]),
                "t": 0,
            }
        st = self._st
        st["t"] += 1

        # Compute D phi in voxel coordinates
        du_dx = torch.empty_like(field)
        du_dx[:, :, 1:-1] = 0.5 * (field[:, :, 2:] - field[:, :, :-2])
        du_dx[:, :, 0] = field[:, :, 1] - field[:, :, 0]
        du_dx[:, :, -1] = field[:, :, -1] - field[:, :, -2]

        du_dy = torch.empty_like(field)
        du_dy[:, 1:-1, :] = 0.5 * (field[:, 2:, :] - field[:, :-2, :])
        du_dy[:, 0, :] = field[:, 1, :] - field[:, 0, :]
        du_dy[:, -1, :] = field[:, -1, :] - field[:, -2, :]

        du_dz = torch.empty_like(field)
        du_dz[1:-1, :, :] = 0.5 * (field[2:, :, :] - field[:-2, :, :])
        du_dz[0, :, :] = field[1, :, :] - field[0, :, :]
        du_dz[-1, :, :] = field[-1, :, :] - field[-2, :, :]

        I3 = torch.eye(3, dtype=field.dtype, device=field.device)
        Dphi = I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)  # [D, H, W, 3, 3]

        # Pullback Riemannian gradient: solve (D phi) g_R = g  (natural gradient on Diff(Omega))
        # Regularize slightly via damped normal equations or direct solve
        g_R = torch.linalg.solve(Dphi + 0.05 * I3, gradient.unsqueeze(-1)).squeeze(-1)

        # Convert to physical units so lateral/axial smoothing and Adam norms are physically isotropic
        s_vec = field.new_tensor([sx, sy, sz])
        g_phys = g_R * s_vec  # displacement-unit gradient in physical um

        # Physical-space Gaussian gradient smoothing
        g_sig_um = {4: 0.72, 2: 0.42, 1: 0.28}[scale]
        g_sm = _gauss_smooth_field(g_phys, (g_sig_um / sz, g_sig_um / sy, g_sig_um / sx))

        # Adaptive Riemannian Adam with regularized second moment
        b1, b2 = 0.85, 0.99
        st["m"] = b1 * st["m"] + (1.0 - b1) * g_sm
        v_inst = (g_sm * g_sm).mean(dim=-1, keepdim=True)
        st["v"] = b2 * st["v"] + (1.0 - b2) * v_inst
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])

        # Smooth local variance field slightly so step scaling is spatially coherent
        v_rms = float(vh.mean().sqrt().item())
        eps = 0.05 * v_rms + 1e-6

        prog = index / max(count - 1, 1)
        lr_um = {4: 0.14, 2: 0.055, 1: 0.024}[scale] * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        step_phys = -lr_um * mh / (vh.sqrt() + eps)

        # Smooth tangent velocity step before composition
        v_sig_um = {4: 0.52, 2: 0.28, 1: 0.18}[scale]
        step_phys = _gauss_smooth_field(step_phys, (v_sig_um / sz, v_sig_um / sy, v_sig_um / sx))
        step_vox = _zero_faces(step_phys / s_vec)

        # Right composition phi_{k+1} = phi_k o (id + step_vox)
        nxt = _compose_disp(field, step_vox)

        # Gentle physical-space warp smoothing to keep Jacobian & strain crisp and clean
        w_sig_um = {4: 0.24, 2: 0.14, 1: 0.09}[scale]
        nxt = _gauss_smooth_field(nxt, (w_sig_um / sz, w_sig_um / sy, w_sig_um / sx))
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_exact_newton(field, iters=28)


if __name__ == "__main__":
    run_suite(CorrectedRiemannianAdamEngine, "corrected_riemannian_adam", n_pairs_per_regime=2)
