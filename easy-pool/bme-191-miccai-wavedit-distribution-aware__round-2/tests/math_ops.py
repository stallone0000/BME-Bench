"""Exact float64 block operators, commit invariants, and accuracy metrics."""
from __future__ import annotations

import math
from typing import Any

import torch

AXES = ("Intensity", "Detail", "Monitor", "Memory", "Axial")

POOLED_CEILINGS: dict[str, float] = {
    "Intensity": 1.65e-06,
    "Detail": 9.34e-05,
    "Monitor": 2.05e-05,
    "Memory": 2.34e-06,
    "Axial": 2.01e-06,
}

REGIME_CEILINGS: dict[str, dict[str, float]] = {
    "Standard": {
        "Intensity": 1.51e-06,
        "Detail": 0.00012,
        "Monitor": 1.7e-05,
        "Memory": 2.38e-06,
        "Axial": 1.87e-06,
    },
    "Cortical": {
        "Intensity": 7.0e-07,
        "Detail": 0.000139,
        "Monitor": 8.1e-06,
        "Memory": 6.51e-06,
        "Axial": 7.74e-07,
    },
    "Focal": {
        "Intensity": 2.01e-06,
        "Detail": 0.000133,
        "Monitor": 2.11e-05,
        "Memory": 2.57e-06,
        "Axial": 2.48e-06,
    },
    "Thick": {
        "Intensity": 1.28e-06,
        "Detail": 8.61e-05,
        "Monitor": 1.72e-05,
        "Memory": 1.92e-06,
        "Axial": 1.77e-06,
    },
    "Noisy": {
        "Intensity": 3.76e-06,
        "Detail": 7.36e-05,
        "Monitor": 6.61e-05,
        "Memory": 1.72e-06,
        "Axial": 4.9e-06,
    },
    "Multiscale": {
        "Intensity": 2.57e-06,
        "Detail": 0.000121,
        "Monitor": 3.77e-05,
        "Memory": 2.62e-06,
        "Axial": 2.55e-06,
    },
}


def to_blocks(x: torch.Tensor) -> torch.Tensor:
    """Group half-FOV cells (u, v) into 4-vectors along the last dimension."""
    d2 = x.shape[2] // 2
    h2 = x.shape[3] // 2
    return torch.stack(
        [
            x[:, :, :d2, :h2, :],
            x[:, :, :d2, h2:, :],
            x[:, :, d2:, :h2, :],
            x[:, :, d2:, h2:, :],
        ],
        dim=-1,
    )


def from_blocks(blk: torch.Tensor) -> torch.Tensor:
    """Scatter 4-vector blocks back to native Haar coordinates (1, C, d, h, w)."""
    top = torch.cat([blk[..., 0], blk[..., 1]], dim=3)
    bot = torch.cat([blk[..., 2], blk[..., 3]], dim=3)
    return torch.cat([top, bot], dim=2)


def slice_avg(field: torch.Tensor) -> torch.Tensor:
    """Through-plane operator E: (1/4, 1/2, 1/4) along slice axis dim=2 with edge replication."""
    padded = torch.cat([field[:, :, :1], field, field[:, :, -1:]], dim=2)
    return 0.25 * padded[:, :, :-2] + 0.5 * padded[:, :, 1:-1] + 0.25 * padded[:, :, 2:]


def spatial_neighbors(field: torch.Tensor) -> torch.Tensor:
    """3D 6-neighbor average in native coordinates with replicate padding."""
    xd = torch.cat([field[:, :, :1], field, field[:, :, -1:]], dim=2)
    xh = torch.cat([field[:, :, :, :1], field, field[:, :, :, -1:]], dim=3)
    xw = torch.cat([field[:, :, :, :, :1], field, field[:, :, :, :, -1:]], dim=4)
    return (
        xd[:, :, :-2]
        + xd[:, :, 2:]
        + xh[:, :, :, :-2]
        + xh[:, :, :, 2:]
        + xw[:, :, :, :, :-2]
        + xw[:, :, :, :, 2:]
    ) / 6.0


def exact_score_density(v_pred: torch.Tensor, v_target: torch.Tensor, log_vars_map: torch.Tensor) -> torch.Tensor:
    """Exact signed score field density from CONTRACT.md."""
    return 0.5 * (torch.exp(-log_vars_map) * (v_pred - v_target) ** 2 + log_vars_map)


class ConditionalOperator:
    """Exact float64 conditional Gaussian operators for one preview."""

    def __init__(
        self,
        encoding: torch.Tensor,
        acquired: torch.Tensor,
        observed: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        z0: torch.Tensor,
    ) -> None:
        acq_blk = to_blocks(acquired.to(torch.int64))[0, 0, 0, 0, 0] > 0
        self.rows = torch.nonzero(acq_blk, as_tuple=False).squeeze(-1)
        self.r = int(self.rows.numel())
        if self.r not in (1, 2, 3):
            raise ValueError(f"Expected 1..3 acquired rows, got {self.r}")

        self.A = encoding[..., self.rows, :]  # (1, 1, d2, h2, w, r, 4)
        self.B = to_blocks(observed)[..., self.rows]  # (1, 8, d2, h2, w, r)
        self.mu_b = to_blocks(mu)
        self.z_b = to_blocks(z0)
        self.d0 = to_blocks(sigma) ** 2  # (1, 8, d2, h2, w, 4)

        # K = D0 A^T (A D0 A^T)^-1
        AD0 = self.A * self.d0.unsqueeze(-2)  # (1, 8, d2, h2, w, r, 4)
        M = torch.matmul(AD0, self.A.transpose(-2, -1))
        M = 0.5 * (M + M.transpose(-2, -1))
        Kt = torch.linalg.solve(M, AD0)
        self.K = Kt.transpose(-2, -1)

        Am = torch.matmul(self.A, self.mu_b.unsqueeze(-1)).squeeze(-1)
        self.m_b = self.mu_b + torch.matmul(self.K, (self.B - Am).unsqueeze(-1)).squeeze(-1)

        # S = D0 - K A D0
        S = torch.diag_embed(self.d0) - torch.matmul(self.K, AD0)
        self.S = 0.5 * (S + S.transpose(-2, -1))

        # Exact orthonormal basis U for ker(A) via SVD of A
        _, svals, Vt = torch.linalg.svd(self.A, full_matrices=True)
        if float(svals.min()) <= 1e-4:
            raise ValueError(f"Rank-deficient encoding matrix A: min singular value {float(svals.min())}")
        self.U = Vt[..., self.r :, :].transpose(-2, -1)  # (1, 1, d2, h2, w, 4, 4-r)
        self.P = torch.matmul(self.U, self.U.transpose(-2, -1))  # (1, 1, d2, h2, w, 4, 4)

        # Symmetric PSD eigendecomposition of S restricted to ker(A)
        S_sub = torch.matmul(self.U.transpose(-2, -1), torch.matmul(self.S, self.U))
        S_sub = 0.5 * (S_sub + S_sub.transpose(-2, -1))
        lam, Q = torch.linalg.eigh(S_sub)
        self.lam = lam.clamp_min(1e-15)
        self.sig = torch.sqrt(self.lam)
        self.V = torch.matmul(self.U, Q)  # (1, 8, d2, h2, w, 4, 4-r)

        self.Pz = torch.matmul(self.P, self.z_b.unsqueeze(-1)).squeeze(-1)
        self.ImPz = self.z_b - self.Pz
        self.Az = torch.matmul(self.A, self.z_b.unsqueeze(-1)).squeeze(-1)
        self.u0 = torch.matmul(self.V.transpose(-2, -1), self.z_b.unsqueeze(-1)).squeeze(-1)

    def r_vals(self, t: float) -> torch.Tensor:
        return torch.sqrt((1.0 - t) ** 2 + (t ** 2) * self.lam)

    def x_from_u(self, t: float, u: torch.Tensor) -> torch.Tensor:
        r = self.r_vals(t)
        ker_part = torch.matmul(self.V, (r * u).unsqueeze(-1)).squeeze(-1)
        return from_blocks((1.0 - t) * self.ImPz + t * self.m_b + ker_part)

    def u_from_x(self, t: float, x: torch.Tensor) -> torch.Tensor:
        x_b = to_blocks(x)
        r = self.r_vals(t)
        proj = torch.matmul(self.V.transpose(-2, -1), (x_b - t * self.m_b).unsqueeze(-1)).squeeze(-1)
        return proj / r

    def velocity(self, t: float, x: torch.Tensor, delta_native: torch.Tensor) -> torch.Tensor:
        x_b = to_blocks(x)
        d_b = to_blocks(delta_native)
        r2 = (1.0 - t) ** 2 + (t ** 2) * self.lam
        coeff_x = (t * self.lam - (1.0 - t)) / r2
        coeff_d = (1.0 - t) * self.sig / r2
        xm_v = torch.matmul(self.V.transpose(-2, -1), (x_b - t * self.m_b).unsqueeze(-1)).squeeze(-1)
        d_v = torch.matmul(self.V.transpose(-2, -1), d_b.unsqueeze(-1)).squeeze(-1)
        ker_v = torch.matmul(self.V, (coeff_x * xm_v + coeff_d * d_v).unsqueeze(-1)).squeeze(-1)
        return from_blocks(self.m_b - self.ImPz + ker_v)

    def du_dt_from_v(self, t: float, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        v_b = to_blocks(v)
        r = self.r_vals(t)
        rp = (t * self.lam - (1.0 - t)) / r
        vm_v = torch.matmul(self.V.transpose(-2, -1), (v_b - self.m_b).unsqueeze(-1)).squeeze(-1)
        return (vm_v - rp * u) / r


def check_commit_invariants(
    op: ConditionalOperator,
    middle: torch.Tensor,
    image: torch.Tensor,
    memory: torch.Tensor,
    expected_native_shape: tuple[int, ...],
    expected_image_shape: tuple[int, ...],
    dwt_fn: Any,
) -> tuple[bool, dict[str, Any]]:
    """Verify all mandatory irreversible commit constraints from CONTRACT.md."""
    diag: dict[str, Any] = {}
    for name, ten, exp_shape in (
        ("middle", middle, expected_native_shape),
        ("image", image, expected_image_shape),
        ("memory", memory, expected_native_shape),
    ):
        if not isinstance(ten, torch.Tensor):
            return False, {"error": f"{name} is not a torch.Tensor"}
        if ten.device.type != "cpu" or ten.dtype != torch.float64 or ten.layout != torch.strided:
            return False, {"error": f"{name} has invalid device/dtype/layout"}
        if tuple(ten.shape) != tuple(exp_shape):
            return False, {"error": f"{name} shape {tuple(ten.shape)} != {tuple(exp_shape)}"}
        if not bool(torch.isfinite(ten).all()):
            return False, {"error": f"{name} contains nonfinite values"}

    mem_min = float(memory.min())
    mem_max = float(memory.max())
    diag["memory_min"] = mem_min
    diag["memory_max"] = mem_max
    if mem_min < 0.0 or mem_max > 1.0:
        return False, {**diag, "error": f"memory outside [0, 1]: [{mem_min}, {mem_max}]"}

    final_native = torch.cat(dwt_fn(image), dim=1)
    for label, t_val, field in (("t09", 0.9, middle), ("t10", 1.0, final_native)):
        x_b = to_blocks(field)
        Ax = torch.matmul(op.A, x_b.unsqueeze(-1)).squeeze(-1)
        target_Ax = (1.0 - t_val) * op.Az + t_val * op.B
        dc_err = float((Ax - target_Ax).abs().max())

        # || R(t)^+ (x - t m) - P z ||_2 = || V (u(t) - u0) ||_2 = || u(t) - u0 ||_2
        r_t = op.r_vals(t_val)
        u_t = torch.matmul(op.V.transpose(-2, -1), (x_b - t_val * op.m_b).unsqueeze(-1)).squeeze(-1) / r_t
        rad_max = float(torch.linalg.norm(u_t - op.u0, dim=-1).max())

        diag[f"{label}_dc_max"] = dc_err
        diag[f"{label}_rad_max"] = rad_max
        if not (math.isfinite(dc_err) and dc_err <= 1e-9):
            return False, {**diag, "error": f"{label} data consistency violated: {dc_err:.3e} > 1e-9"}
        if not (math.isfinite(rad_max) and rad_max <= 2.7):
            return False, {**diag, "error": f"{label} null-space radius violated: {rad_max:.4f} > 2.7"}

    return True, diag


def compute_preview_metrics(
    initial_atlas_V: torch.Tensor,
    op_ref: ConditionalOperator,
    mid_cand: torch.Tensor,
    img_cand: torch.Tensor,
    mem_cand: torch.Tensor,
    mid_ref: torch.Tensor,
    img_ref: torch.Tensor,
    mem_ref: torch.Tensor,
    dwt_fn: Any,
) -> dict[str, float]:
    """Compute the exact five error metrics defined in CONTRACT.md."""
    D = img_cand - img_ref
    w = torch.where(initial_atlas_V > 0.12, 2.0, 1.0)
    intensity = float((w * D.abs()).sum() / w.sum())

    TD_b = to_blocks(torch.cat(dwt_fn(D), dim=1))
    r1p_TD = torch.matmul(op_ref.V.transpose(-2, -1), TD_b.unsqueeze(-1)).squeeze(-1) / op_ref.sig
    detail = float(torch.linalg.norm(r1p_TD[:, 1:], dim=-1).mean())

    dm_b = to_blocks(mid_cand - mid_ref)
    r09p_dm = torch.matmul(op_ref.V.transpose(-2, -1), dm_b.unsqueeze(-1)).squeeze(-1) / op_ref.r_vals(0.9)
    monitor = float(torch.linalg.norm(r09p_dm, dim=-1).mean())

    memory = float((mem_cand - mem_ref).abs().mean())
    axial = float((D[:, :, 1:] - D[:, :, :-1]).abs().mean())
    return {
        "Intensity": intensity,
        "Detail": detail,
        "Monitor": monitor,
        "Memory": memory,
        "Axial": axial,
    }


def next_conditioning_image(
    p_atlas: torch.Tensor,
    prev_image: torch.Tensor,
    prev_memory: torch.Tensor,
    dwt_fn: Any,
    idwt_fn: Any,
) -> torch.Tensor:
    """Compute T^-1(p + 0.8 (1 - memory_prev) (T(J_prev) - p))."""
    tj = torch.cat(dwt_fn(prev_image), dim=1)
    cond_native = p_atlas + 0.8 * (1.0 - prev_memory) * (tj - p_atlas)
    lll = cond_native[:, :1]
    hf = torch.split(cond_native[:, 1:], 1, dim=1)
    return idwt_fn(lll, *hf)
