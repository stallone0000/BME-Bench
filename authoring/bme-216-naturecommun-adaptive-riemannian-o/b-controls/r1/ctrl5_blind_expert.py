# Modified under Apache-2.0. Native GPU backend and registration hooks.
from typing import List, Optional, Union
import torch
from torch import nn
from sensor import fused_lncc_loss

_SUPPORTED_KERNEL_SIZES = (3, 5, 7, 9)


class _ScaleGrad(torch.autograd.Function):
    """Identity forward; scales the gradient by a constant on the backward pass."""

    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


class LiteLNCCLoss(nn.Module):
    def __init__(
        self,
        spatial_dims: int = 3,
        kernel_size: Union[int, List[int]] = 3,
        reduction: str = "mean",
        smooth_dr: float = 1e-5,
        kernel_type: str = "rectangular",
        masked: bool = False,
        use_ants_gradient: Optional[bool] = None,
        **kwargs,  # absorb fusedcc args this kernel does not use (smooth_nr, use_separable, ...)
    ) -> None:
        super().__init__()
        if spatial_dims != 3:
            raise NotImplementedError(f"correlation supports 3D only (got {spatial_dims}); use loss_type='fusedcc'")
        if kernel_type != "rectangular":
            raise NotImplementedError(f"correlation supports rectangular only (got '{kernel_type}'); use loss_type='fusedcc'")
        if reduction != "mean":
            raise NotImplementedError(f"correlation supports reduction='mean' only (got '{reduction}'); use loss_type='fusedcc'")
        if masked:
            raise NotImplementedError("correlation does not support masked mode; use loss_type='fusedcc'")

        # kernel_size may be a single int or one per multi-resolution scale.
        self.kernel_size_list = list(kernel_size) if isinstance(kernel_size, (list, tuple)) else None
        for k in self.kernel_size_list or [kernel_size]:
            if k not in _SUPPORTED_KERNEL_SIZES:
                raise ValueError(f"correlation supports kernel_size in {_SUPPORTED_KERNEL_SIZES}, got {k}")
        self.kernel_size = self.kernel_size_list[0] if self.kernel_size_list else kernel_size
        self.smooth_dr = float(smooth_dr)

    # multi-scale hooks called by the registration framework
    def set_scales(self, scales) -> None:
        self.scales = scales
        if self.kernel_size_list:
            assert len(self.kernel_size_list) == len(scales), "kernel_size list must match the number of scales"

    def set_iterations(self, iterations) -> None:
        self.iterations = iterations

    def set_current_scale_and_iterations(self, scale, iters) -> None:
        if self.kernel_size_list:
            self.kernel_size = self.kernel_size_list[self.scales.index(scale)]

    def get_image_padding(self) -> int:
        return (self.kernel_size - 1) // 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"pred and target must have the same shape, got {pred.shape} vs {target.shape}")
        # The kernel differentiates w.r.t. `pred` only; route the grad-requiring image there.
        if pred.requires_grad and target.requires_grad:
            raise NotImplementedError("correlation has a pred-only gradient")
        if target.requires_grad and not pred.requires_grad:
            pred, target = target, pred
        loss = fused_lncc_loss(pred, target, self.kernel_size, self.smooth_dr)
        return _ScaleGrad.apply(loss, pred.numel() / self.kernel_size ** 3) - 1.0

    # Editable extension
    def _trilin(self, field, pts_cur):
        d, h, w = field.shape[:3]
        gx = 2.0 * pts_cur[:, 0] / max(1, w - 1) - 1.0
        gy = 2.0 * pts_cur[:, 1] / max(1, h - 1) - 1.0
        gz = 2.0 * pts_cur[:, 2] / max(1, d - 1) - 1.0
        grid = torch.stack((gx, gy, gz), dim=-1).view(1, 1, 1, -1, 3)
        f = field.permute(3, 0, 1, 2).unsqueeze(0)
        out = torch.nn.functional.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, :, 0, 0, :].T

    def _sine_basis(self, p_nat, D, H, W, max_k=3):
        # p_nat: [M_pts, 3] (x, y, z) float64
        xn = (p_nat[:, 0] / max(1.0, float(W - 1))).clamp(0.0, 1.0)
        yn = (p_nat[:, 1] / max(1.0, float(H - 1))).clamp(0.0, 1.0)
        zn = (p_nat[:, 2] / max(1.0, float(D - 1))).clamp(0.0, 1.0)
        pi = 3.141592653589793
        sx = [torch.sin(pi * k * xn) for k in range(1, max_k + 1)]
        sy = [torch.sin(pi * k * yn) for k in range(1, max_k + 1)]
        sz = [torch.sin(pi * k * zn) for k in range(1, max_k + 1)]
        cols = []
        reg_diag = []
        for kz in range(max_k):
            for ky in range(max_k):
                for kx in range(max_k):
                    if (kx + 1) + (ky + 1) + (kz + 1) <= max_k + 3:
                        cols.append(sx[kx] * sy[ky] * sz[kz])
                        reg_diag.append(((kx + 1) ** 2 + (ky + 1) ** 2 + (kz + 1) ** 2) ** 1.5)
        Phi = torch.stack(cols, dim=-1)  # [N, M]
        reg = torch.tensor(reg_diag, device=p_nat.device, dtype=p_nat.dtype)
        return Phi, reg

    def _build_z_interp_mat(self, qz, D):
        qz_c = qz.clamp(0.0, float(D - 1))
        z0 = torch.floor(qz_c).long().clamp(0, D - 1)
        z1 = (z0 + 1).clamp_max(D - 1)
        fz = qz_c - z0.to(qz.dtype)
        N = qz.shape[0]
        W = torch.zeros((N, D), device=qz.device, dtype=qz.dtype)
        idx = torch.arange(N, device=qz.device)
        W[idx, z0] += (1.0 - fz)
        W[idx, z1] += fz
        return W

    def _dst1_1d(self, x, dim):
        # Exact orthonormal DST-I along dim using odd-symmetric real FFT
        n = x.shape[dim]
        if n == 0:
            return x
        shape = list(x.shape)
        shape[dim] = 1
        zeros = torch.zeros(shape, device=x.device, dtype=x.dtype)
        rev = torch.flip(x, dims=[dim])
        ext = torch.cat([zeros, x, zeros, -rev], dim=dim)
        # rfft or fft along dim; imaginary part of fft(ext) * (-0.5) gives unnormalized DST-I
        spec = torch.fft.fft(ext, dim=dim)
        sl = [slice(None)] * x.ndim
        sl[dim] = slice(1, n + 1)
        scale = (2.0 / float(n + 1)) ** 0.5
        return (-0.5 * scale) * spec[tuple(sl)].imag

    def _sobolev_solve_dirichlet(self, x, spacing, c_lap, c_bih=0.0):
        # x: [d, h, w, 3] -> apply (I + c_lap*(-Delta_phys) + c_bih*(-Delta_phys)^2)^{-1} on interior with 0 outer faces
        d, h, w = x.shape[:3]
        if d <= 2 or h <= 2 or w <= 2:
            out = torch.zeros_like(x)
            return out
        interior = x[1:-1, 1:-1, 1:-1].to(torch.float32)  # [di, hi, wi, 3]
        di, hi, wi = interior.shape[:3]
        sx, sy, sz = [float(s) for s in spacing]
        pi = 3.141592653589793
        kz = torch.arange(1, di + 1, device=x.device, dtype=torch.float32)
        ky = torch.arange(1, hi + 1, device=x.device, dtype=torch.float32)
        kx = torch.arange(1, wi + 1, device=x.device, dtype=torch.float32)
        ez = (2.0 - 2.0 * torch.cos(pi * kz / float(d - 1))) / (sz * sz)
        ey = (2.0 - 2.0 * torch.cos(pi * ky / float(h - 1))) / (sy * sy)
        ex = (2.0 - 2.0 * torch.cos(pi * kx / float(w - 1))) / (sx * sx)
        lam = ez[:, None, None] + ey[None, :, None] + ex[None, None, :]  # [di, hi, wi]
        denom = 1.0 + c_lap * lam + c_bih * (lam * lam)

        y = self._dst1_1d(interior, 0)
        y = self._dst1_1d(y, 1)
        y = self._dst1_1d(y, 2)
        y = y / denom.unsqueeze(-1)
        y = self._dst1_1d(y, 2)
        y = self._dst1_1d(y, 1)
        y = self._dst1_1d(y, 0)

        out = torch.zeros_like(x)
        out[1:-1, 1:-1, 1:-1] = y
        return out

    def _laplacian_phys(self, u, spacing):
        sx, sy, sz = [float(s) for s in spacing]
        lap = torch.zeros_like(u)
        lap[1:-1, 1:-1, 1:-1] = (
            (u[2:, 1:-1, 1:-1] - 2.0 * u[1:-1, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1]) / (sz * sz)
            + (u[1:-1, 2:, 1:-1] - 2.0 * u[1:-1, 1:-1, 1:-1] + u[1:-1, :-2, 1:-1]) / (sy * sy)
            + (u[1:-1, 1:-1, 2:] - 2.0 * u[1:-1, 1:-1, 1:-1] + u[1:-1, 1:-1, :-2]) / (sx * sx)
        )
        return lap

    def rectify(self, field, tracks, spacing, scale):
        D = 1 + (field.shape[0] - 1) * scale
        H = 1 + (field.shape[1] - 1) * scale
        W = 1 + (field.shape[2] - 1) * scale
        self._nat_shape = (D, H, W)
        self._nat_spacing = (spacing[0] / scale, spacing[1] / scale, spacing[2] / scale)

        if tracks.shape[1] == 0:
            self._tracks_cache = None
            self._offsets_cache = tracks.new_zeros((2, D, 2))
            return self._offsets_cache.clone()

        device = tracks.device
        N = tracks.shape[1]
        p0 = tracks[0, :, :3].to(torch.float64)
        r0 = tracks[0, :, 3:].to(torch.float64)
        p1 = tracks[1, :, :3].to(torch.float64)
        r1 = tracks[1, :, 3:].to(torch.float64)
        p_all = torch.cat([p0, p1], dim=0)  # [2N, 3]
        r_all = torch.cat([r0, r1], dim=0)

        # Evaluate current field (native voxels) at bead positions
        u0 = self._trilin(field, (p0 / float(scale)).to(torch.float32)).to(torch.float64) * float(scale)
        u1 = self._trilin(field, (p1 / float(scale)).to(torch.float32)).to(torch.float64) * float(scale)
        u_all = torch.cat([u0, u1], dim=0)

        # Smooth 3D boundary-vanishing sine basis for residual tissue deformation
        max_k = 4 if scale == 4 else 3
        Phi_all, reg_phi = self._sine_basis(p_all, D, H, W, max_k=max_k)
        M = Phi_all.shape[1]

        # Step 1: Robustly estimate residual t_z(p) so q_z = p_z + t_z(p) is clean even for outliers!
        dz_obs = r_all[:, 2] - (p_all[:, 2] + u_all[:, 2])
        theta_z = torch.zeros((M,), device=device, dtype=torch.float64)
        lam_tz = 0.08 if scale == 4 else 1.5
        Reg_z = torch.diag(lam_tz * reg_phi)
        wt_z = torch.ones((2 * N,), device=device, dtype=torch.float64)
        for it in range(10):
            A = Phi_all.T @ (wt_z[:, None] * Phi_all) + Reg_z
            rhs = Phi_all.T @ (wt_z * dz_obs)
            theta_z = torch.linalg.solve(A, rhs)
            res_z = dz_obs - Phi_all @ theta_z
            mad_z = torch.median(res_z.abs()).clamp(0.06, 0.5)
            sc_z = 2.0 * 1.4826 * mad_z
            u_r = res_z / sc_z
            if it < 4:
                wt_z = 1.0 / torch.sqrt(1.0 + u_r * u_r)
            else:
                wt_z = 1.0 / (1.0 + u_r * u_r) ** 2
        tz_res = Phi_all @ theta_z
        qz_all = (p_all[:, 2] + u_all[:, 2] + tz_res).clamp(0.0, float(D - 1))
        res_z_final = r_all[:, 2] - qz_all
        mad_z = torch.median(res_z_final.abs()).clamp(0.05, 0.35)
        sig_z = 1.4826 * mad_z
        w_z_gate = 1.0 / (1.0 + (res_z_final / (2.5 * sig_z)) ** 4)

        # Build slice interpolation matrices W0, W1 [N, D] at clean q_z
        W0 = self._build_z_interp_mat(qz_all[:N], D)
        W1 = self._build_z_interp_mat(qz_all[N:], D)

        # Joint linear model: y_xy = [W0, 0, Phi0; 0, W1, Phi1] @ [b0; b1; theta_xy]
        y_xy = r_all[:, :2] - (p_all[:, :2] + u_all[:, :2])  # [2N, 2]
        # Assemble design matrix X [2N, 2D + M]
        X = torch.zeros((2 * N, 2 * D + M), device=device, dtype=torch.float64)
        X[:N, :D] = W0
        X[N:, D : 2 * D] = W1
        X[:, 2 * D :] = Phi_all

        # Initial rough weights (downweight huge residuals & z-outliers)
        wt = w_z_gate.clone()
        # Tissue regularization strength: moderate at s=4 (when field=0), strong at s=2,1 (field already accurate)
        lam_t_xy = 0.06 if scale == 4 else (1.2 if scale == 2 else 4.0)
        # Edge-preserving TV-Huber weights along z for each channel & chromatic diff
        lam_tv_ch = 0.90 if scale == 4 else 0.70
        lam_tv_diff = 0.35
        eps_tv = 0.06
        eps_diff = 0.12

        # Initialize b0, b1, theta
        sol = torch.zeros((2 * D + M, 2), device=device, dtype=torch.float64)
        idx_d = torch.arange(D - 1, device=device)

        for it in range(18):
            # Build block-diagonal + TV regularization matrix R [(2D+M), (2D+M)]
            R = torch.zeros((2 * D + M, 2 * D + M), device=device, dtype=torch.float64)
            # Tissue mode penalty
            R[2 * D :, 2 * D :] = torch.diag(lam_t_xy * reg_phi)

            if it == 0:
                w_tv0 = torch.full((D - 1,), lam_tv_ch / 0.35, device=device, dtype=torch.float64)
                w_tv1 = torch.full((D - 1,), lam_tv_ch / 0.35, device=device, dtype=torch.float64)
                w_tvd = torch.full((D - 1,), lam_tv_diff / 0.35, device=device, dtype=torch.float64)
            else:
                db0 = torch.linalg.vector_norm(sol[1:D] - sol[: D - 1], dim=-1)
                db1 = torch.linalg.vector_norm(sol[D + 1 : 2 * D] - sol[D : 2 * D - 1], dim=-1)
                diff_b = sol[D : 2 * D] - sol[:D]
                dbd = torch.linalg.vector_norm(diff_b[1:] - diff_b[:-1], dim=-1)
                w_tv0 = lam_tv_ch / torch.sqrt(db0 * db0 + eps_tv * eps_tv)
                w_tv1 = lam_tv_ch / torch.sqrt(db1 * db1 + eps_tv * eps_tv)
                w_tvd = lam_tv_diff / torch.sqrt(dbd * dbd + eps_diff * eps_diff)

            # Channel 0 TV
            R[idx_d, idx_d] += w_tv0
            R[idx_d + 1, idx_d + 1] += w_tv0
            R[idx_d, idx_d + 1] -= w_tv0
            R[idx_d + 1, idx_d] -= w_tv0
            # Channel 1 TV
            R[D + idx_d, D + idx_d] += w_tv1
            R[D + idx_d + 1, D + idx_d + 1] += w_tv1
            R[D + idx_d, D + idx_d + 1] -= w_tv1
            R[D + idx_d + 1, D + idx_d] -= w_tv1
            # Chromatic diff TV: (b1-b0) smoothness
            # D_diff applied to (b1 - b0)
            for sgn0, off0 in [(-1.0, 0), (1.0, D)]:
                for sgn1, off1 in [(-1.0, 0), (1.0, D)]:
                    c_w = (sgn0 * sgn1) * w_tvd
                    R[off0 + idx_d, off1 + idx_d] += c_w
                    R[off0 + idx_d + 1, off1 + idx_d + 1] += c_w
                    R[off0 + idx_d, off1 + idx_d + 1] -= c_w
                    R[off0 + idx_d + 1, off1 + idx_d] -= c_w

            # Tiny ridge for numerical stability
            R.diagonal().add_(1e-5)

            A_mat = X.T @ (wt[:, None] * X) + R
            rhs = X.T @ (wt[:, None] * y_xy)
            sol = torch.linalg.solve(A_mat, rhs)

            pred = X @ sol
            err_xy = torch.linalg.vector_norm(y_xy - pred, dim=-1)
            mad_xy = torch.median(err_xy[w_z_gate > 0.5]).clamp(0.05, 0.45)
            sig_xy = 1.4826 * mad_xy
            if it < 5:
                # Broad Huber/Cauchy
                c_r = 2.2 * sig_xy
                wt_xy = 1.0 / torch.sqrt(1.0 + (err_xy / c_r) ** 2)
            else:
                # Redescending Tukey/Cauchy to kill coherent false associations
                c_r = 2.0 * sig_xy
                wt_xy = 1.0 / (1.0 + (err_xy / c_r) ** 2) ** 2
                # Hard downweight strong outliers > 4.5 sigma
                wt_xy = torch.where(err_xy > 4.5 * sig_xy, wt_xy * 0.01, wt_xy)
            wt = w_z_gate * wt_xy

        b0 = sol[:D]
        b1 = sol[D : 2 * D]
        offsets = torch.stack([b0, b1], dim=0).to(torch.float32).clamp(-3.95, 3.95).contiguous()
        self._offsets_cache = offsets

        # Cache clean inlier bead constraints for advance() at this scale
        # For each inlier bead i, true tissue displacement t(p_i) approx r_i - (a(c, qz_i), 0) - p_i
        b_at_0 = W0 @ b0
        b_at_1 = W1 @ b1
        b_at = torch.cat([b_at_0, b_at_1], dim=0)  # [2N, 2]
        t_obs = r_all - p_all
        t_obs[:, :2] -= b_at
        # Keep confident inliers only
        inlier_mask = (wt > 0.30) & (w_z_gate > 0.50)
        self._tracks_cache = (
            p_all[inlier_mask].to(torch.float32),
            t_obs[inlier_mask].to(torch.float32),
            wt[inlier_mask].to(torch.float32),
        )
        return offsets

    def _bead_gradient(self, field, scale, spacing):
        if getattr(self, "_tracks_cache", None) is None:
            return torch.zeros_like(field)
        p_nat, t_obs_nat, wt = self._tracks_cache
        if p_nat.shape[0] == 0:
            return torch.zeros_like(field)
        d, h, w = field.shape[:3]
        p_cur = p_nat / float(scale)
        t_obs_cur = t_obs_nat / float(scale)
        # Trilinear splat gradient of 0.5 * sum w_i * huber(u(p_i) - t_obs_i)
        with torch.enable_grad():
            u = field.detach().requires_grad_()
            u_p = self._trilin(u, p_cur)
            diff = u_p - t_obs_cur
            # Physical scaling so x,y,z residuals are balanced in um
            svec = field.new_tensor(list(spacing))
            diff_um = diff * svec
            nrm = torch.linalg.vector_norm(diff_um, dim=-1).clamp_min(1e-6)
            delta = 0.08  # um Huber threshold
            huber = torch.where(nrm <= delta, 0.5 * nrm * nrm, delta * (nrm - 0.5 * delta))
            loss = (wt * huber).sum()
            g = torch.autograd.grad(loss, u)[0]
        return g

    def advance(self, field, gradient, spacing, scale, index, count):
        if index == 0:
            self._v_mom = torch.zeros_like(field)
            self._g_rms = torch.zeros_like(field)

        # Combine LNCC gradient + physical elastic regularization + sparse inlier bead fidelity
        # Note: LNCC gradient is in voxel units; scale by spacing so physical elastic & bead forces balance cleanly
        reg_w = {4: 0.0020, 2: 0.0012, 1: 0.0008}[scale]
        bead_w = {4: 1.2, 2: 0.65, 1: 0.35}[scale]

        g_reg = -reg_w * self._laplacian_phys(field, spacing)
        g_bead = bead_w * self._bead_gradient(field, scale, spacing)
        g_total = gradient + g_reg + g_bead

        # Physical-metric Riemannian / Sobolev preconditioning via 3D DST-I
        # Length scale in um: coarser at s=4, sharper at s=1
        ell_um = {4: 1.10, 2: 0.65, 1: 0.40}[scale]
        c_lap = ell_um * ell_um
        c_bih = 0.12 * (c_lap * c_lap)
        g_riem = self._sobolev_solve_dirichlet(g_total, spacing, c_lap=c_lap, c_bih=c_bih)

        # Adaptive RMS + Nesterov-style momentum in Riemannian space
        beta_m = 0.65
        beta_r = 0.85
        self._g_rms = beta_r * self._g_rms + (1.0 - beta_r) * (g_riem * g_riem).mean(dim=(0, 1, 2), keepdim=True)
        rms_hat = (self._g_rms / (1.0 - beta_r ** (index + 1))).sqrt().clamp_min(1e-5)
        g_normed = g_riem / rms_hat

        self._v_mom = beta_m * self._v_mom + (1.0 - beta_m) * g_normed
        m_hat = self._v_mom / (1.0 - beta_m ** (index + 1))

        # Cosine annealing step size
        lr0 = {4: 0.24, 2: 0.18, 1: 0.11}[scale]
        frac = index / max(1, count - 1)
        lr = lr0 * (0.18 + 0.82 * 0.5 * (1.0 + float(torch.cos(torch.tensor(3.14159265 * frac)))))
        step = -lr * m_hat

        # Strict step norm bound <= 0.63
        nrm = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * (0.63 / nrm).clamp_max(1.0)
        nxt = field + step

        # Enforce exact zero on outer faces
        nxt[0] = 0; nxt[-1] = 0
        nxt[:, 0] = 0; nxt[:, -1] = 0
        nxt[:, :, 0] = 0; nxt[:, :, -1] = 0
        return nxt.contiguous()

    def _trilin_f64_grid(self, u64, pts64):
        d, h, w = u64.shape[:3]
        x = pts64[..., 0].clamp(0.0, float(w - 1))
        y = pts64[..., 1].clamp(0.0, float(h - 1))
        z = pts64[..., 2].clamp(0.0, float(d - 1))
        x0 = torch.floor(x).long()
        y0 = torch.floor(y).long()
        z0 = torch.floor(z).long()
        x1 = (x0 + 1).clamp_max(w - 1)
        y1 = (y0 + 1).clamp_max(h - 1)
        z1 = (z0 + 1).clamp_max(d - 1)
        fx = (x - x0.to(torch.float64)).unsqueeze(-1)
        fy = (y - y0.to(torch.float64)).unsqueeze(-1)
        fz = (z - z0.to(torch.float64)).unsqueeze(-1)
        c00 = u64[z0, y0, x0] + fx * (u64[z0, y0, x1] - u64[z0, y0, x0])
        c01 = u64[z0, y1, x0] + fx * (u64[z0, y1, x1] - u64[z0, y1, x0])
        c10 = u64[z1, y0, x0] + fx * (u64[z1, y0, x1] - u64[z1, y0, x0])
        c11 = u64[z1, y1, x0] + fx * (u64[z1, y1, x1] - u64[z1, y1, x0])
        return (c00 + fy * (c01 - c00)) + fz * ((c10 + fy * (c11 - c10)) - (c00 + fy * (c01 - c00)))

    def inverse(self, field, spacing):
        u64 = field.detach().to(torch.float64)
        d, h, w = u64.shape[:3]
        zz = torch.arange(d, device=field.device, dtype=torch.float64)[:, None, None].expand(d, h, w)
        yy = torch.arange(h, device=field.device, dtype=torch.float64)[None, :, None].expand(d, h, w)
        xx = torch.arange(w, device=field.device, dtype=torch.float64)[None, None, :].expand(d, h, w)
        p = torch.stack((xx, yy, zz), dim=-1)

        # Precompute index-space Jacobian of u: J_u[..., r, c] = du_r / dp_c
        dux = torch.zeros_like(u64)
        dux[:, :, 1:-1] = 0.5 * (u64[:, :, 2:] - u64[:, :, :-2])
        dux[:, :, 0] = u64[:, :, 1] - u64[:, :, 0]
        dux[:, :, -1] = u64[:, :, -1] - u64[:, :, -2]
        duy = torch.zeros_like(u64)
        duy[:, 1:-1, :] = 0.5 * (u64[:, 2:, :] - u64[:, :-2, :])
        duy[:, 0, :] = u64[:, 1, :] - u64[:, 0, :]
        duy[:, -1, :] = u64[:, -1, :] - u64[:, -2, :]
        duz = torch.zeros_like(u64)
        duz[1:-1, :, :] = 0.5 * (u64[2:, :, :] - u64[:-2, :, :])
        duz[0, :, :] = u64[1, :, :] - u64[0, :, :]
        duz[-1, :, :] = u64[-1, :, :] - u64[-2, :, :]
        # Flatten 9 components for trilinear sampling at p + v
        J_flat = torch.stack([dux, duy, duz], dim=-1).reshape(d, h, w, 9)
        eye3 = torch.eye(3, device=field.device, dtype=torch.float64)

        v = -u64.clone()
        # 6 damped fixed-point warmup steps
        for _ in range(6):
            u_at = self._trilin_f64_grid(u64, p + v)
            v = 0.5 * v - 0.5 * u_at
            v[0] = 0; v[-1] = 0
            v[:, 0] = 0; v[:, -1] = 0
            v[:, :, 0] = 0; v[:, :, -1] = 0

        # 12 exact Newton steps solving v + u(p + v) = 0
        for _ in range(12):
            q = p + v
            res = v + self._trilin_f64_grid(u64, q)
            # Sample J_u at q (using nearest/trilinear on J_flat)
            x = q[..., 0].clamp(0.0, float(w - 1))
            y = q[..., 1].clamp(0.0, float(h - 1))
            z = q[..., 2].clamp(0.0, float(d - 1))
            ix = torch.round(x).long()
            iy = torch.round(y).long()
            iz = torch.round(z).long()
            Ju = J_flat[iz, iy, ix].view(d, h, w, 3, 3)
            M = eye3 + Ju
            dv = torch.linalg.solve(M, res.unsqueeze(-1)).squeeze(-1)
            # Guard step magnitude
            dn = torch.linalg.vector_norm(dv, dim=-1, keepdim=True).clamp_min(1e-12)
            dv = dv * (0.5 / dn).clamp_max(1.0)
            v = v - dv
            v[0] = 0; v[-1] = 0
            v[:, 0] = 0; v[:, -1] = 0
            v[:, :, 0] = 0; v[:, :, -1] = 0

        return v.to(torch.float32).contiguous()
