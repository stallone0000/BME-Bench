"""Blind independent calibration of 12 microscopy regimes across reference and wrong-control solvers."""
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
    FACE_LIMIT, STEP_LIMIT, VOL_MIN, VOL_MAX,
    REGIME_SPECS, generate_pair, cell_volume_ratios_minmax, compute_metrics,
)


def _zero_faces(u: torch.Tensor) -> torch.Tensor:
    u = u.clone()
    u[0, :, :, :] = 0.0
    u[-1, :, :, :] = 0.0
    u[:, 0, :, :] = 0.0
    u[:, -1, :, :] = 0.0
    u[:, :, 0, :] = 0.0
    u[:, :, -1, :] = 0.0
    return u


def _clamp_step(old_u: torch.Tensor, new_u: torch.Tensor, max_step: float = 0.64) -> torch.Tensor:
    delta = new_u - old_u
    nrm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    scale = torch.clamp(max_step / nrm.clamp_min(1e-8), max=1.0)
    return _zero_faces(old_u + delta * scale)


def _gauss_smooth_field(u: torch.Tensor, sigmas_zyx) -> torch.Tensor:
    """Separable 3D Gaussian smooth of [D, H, W, 3] field."""
    x = u.permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, D, H, W]
    for axis, sig in enumerate(sigmas_zyx):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=u.device, dtype=u.dtype)
        k = torch.exp(-0.5 * (k / sig) ** 2)
        k = k / k.sum()
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[4 - 2 * axis:6 - 2 * axis] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape).expand(3, 1, -1, -1, -1), groups=3)
    return x[0].permute(1, 2, 3, 0)


def _sample_field(field: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """Evaluate field(p + disp[p]) using trilinear align_corners=True, border padding."""
    D, H, W = field.shape[:3]
    base = lattice(field)
    scale_t = field.new_tensor([2.0 / (W - 1), 2.0 / (H - 1), 2.0 / (D - 1)])
    grid = (base + disp * scale_t).clamp(-1.0, 1.0)
    src = field.permute(3, 0, 1, 2).unsqueeze(0)
    out = F.grid_sample(src, grid.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    return out[0].permute(1, 2, 3, 0)


def _compose_disp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute displacement of phi_a o phi_b: p -> p + b[p] + a(p + b[p])."""
    return b + _sample_field(a, b)


def _invert_field_fixed_point(u: torch.Tensor, iters: int = 30) -> torch.Tensor:
    """Accurate iterative inversion v_{k+1} = -u(p + v_k) with relaxation and Newton polish."""
    u64 = u.to(torch.float64)
    D, H, W = u.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)

    def sample64(b, q):
        qx = q[..., 0].clamp(0.0, float(W - 1))
        qy = q[..., 1].clamp(0.0, float(H - 1))
        qz = q[..., 2].clamp(0.0, float(D - 1))
        x0 = torch.floor(qx).long().clamp(0, W - 2)
        y0 = torch.floor(qy).long().clamp(0, H - 2)
        z0 = torch.floor(qz).long().clamp(0, D - 2)
        fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
        fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
        fz = (qz - z0.to(torch.float64)).unsqueeze(-1)
        c00 = b[z0, y0, x0] * (1 - fx) + b[z0, y0, x0 + 1] * fx
        c01 = b[z0, y0 + 1, x0] * (1 - fx) + b[z0, y0 + 1, x0 + 1] * fx
        c10 = b[z0 + 1, y0, x0] * (1 - fx) + b[z0 + 1, y0, x0 + 1] * fx
        c11 = b[z0 + 1, y0 + 1, x0] * (1 - fx) + b[z0 + 1, y0 + 1, x0 + 1] * fx
        return (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz

    # Compute local Jacobian of u for Newton updates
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
    J_u = I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)  # [D,H,W,3,3]

    v = -u64
    for k in range(iters):
        q = P + v
        res = v + sample64(u64, q)  # want res = 0
        if k < 8:
            v = v - 0.65 * res
        else:
            # Sample J_u at q via nearest/trilinear approx
            J_flat = J_u.reshape(D, H, W, 9)
            # trilinear sample J_flat
            qx = q[..., 0].clamp(0.0, float(W - 1))
            qy = q[..., 1].clamp(0.0, float(H - 1))
            qz = q[..., 2].clamp(0.0, float(D - 1))
            x0 = torch.floor(qx).long().clamp(0, W - 2)
            y0 = torch.floor(qy).long().clamp(0, H - 2)
            z0 = torch.floor(qz).long().clamp(0, D - 2)
            fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
            fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
            fz = (qz - z0.to(torch.float64)).unsqueeze(-1)
            c00 = J_flat[z0, y0, x0] * (1 - fx) + J_flat[z0, y0, x0 + 1] * fx
            c01 = J_flat[z0, y0 + 1, x0] * (1 - fx) + J_flat[z0, y0 + 1, x0 + 1] * fx
            c10 = J_flat[z0 + 1, y0, x0] * (1 - fx) + J_flat[z0 + 1, y0, x0 + 1] * fx
            c11 = J_flat[z0 + 1, y0 + 1, x0] * (1 - fx) + J_flat[z0 + 1, y0 + 1, x0 + 1] * fx
            Jq = ((c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz).view(D, H, W, 3, 3)
            # Damped Newton solve: Jq * dv = -res
            step = torch.linalg.solve(Jq + 1e-4 * I3, res.unsqueeze(-1)).squeeze(-1)
            v = v - 0.85 * step.clamp(-0.5, 0.5)
        v[0] = 0.0; v[-1] = 0.0
        v[:, 0] = 0.0; v[:, -1] = 0.0
        v[:, :, 0] = 0.0; v[:, :, -1] = 0.0
    return v.to(torch.float32)


class NopEngine(LiteLNCCLoss):
    pass


class NaiveGDEngine(LiteLNCCLoss):
    """Control: fixed-step Euclidean smoothed GD + naive -field inverse."""
    def advance(self, field, gradient, spacing, scale, index, count):
        g = _gauss_smooth_field(gradient, (1.0, 1.0, 1.0))
        lr = {4: 0.25, 2: 0.15, 1: 0.08}[scale]
        nxt = field - lr * g
        nxt = _gauss_smooth_field(nxt, (0.6, 0.6, 0.6))
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _zero_faces(-field)


class StrongEuclideanAdamEngine(LiteLNCCLoss):
    """Strong-competent classical baseline: isotropic voxel-space additive Adam + accurate inverse."""
    def advance(self, field, gradient, spacing, scale, index, count):
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {
                "scale": scale,
                "m": torch.zeros_like(field),
                "v": torch.zeros_like(field),
                "t": 0,
            }
        st = self._st
        st["t"] += 1
        g = _gauss_smooth_field(gradient, (1.0, 1.0, 1.0))
        b1, b2 = 0.9, 0.999
        st["m"] = b1 * st["m"] + (1.0 - b1) * g
        st["v"] = b2 * st["v"] + (1.0 - b2) * (g * g)
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])
        lr = {4: 0.08, 2: 0.06, 1: 0.04}[scale] * (0.5 + 0.5 * math.cos(math.pi * index / max(count, 1)))
        step = -lr * mh / (vh.sqrt() + 1e-4)
        nxt = field + step
        nxt = _gauss_smooth_field(nxt, (0.55, 0.55, 0.55))
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_field_fixed_point(field)


class StrongCompositionalGDEngine(LiteLNCCLoss):
    """Strong-competent classical baseline: spacing-aware compositional Demons/GD (no adaptive Riemannian Adam)."""
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        sig_phys = 0.35 * scale
        sig_g = (sig_phys / sz, sig_phys / sy, sig_phys / sx)
        g = _gauss_smooth_field(gradient, sig_g)
        # Global RMS normalization only (non-adaptive spatially)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        lr = {4: 0.14, 2: 0.10, 1: 0.06}[scale] * (0.4 + 0.6 * (1.0 - index / max(count, 1)))
        upd = -lr * (g / g_rms)
        nxt = _compose_disp(field, upd)
        sig_w = (0.16 * scale / sz, 0.16 * scale / sy, 0.16 * scale / sx)
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_field_fixed_point(field)


class BlindRiemannianAdamEngine(LiteLNCCLoss):
    """Blind independent adaptive Riemannian diffeomorphic optimizer (pullback gradient + physical Adam + compose)."""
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

        # Compute pullback Riemannian gradient: g_R = (D phi)^T g for right composition phi o (id + v)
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

        gx_r = gradient[..., 0] + (du_dx * gradient).sum(dim=-1)
        gy_r = gradient[..., 1] + (du_dy * gradient).sum(dim=-1)
        gz_r = gradient[..., 2] + (du_dz * gradient).sum(dim=-1)
        g_riem = torch.stack([gx_r, gy_r, gz_r], dim=-1)

        # Physical-coordinate gradient
        s_vec = field.new_tensor([sx, sy, sz])
        g_phys = g_riem / s_vec

        # Smooth Riemannian gradient in physical units (isotropic in um)
        g_sig_um = {4: 0.65, 2: 0.42, 1: 0.30}[scale]
        g_sm = _gauss_smooth_field(g_phys, (g_sig_um / sz, g_sig_um / sy, g_sig_um / sx))

        # Per-voxel adaptive Riemannian Adam with gentle floor to avoid amplifying pure noise
        b1, b2 = 0.85, 0.99
        st["m"] = b1 * st["m"] + (1.0 - b1) * g_sm
        v_inst = (g_sm * g_sm).mean(dim=-1, keepdim=True)
        st["v"] = b2 * st["v"] + (1.0 - b2) * v_inst
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])

        # Damped adaptive denominator (regularized by small fraction of global RMS)
        v_floor = 0.08 * float(vh.mean().sqrt().item()) + 1e-5
        prog = index / max(count - 1, 1)
        lr_um = {4: 0.22, 2: 0.095, 1: 0.040}[scale] * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        step_phys = -lr_um * mh / (vh.sqrt() + v_floor)
        # Smooth the tangent velocity step itself before composition so update is diffeomorphic!
        v_sig_um = {4: 0.50, 2: 0.32, 1: 0.22}[scale]
        step_phys = _gauss_smooth_field(step_phys, (v_sig_um / sz, v_sig_um / sy, v_sig_um / sx))
        step_vox = _zero_faces(step_phys / s_vec)

        # Compositional update phi_{k+1} = phi_k o (id + step_vox)
        nxt = _compose_disp(field, step_vox)

        # Gentle physical-space warp smoothing
        w_sig_um = {4: 0.22, 2: 0.14, 1: 0.10}[scale]
        nxt = _gauss_smooth_field(nxt, (w_sig_um / sz, w_sig_um / sy, w_sig_um / sx))
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_field_fixed_point(field, iters=32)


def run_suite(engine_cls, label: str, n_pairs_per_regime: int = 4):
    device = torch.device("cuda:0")
    t0 = time.perf_counter()
    regime_means = []
    hard_fails = 0
    det_min_all = 999.0
    det_max_all = -999.0

    for r_idx, spec in enumerate(REGIME_SPECS):
        r_metrics = {k: [] for k in ("A", "B", "C", "D", "E")}
        for p_idx in range(n_pairs_per_regime):
            seed = 216000 + r_idx * 100 + p_idx
            pair, t_true, spacing = generate_pair(spec, p_idx, seed, device)
            engine = engine_cls(kernel_size=[3, 5, 5], smooth_dr=SMOOTH_DR)
            engine.set_scales([4, 2, 1])
            engine.set_iterations([24, 28, 36])

            u = None
            for scale, count, ksize in SCHEDULE:
                engine.set_current_scale_and_iterations(scale, count)
                sub_pair = pyramid(pair, scale)
                Ds, Hs, Ws = sub_pair.shape[2:]
                sp_s = (spacing[0] * scale, spacing[1] * scale, spacing[2] * scale)
                if u is None:
                    u = torch.zeros((Ds, Hs, Ws, 3), dtype=torch.float32, device=device)
                else:
                    u = F.interpolate(
                        u.permute(3, 0, 1, 2).unsqueeze(0),
                        size=(Ds, Hs, Ws),
                        mode="trilinear",
                        align_corners=True,
                    )[0].permute(1, 2, 3, 0).contiguous() * 2.0
                base = lattice(u)
                for it in range(count):
                    g = observe(engine, sub_pair, u, base)
                    with torch.no_grad():
                        nxt = engine.advance(u, g, sp_s, scale, it, count).detach()
                    step_max = float(torch.linalg.vector_norm(nxt - u, dim=-1).max().item())
                    if step_max > STEP_LIMIT or not torch.isfinite(nxt).all():
                        hard_fails += 1
                    u = nxt

            with torch.no_grad():
                v = engine.inverse(u, spacing).detach()

            mn_u, mx_u = cell_volume_ratios_minmax(u)
            mn_v, mx_v = cell_volume_ratios_minmax(v)
            det_min_all = min(det_min_all, mn_u, mn_v)
            det_max_all = max(det_max_all, mx_u, mx_v)
            if mn_u < VOL_MIN or mx_u > VOL_MAX or mn_v < VOL_MIN or mx_v > VOL_MAX:
                hard_fails += 1

            m = compute_metrics(u, v, t_true, spacing)
            for k in r_metrics:
                r_metrics[k].append(m[k])

        rm = {k: sum(vals) / len(vals) for k, vals in r_metrics.items()}
        regime_means.append((spec.name, rm))

    pooled = {k: sum(rm[k] for _, rm in regime_means) / len(regime_means) for k in ("A", "B", "C", "D", "E")}
    dt = time.perf_counter() - t0

    print(f"\n=== {label} (elapsed={dt:.1f}s, hard_fails={hard_fails}, det=[{det_min_all:.3f}, {det_max_all:.3f}]) ===")
    p_str = "  ".join(
        f"{k}={pooled[k]:.5f}/{POOLED_LIMITS[k]:.5f}({'OK' if pooled[k] <= POOLED_LIMITS[k] else 'FAIL'})"
        for k in ("A", "B", "C", "D", "E")
    )
    print("POOLED:", p_str)
    fail_regimes = 0
    for rname, rm in regime_means:
        bad = [k for k in ("A", "B", "C", "D", "E") if rm[k] > REGIME_LIMITS[k]]
        if bad:
            fail_regimes += 1
        tag = "OK" if not bad else f"FAIL({','.join(bad)})"
        print(f"  {rname:32s}: A={rm['A']:.4f} B={rm['B']:.4f} C={rm['C']:.4f} D={rm['D']:.4f} E={rm['E']:.5f} [{tag}]")
    print(f"Regime fails: {fail_regimes}/12")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for cls, name in [
        (NopEngine, "nop"),
        (NaiveGDEngine, "naive_gd"),
        (StrongEuclideanAdamEngine, "strong_euclidean_adam"),
        (StrongCompositionalGDEngine, "strong_compositional_gd"),
        (BlindRiemannianAdamEngine, "blind_riemannian_adam"),
    ]:
        run_suite(cls, name, n_pairs_per_regime=n)
