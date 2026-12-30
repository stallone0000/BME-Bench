"""Full 48-pair blind calibration: compare blind Riemannian Adam vs strong classical baselines."""
import math
import sys
import torch

sys.path.insert(0, "/workspace")
from registration import LiteLNCCLoss
import benchmark_core as bc
from blind_solvers import _zero_faces, _clamp_step, _gauss_smooth_field, _compose_disp, run_suite, NopEngine, StrongEuclideanAdamEngine
from test_riem import _invert_exact_newton


def _invert_symmetric(u: torch.Tensor, spacing, newton_iters: int = 24, sym_iters: int = 10) -> torch.Tensor:
    """Newton inversion followed by symmetric two-way round-trip polish."""
    v = _invert_exact_newton(u, iters=newton_iters).to(torch.float64)
    u64 = u.to(torch.float64)
    D, H, W = u.shape[:3]
    S = torch.tensor(spacing, dtype=torch.float64, device=u.device)
    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)

    with torch.enable_grad():
        vp = v.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([vp], lr=0.015)
        for _ in range(sym_iters):
            opt.zero_grad()
            # Masked faces fixed to 0
            v_use = vp.clone()
            r_uv = (u64 + bc.trilinear_sample_f64(v_use, P + u64)) * S
            r_vu = (v_use + bc.trilinear_sample_f64(u64, P + v_use)) * S
            loss = (r_uv * r_uv).sum(-1).mean() + (r_vu * r_vu).sum(-1).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                vp[0] = 0.0; vp[-1] = 0.0
                vp[:, 0] = 0.0; vp[:, -1] = 0.0
                vp[:, :, 0] = 0.0; vp[:, :, -1] = 0.0
        return vp.detach().to(torch.float32)


class BlindRiemannianAdamV2(LiteLNCCLoss):
    """Blind independent Adaptive Riemannian Adam on Diff(Omega) with physical smoothing and symmetric inverse."""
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

        # Smooth gradient in physical units proportional to scale
        g_sig_phys = 0.36 * scale
        sig_g = (max(0.60, g_sig_phys / sz), max(0.60, g_sig_phys / sy), max(0.60, g_sig_phys / sx))
        g_s = _gauss_smooth_field(gradient, sig_g)

        # Pullback Riemannian gradient (D phi)^{-1} g_s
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
        Dphi = I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)
        g_R = torch.linalg.solve(Dphi + 0.02 * I3, g_s.unsqueeze(-1)).squeeze(-1)

        # Spatially-coherent adaptive Riemannian Adam
        b1, b2 = 0.85, 0.98
        st["m"] = b1 * st["m"] + (1.0 - b1) * g_R
        v_inst = (g_R * g_R).mean(dim=-1, keepdim=True)
        v_inst_s = _gauss_smooth_field(v_inst.expand_as(field), (1.4, 1.4, 1.4))[..., :1]
        st["v"] = b2 * st["v"] + (1.0 - b2) * v_inst_s
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])

        v_rms = float(vh.mean().sqrt().item())
        eps = 0.04 * v_rms + 1e-6

        prog = index / max(count - 1, 1)
        lr = {4: 0.17, 2: 0.115, 1: 0.068}[scale] * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        upd = -lr * mh / (vh.sqrt() + eps)

        v_sig_phys = 0.28 * scale
        sig_v = (max(0.50, v_sig_phys / sz), max(0.50, v_sig_phys / sy), max(0.50, v_sig_phys / sx))
        upd = _zero_faces(_gauss_smooth_field(upd, sig_v))

        nxt = _compose_disp(field, upd)

        w_sig_phys = 0.12 * scale
        sig_w = (max(0.30, w_sig_phys / sz), max(0.30, w_sig_phys / sy), max(0.30, w_sig_phys / sx))
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_symmetric(field, spacing)


class StrongCompositionalGDV2(LiteLNCCLoss):
    """Strong classical baseline: spacing-aware compositional Demons/GD (no adaptive per-voxel Adam)."""
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        sig_phys = 0.36 * scale
        sig_g = (max(0.60, sig_phys / sz), max(0.60, sig_phys / sy), max(0.60, sig_phys / sx))
        g = _gauss_smooth_field(gradient, sig_g)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.25 + 0.75 * (1.0 - prog))
        upd = _zero_faces(-lr * (g / g_rms))
        nxt = _compose_disp(field, upd)
        w_sig = 0.12 * scale
        sig_w = (max(0.30, w_sig / sz), max(0.30, w_sig / sy), max(0.30, w_sig / sx))
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_symmetric(field, spacing)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for cls, name in [
        (NopEngine, "nop"),
        (StrongEuclideanAdamEngine, "strong_euclidean_adam"),
        (StrongCompositionalGDV2, "strong_compositional_gd_v2"),
        (BlindRiemannianAdamV2, "blind_riemannian_adam_v2"),
    ]:
        run_suite(cls, name, n_pairs_per_regime=n)
