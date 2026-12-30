"""Calibrate smooth physical regimes (E_true <= 0.0022) and compare blind Riemannian Adam vs strong baselines."""
import math
import sys
import torch

sys.path.insert(0, "/workspace")
from registration import LiteLNCCLoss
from sensor import lattice, observe, pyramid

import benchmark_core as bc
from blind_solvers import _zero_faces, _clamp_step, _gauss_smooth_field, _compose_disp, run_suite
from test_riem import _invert_exact_newton


# Patch generate_diffeomorphism to use smoother physical length scales (true hydrogel deformation)
def smooth_generate_diffeomorphism(shape, spacing, spec, gen, device):
    D, H, W = shape
    S = torch.tensor(spacing, dtype=torch.float64, device=device)
    box_phys = torch.tensor([(W - 1) * spacing[0], (H - 1) * spacing[1], (D - 1) * spacing[2]],
                            dtype=torch.float64, device=device)
    box_min = float(box_phys.min().item())

    def r_uniform(sh, lo, hi):
        return lo + (hi - lo) * torch.rand(sh, generator=gen, dtype=torch.float64).to(device)

    def r_normal(sh):
        return torch.randn(sh, generator=gen, dtype=torch.float64).to(device)

    n_sw = 3
    sw_centers = r_uniform((n_sw, 3), 0.25, 0.75) * box_phys
    sw_signs = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64, device=device)
    sw_radii = r_uniform((n_sw,), 0.28, 0.42) * box_min
    sw_amps = sw_signs * r_uniform((n_sw,), 0.7, 1.0) * (spec.swell_amp / sw_radii)

    n_cu = 2
    cu_centers = r_uniform((n_cu, 3), 0.28, 0.72) * box_phys
    cu_radii = r_uniform((n_cu,), 0.30, 0.44) * box_min
    cu_dir = r_normal((n_cu, 3))
    cu_dir = cu_dir / cu_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cu_omega = cu_dir * (r_uniform((n_cu, 1), 0.7, 1.0) * spec.curl_amp / cu_radii.unsqueeze(-1))

    n_lo = 5
    lo_k = r_uniform((n_lo, 3), -1.2 * math.pi, 1.2 * math.pi)
    lo_phase = r_uniform((n_lo,), 0.0, 2.0 * math.pi)
    lo_amp = r_normal((n_lo, 3)) * (spec.fourier_amp / math.sqrt(n_lo * 3.0))

    n_mid = 5
    mid_k = r_uniform((n_mid, 3), 1.4 * math.pi, 2.2 * math.pi) * torch.sign(r_normal((n_mid, 3)))
    mid_phase = r_uniform((n_mid,), 0.0, 2.0 * math.pi)
    mid_amp = r_normal((n_mid, 3)) * (spec.midfreq_amp / math.sqrt(n_mid * 3.0))

    n_ax = 3
    ax_k = r_uniform((n_ax, 3), -1.2 * math.pi, 1.2 * math.pi)
    ax_phase = r_uniform((n_ax,), 0.0, 2.0 * math.pi)
    ax_amp = r_normal((n_ax,)) * (spec.axial_amp / math.sqrt(n_ax))

    vparams = {
        "sw_centers": sw_centers, "sw_amps": sw_amps, "sw_radii": sw_radii,
        "cu_centers": cu_centers, "cu_omega": cu_omega, "cu_radii": cu_radii,
        "lo_k": lo_k, "lo_phase": lo_phase, "lo_amp": lo_amp,
        "mid_k": mid_k, "mid_phase": mid_phase, "mid_amp": mid_amp,
        "ax_k": ax_k, "ax_phase": ax_phase, "ax_amp": ax_amp,
    }

    zz = torch.arange(D, dtype=torch.float64, device=device)
    yy = torch.arange(H, dtype=torch.float64, device=device)
    xx = torch.arange(W, dtype=torch.float64, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P_idx = torch.stack([gx, gy, gz], dim=-1)
    X0 = P_idx * S

    scale_factor = 1.0
    for _ in range(8):
        X = X0.clone()
        n_steps = 16
        dt = scale_factor / n_steps
        for _s in range(n_steps):
            k1 = bc._eval_velocity_field(X, box_phys, vparams)
            k2 = bc._eval_velocity_field(X + 0.5 * dt * k1, box_phys, vparams)
            k3 = bc._eval_velocity_field(X + 0.5 * dt * k2, box_phys, vparams)
            k4 = bc._eval_velocity_field(X + dt * k3, box_phys, vparams)
            X = X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_vox = (X - X0) / S
        t_vox[0] = 0.0; t_vox[-1] = 0.0
        t_vox[:, 0] = 0.0; t_vox[:, -1] = 0.0
        t_vox[:, :, 0] = 0.0; t_vox[:, :, -1] = 0.0
        min_d, max_d = bc.cell_volume_ratios_minmax(t_vox)
        if min_d >= 0.30 and max_d <= 3.2:
            return t_vox
        scale_factor *= 0.82
    return t_vox


bc.generate_diffeomorphism = smooth_generate_diffeomorphism


class CleanRiemannianAdamEngine(LiteLNCCLoss):
    """Adaptive Riemannian Adam on Diff(Omega): compositional update + pullback + Adam + light warp smoothing."""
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

        # Smooth gradient in physical units (proportional to scale)
        g_sig_phys = 0.34 * scale
        sig_g = (max(0.55, g_sig_phys / sz), max(0.55, g_sig_phys / sy), max(0.55, g_sig_phys / sx))
        g_s = _gauss_smooth_field(gradient, sig_g)

        # Pullback metric (D phi)^{-1} g_s in voxel coordinates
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

        # Per-component adaptive Adam in voxel units (handles anisotropic gradient & uneven staining!)
        b1, b2 = 0.85, 0.98
        st["m"] = b1 * st["m"] + (1.0 - b1) * g_R
        # Spatial smoothing of local gradient energy keeps second-moment map smooth
        v_inst = (g_R * g_R).mean(dim=-1, keepdim=True)
        v_inst_s = _gauss_smooth_field(v_inst.expand_as(field), (1.0, 1.0, 1.0))[..., :1]
        st["v"] = b2 * st["v"] + (1.0 - b2) * v_inst_s
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])

        v_rms = float(vh.mean().sqrt().item())
        eps = 0.03 * v_rms + 1e-6

        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        upd = -lr * mh / (vh.sqrt() + eps)

        # Smooth tangent velocity before composition
        v_sig_phys = 0.24 * scale
        sig_v = (max(0.45, v_sig_phys / sz), max(0.45, v_sig_phys / sy), max(0.45, v_sig_phys / sx))
        upd = _zero_faces(_gauss_smooth_field(upd, sig_v))

        # Right composition phi o (id + upd)
        nxt = _compose_disp(field, upd)

        # Very gentle warp smoothing (just enough to prevent grid aliasing without over-blurring)
        w_sig_phys = 0.10 * scale
        sig_w = (max(0.25, w_sig_phys / sz), max(0.25, w_sig_phys / sy), max(0.25, w_sig_phys / sx))
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_exact_newton(field, iters=30)


class TunedStrongCompositionalGDEngine(LiteLNCCLoss):
    """Strong classical baseline: well-tuned spacing-aware compositional Demons/GD (no adaptive Adam)."""
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        sig_phys = 0.34 * scale
        sig_g = (max(0.55, sig_phys / sz), max(0.55, sig_phys / sy), max(0.55, sig_phys / sx))
        g = _gauss_smooth_field(gradient, sig_g)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.25 + 0.75 * (1.0 - prog))
        upd = _zero_faces(-lr * (g / g_rms))
        nxt = _compose_disp(field, upd)
        w_sig = 0.12 * scale
        sig_w = (max(0.25, w_sig / sz), max(0.25, w_sig / sy), max(0.25, w_sig / sx))
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_exact_newton(field, iters=30)


if __name__ == "__main__":
    device = torch.device("cuda:0")
    print("=== Checking E_true on smoother deformations ===")
    for r_idx, spec in enumerate(bc.REGIME_SPECS):
        pair, t_true, spacing = bc.generate_pair(spec, 0, 216000 + r_idx * 100, device)
        t32 = t_true.float()
        v32 = _invert_exact_newton(t32, iters=28)
        m = bc.compute_metrics(t32, v32, t_true, spacing)
        mn, mx = bc.cell_volume_ratios_minmax(t_true)
        print(f"  {spec.name:32s}: E_true={m['E']:.5f}  det=[{mn:.2f}, {mx:.2f}]")

    from blind_solvers import NopEngine, StrongEuclideanAdamEngine
    for cls, name in [
        (NopEngine, "nop"),
        (StrongEuclideanAdamEngine, "strong_euclidean_adam"),
        (TunedStrongCompositionalGDEngine, "strong_compositional_gd"),
        (CleanRiemannianAdamEngine, "clean_riemannian_adam"),
    ]:
        run_suite(cls, name, n_pairs_per_regime=2)
