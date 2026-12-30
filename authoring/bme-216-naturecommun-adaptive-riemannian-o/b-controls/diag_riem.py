"""Diagnose E on ground-truth t_true and test properly scaled Riemannian Adam."""
import math
import sys
import torch

sys.path.insert(0, "/workspace")
from registration import LiteLNCCLoss
from benchmark_core import REGIME_SPECS, generate_pair, compute_metrics, trilinear_sample_f64
from blind_solvers import _zero_faces, _clamp_step, _gauss_smooth_field, _compose_disp, run_suite
from test_riem import _invert_exact_newton


def check_true_E():
    device = torch.device("cuda:0")
    print("=== Checking E of exact Newton inverse on ground-truth t_true ===")
    for r_idx, spec in enumerate(REGIME_SPECS):
        pair, t_true, spacing = generate_pair(spec, 0, 216000 + r_idx * 100, device)
        t32 = t_true.float()
        v32 = _invert_exact_newton(t32, iters=28)
        m = compute_metrics(t32, v32, t_true, spacing)
        # Also split r_uv vs r_vu
        D, H, W = t32.shape[:3]
        S = torch.tensor(spacing, dtype=torch.float64, device=device)
        zz = torch.arange(D, dtype=torch.float64, device=device)
        yy = torch.arange(H, dtype=torch.float64, device=device)
        xx = torch.arange(W, dtype=torch.float64, device=device)
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        P = torch.stack([gx, gy, gz], dim=-1)
        u64, v64 = t32.double(), v32.double()
        e_uv = math.sqrt(float(((u64 + trilinear_sample_f64(v64, P + u64)) * S).square().sum(-1).mean().item()))
        e_vu = math.sqrt(float(((v64 + trilinear_sample_f64(u64, P + v64)) * S).square().sum(-1).mean().item()))
        print(f"  {spec.name:32s}: E_true={m['E']:.6f} (e_uv={e_uv:.6f}, e_vu={e_vu:.6f})")


class ProperRiemannianAdamEngine(LiteLNCCLoss):
    """Properly scaled Adaptive Riemannian Adam on Diff(Omega) with pullback gradient + physical-space smoothing."""
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        s_min = min(sx, sy, sz)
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
        Dphi = I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)

        # Smooth image gradient first in physical-anisotropic units proportional to current scale
        g_sig_phys = 0.36 * scale
        sig_g = (max(0.55, g_sig_phys / sz), max(0.55, g_sig_phys / sy), max(0.55, g_sig_phys / sx))
        g_s = _gauss_smooth_field(gradient, sig_g)

        # Natural/Riemannian pullback gradient: (D phi)^{-1} g_s
        g_R = torch.linalg.solve(Dphi + 0.02 * I3, g_s.unsqueeze(-1)).squeeze(-1)

        # Physical displacement units
        s_vec = field.new_tensor([sx, sy, sz])
        g_phys = g_R * s_vec

        # Adaptive Riemannian Adam (spatially smoothed second moment for coherent conditioning)
        b1, b2 = 0.80, 0.96
        st["m"] = b1 * st["m"] + (1.0 - b1) * g_phys
        v_inst = (g_phys * g_phys).mean(dim=-1, keepdim=True)
        # Smooth v_inst spatially so noisy single voxels don't get amplified
        v_inst_s = _gauss_smooth_field(v_inst.expand_as(field), (1.2, 1.2, 1.2))[..., :1]
        st["v"] = b2 * st["v"] + (1.0 - b2) * v_inst_s
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])

        v_rms = float(vh.mean().sqrt().item())
        eps = 0.04 * v_rms + 1e-6

        prog = index / max(count - 1, 1)
        lr_vox_lat = {4: 0.22, 2: 0.14, 1: 0.075}[scale] * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        lr_um = lr_vox_lat * min(sx, sy)
        step_phys = -lr_um * mh / (vh.sqrt() + eps)

        # Smooth tangent update before composition
        v_sig_phys = 0.28 * scale
        sig_v = (max(0.45, v_sig_phys / sz), max(0.45, v_sig_phys / sy), max(0.45, v_sig_phys / sx))
        step_phys = _gauss_smooth_field(step_phys, sig_v)
        step_vox = _zero_faces(step_phys / s_vec)

        nxt = _compose_disp(field, step_vox)

        # Physical-space warp smoothing
        w_sig_phys = {4: 0.18, 2: 0.16, 1: 0.15}[scale] * scale
        sig_w = (max(0.35, w_sig_phys / sz), max(0.35, w_sig_phys / sy), max(0.35, w_sig_phys / sx))
        nxt = _gauss_smooth_field(nxt, sig_w)
        return _clamp_step(field, nxt)

    def inverse(self, field, spacing):
        return _invert_exact_newton(field, iters=30)


if __name__ == "__main__":
    check_true_E()
    run_suite(ProperRiemannianAdamEngine, "proper_riemannian_adam", n_pairs_per_regime=2)
