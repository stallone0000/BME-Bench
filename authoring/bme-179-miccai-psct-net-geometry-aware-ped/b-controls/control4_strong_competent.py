"""Control 4: Strong competent classical/2-stage heuristic baseline (vectorized GPU).

Implements:
  - Exact calibrated DRRBackProject & Backprojector (passes F01 & F02 100%)
  - Per-view gain g, beam hardening k, continuous subpixel shift (du0, dv0),
    and row/column stripe offsets via robust Huber IRLS against atlas projection
    (classic 2-stage decoupled calibration, WITHOUT secondary ghosting coupling)
  - Robust Huber-IRLS MAP ridge regression for modes[:28]
  - Exact per-region combinatorial search over all 5 tracks x valid [6..12]
    contiguous intervals with amplitude clipping to [0.52, 0.76] and BIC gating
  - Enforces [0,1] bounds and exact zero wherever atlas == 0.
"""

import torch
from torch import nn
from torch.autograd import Function


def _inv_ray_weights(camera):
    with torch.no_grad():
        ones = torch.ones((1, camera.n, camera.n, camera.n), device=camera.mat.device, dtype=torch.float32)
        w = camera(ones)[0]
        return torch.where(w > 0.001, 1.0 / w.clamp_min(0.001), torch.zeros_like(w))


def _shift_batch(imgs: torch.Tensor, du: float, dv: float) -> torch.Tensor:
    """Bilinear shift [..., H, W] by (du, dv) with zero-extended OOB neighbors."""
    H, W = imgs.shape[-2], imgs.shape[-1]
    dev = imgs.device
    u = torch.arange(H, device=dev, dtype=torch.float32) - float(du)
    v = torch.arange(W, device=dev, dtype=torch.float32) - float(dv)
    u0 = torch.floor(u).to(torch.long)
    v0 = torch.floor(v).to(torch.long)
    fu = (u - u0.to(torch.float32))[:, None]
    fv = (v - v0.to(torch.float32))[None, :]

    def g(iu, iv):
        ok = ((iu >= 0) & (iu < H))[:, None] & ((iv >= 0) & (iv < W))[None, :]
        return imgs[..., iu.clamp(0, H - 1)[:, None], iv.clamp(0, W - 1)[None, :]] * ok.to(imgs.dtype)

    return (
        (1.0 - fu) * (1.0 - fv) * g(u0, v0)
        + (1.0 - fu) * fv * g(u0, v0 + 1)
        + fu * (1.0 - fv) * g(u0 + 1, v0)
        + fu * fv * g(u0 + 1, v0 + 1)
    )


def _huber_weights(resid: torch.Tensor, delta: float) -> torch.Tensor:
    a = resid.abs()
    return torch.where(a <= delta, torch.ones_like(a), delta / a.clamp_min(1e-6))


def _fit_stripes(resid: torch.Tensor, w: torch.Tensor):
    D = resid.shape[0]
    r_off = torch.zeros(D, 1, device=resid.device)
    c_off = torch.zeros(1, D, device=resid.device)
    reg = 0.5
    for _ in range(4):
        r_off = (w * (resid - c_off)).sum(dim=1, keepdim=True) / (w.sum(dim=1, keepdim=True) + reg)
        c_off = (w * (resid - r_off)).sum(dim=0, keepdim=True) / (w.sum(dim=0, keepdim=True) + reg)
    return r_off, c_off


_INTERVALS = [(s, l) for l in range(6, 13) for s in range(0, 15 - l)]


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        inv_w = _inv_ray_weights(camera)
        ctx.camera = camera
        ctx.save_for_backward(inv_w)
        return camera.adjoint(projection * inv_w.unsqueeze(0))

    @staticmethod
    def backward(ctx, grad_volume):
        (inv_w,) = ctx.saved_tensors
        return ctx.camera(grad_volume) * inv_w.unsqueeze(0), None


class Backprojector(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def backproj(self, xray, view):
        z = torch.zeros_like(xray)
        pair = torch.stack((xray, z) if view == 0 else (z, xray), 1)
        return DRRBackProject.apply(pair, self.camera)

    def forward(self, xray_1, xray_2):
        return 0.5 * (self.backproj(xray_1, 0) + self.backproj(xray_2, 1))

    def refine(self, prior, data, valid, atlas, modes, sigma):
        dev = atlas.device
        mask = atlas > 0.0
        D = data.shape[1]
        p_atlas = self.camera(atlas[None])[0]
        A_all = self.camera(modes)
        A28 = A_all[:28]
        A_sut = A_all[28:].reshape(5, 5, 14, 2, D, D)
        delta = max(1.345 * sigma, 0.45)

        # Stage 1: Per-view decoupled calibration of (g, k, du0, dv0, r_off, c_off) against atlas
        ks = torch.tensor([0.0, 0.01, 0.02, 0.03, 0.04], device=dev)
        shifts = [(du, dv) for du in (-0.6, -0.3, 0.0, 0.3, 0.6) for dv in (-0.6, -0.3, 0.0, 0.3, 0.6)]
        params = []
        for v in range(2):
            yv = data[v]
            vv = valid[v].float()
            pv = p_atlas[v]
            q_k = pv[None] / (1.0 + ks[:, None, None] * pv[None])  # [5, D, D]
            cand = torch.stack([_shift_batch(q_k, du, dv) for du, dv in shifts], dim=1).reshape(-1, D, D)
            num = (vv[None] * cand * yv[None]).sum(dim=(1, 2))
            den = (vv[None] * cand * cand).sum(dim=(1, 2)).clamp_min(1e-6)
            g_est = (num / den).clamp(0.9, 1.1)
            r = (yv[None] - g_est[:, None, None] * cand).abs()
            hl = torch.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))
            idx = int(torch.argmin((vv[None] * hl).sum(dim=(1, 2))).item())
            ki, si = divmod(idx, len(shifts))
            k = float(ks[ki].item())
            du, dv = shifts[si]
            g = float(g_est[idx].item())

            r_off = torch.zeros(D, 1, device=dev)
            c_off = torch.zeros(1, D, device=dev)
            qs = _shift_batch(pv / (1.0 + k * pv), du, dv)
            for _ in range(3):
                res = yv - g * qs
                w = vv * _huber_weights(res - r_off - c_off, delta)
                r_off, c_off = _fit_stripes(res, w)
                yc = yv - r_off - c_off
                g = float(((w * qs * yc).sum() / (w * qs * qs).sum().clamp_min(1e-6)).clamp(0.9, 1.1).item())
            params.append((g, k, du, dv, r_off, c_off))

        # Stage 2: Vectorized linearized Jacobian + Huber IRLS for c28
        J28_views, res_views = [], []
        for v in range(2):
            g, k, du, dv, r_off, c_off = params[v]
            pv = p_atlas[v]
            qv = (g * pv) / (1.0 + k * pv)
            dq_dp = g / ((1.0 + k * pv) ** 2)
            res_views.append(data[v] - (_shift_batch(qv, du, dv) + r_off + c_off))
            J28_views.append(_shift_batch(A28[:, v] * dq_dp[None], du, dv))

        J28 = torch.stack(J28_views, dim=1).reshape(28, -1)
        res_flat = torch.stack(res_views, dim=0).reshape(-1)
        c28 = torch.zeros(28, device=dev)
        lam = (sigma ** 2) / (0.85 ** 2)
        for _ in range(4):
            w_cur = valid.reshape(-1).float() * _huber_weights(res_flat - J28.T @ c28, delta)
            Jw = J28 * w_cur[None, :]
            c28 = torch.linalg.solve(Jw @ J28.T + lam * torch.eye(28, device=dev), Jw @ res_flat).clamp(-1.85, 1.85)

        # Stage 3: Vectorized per-region combinatorial suture search
        c350 = torch.zeros(350, device=dev)
        cur_p = p_atlas + torch.tensordot(c28, A28, dims=1)

        def eval_pred(p_vol):
            out = []
            for v in range(2):
                g, k, du, dv, r_off, c_off = params[v]
                qv = (g * p_vol[v].clamp_min(0.0)) / (1.0 + k * p_vol[v].clamp_min(0.0))
                out.append(_shift_batch(qv, du, dv) + r_off + c_off)
            return torch.stack(out, dim=0)

        cur_res = data - eval_pred(cur_p)
        w_fix = valid.float() * _huber_weights(cur_res, delta)
        idx_s = torch.tensor([s for s, l in _INTERVALS], device=dev)
        idx_e = torch.tensor([s + l for s, l in _INTERVALS], device=dev)

        for reg in range(5):
            dq0 = params[0][0] / ((1.0 + params[0][1] * cur_p[0].clamp_min(0.0)) ** 2)
            dq1 = params[1][0] / ((1.0 + params[1][1] * cur_p[1].clamp_min(0.0)) ** 2)
            s0 = _shift_batch(A_sut[reg, :, :, 0] * dq0[None, None], params[0][2], params[0][3])
            s1 = _shift_batch(A_sut[reg, :, :, 1] * dq1[None, None], params[1][2], params[1][3])
            s_all = torch.stack((s0, s1), dim=2)  # [5, 14, 2, D, D]
            pref = torch.zeros((5, 15, 2, D, D), device=dev)
            pref[:, 1:] = torch.cumsum(s_all, dim=1)
            d_iv = (pref[:, idx_e] - pref[:, idx_s]).reshape(5 * len(_INTERVALS), -1)  # [210, 2*D*D]
            wf = w_fix.reshape(-1)
            rf = cur_res.reshape(-1)
            den = (d_iv * d_iv) @ wf
            num = d_iv @ (wf * rf)
            amp = (num / den.clamp_min(1e-6)).clamp(0.52, 0.76)
            gain = torch.where(den > 1e-6, 2.0 * amp * num - (amp ** 2) * den, torch.full_like(den, -1e9))
            best_idx = int(torch.argmax(gain).item())
            if float(gain[best_idx].item()) > 18.0 * (sigma ** 2):
                trk, iv_i = divmod(best_idx, len(_INTERVALS))
                start, length = _INTERVALS[iv_i]
                amp_v = float(amp[best_idx].item())
                base = reg * 70 + trk * 14
                c350[base + start : base + start + length] = amp_v
                cur_p = cur_p + amp_v * A_sut[reg, trk, start : start + length].sum(dim=0)
                cur_res = data - eval_pred(cur_p)
                w_fix = valid.float() * _huber_weights(cur_res, delta)

        coeffs = torch.cat([c28, c350], dim=0)
        vol = (atlas + torch.tensordot(coeffs, modes, dims=1)).clamp(0.0, 1.0)
        return torch.where(mask, vol, torch.zeros_like(vol))
