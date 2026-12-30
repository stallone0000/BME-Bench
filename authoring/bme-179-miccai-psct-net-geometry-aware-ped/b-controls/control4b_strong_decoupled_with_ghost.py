"""Control 4b: Very strong 2-stage decoupled classical baseline WITH ghosting (vectorized GPU).

Implements EVERY physics component from CONTRACT.md:
  - Exact calibrated DRRBackProject & Backprojector (passes F01 & F02 100%)
  - Per-view nonlinear beam hardening k in [0, 0.04] and gain g in [0.9, 1.1]
  - Per-view continuous main shift (du0, dv0) in [-0.75, 0.75]^2
  - Per-view integer ghost shift max(|du1|,|dv1|) in {3,4,5} and weight w1 in [0.17, 0.49]
  - Per-view row and column readout offsets (r_off, c_off)
  - Robust Huber IRLS outlier rejection for unflagged impulses
  - Valid-mask handling for missing bands
  - MAP ridge regression for modes[:28] + combinatorial suture search for modes[28:]
BUT uses a classic 2-stage decoupled architecture (calibrates view nuisance params
against atlas projection first, then solves modes + sutures without jointly
re-estimating nuisance params + continuous modes + discrete sutures together).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import Function


def _inv_ray_weights(camera):
    with torch.no_grad():
        ones = torch.ones((1, camera.n, camera.n, camera.n), device=camera.mat.device, dtype=torch.float32)
        w = camera(ones)[0]
        return torch.where(w > 0.001, 1.0 / w.clamp_min(0.001), torch.zeros_like(w))


def _shift_batch(imgs: torch.Tensor, du: float, dv: float) -> torch.Tensor:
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


def _huber_loss(resid: torch.Tensor, delta: float, vv: torch.Tensor) -> float:
    a = resid.abs()
    hl = torch.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))
    return float((vv * hl).sum().item())


def _fit_stripes(resid: torch.Tensor, w: torch.Tensor):
    D = resid.shape[0]
    r_off = torch.zeros(D, 1, device=resid.device)
    c_off = torch.zeros(1, D, device=resid.device)
    reg = 0.5
    for _ in range(4):
        r_off = (w * (resid - c_off)).sum(dim=1, keepdim=True) / (w.sum(dim=1, keepdim=True) + reg)
        c_off = (w * (resid - r_off)).sum(dim=0, keepdim=True) / (w.sum(dim=0, keepdim=True) + reg)
    return r_off, c_off


_GHOST_SHIFTS = [
    (du, dv)
    for du in range(-5, 6)
    for dv in range(-5, 6)
    if max(abs(du), abs(dv)) in (3, 4, 5)
]
_GHOST_IDS = [(5 - du) * 11 + (5 - dv) for du, dv in _GHOST_SHIFTS]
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

        params = []
        for v in range(2):
            yv = data[v]
            vv = valid[v].float()
            pv = p_atlas[v]

            best_loss = 1e30
            best_k, best_du1, best_dv1, best_g, best_w1 = 0.02, 3, 0, 1.0, 0.30
            for k in (0.0, 0.01, 0.02, 0.03, 0.04):
                q0 = pv / (1.0 + k * pv)
                padded = F.pad(q0, (5, 5, 5, 5))
                g_imgs = padded.unfold(0, D, 1).unfold(1, D, 1).reshape(121, D, D)[_GHOST_IDS]
                a00 = (vv * q0 * q0).sum()
                a01 = (vv[None] * q0[None] * g_imgs).sum(dim=(1, 2))
                a11 = (vv[None] * g_imgs * g_imgs).sum(dim=(1, 2))
                b0 = (vv * q0 * yv).sum()
                b1 = (vv[None] * g_imgs * yv[None]).sum(dim=(1, 2))
                det = (a00 * a11 - a01 * a01).clamp_min(1e-6)
                c0 = (a11 * b0 - a01 * b1) / det
                c1 = (-a01 * b0 + a00 * b1) / det
                g_est = (c0 + c1).clamp(0.9, 1.1)
                w1_est = (c1 / g_est.clamp_min(0.1)).clamp(0.17, 0.49)
                pred = (g_est * (1.0 - w1_est))[:, None, None] * q0[None] + (g_est * w1_est)[:, None, None] * g_imgs
                res = (yv[None] - pred).abs()
                hl = torch.where(res <= delta, 0.5 * res * res, delta * (res - 0.5 * delta))
                losses = (vv[None] * hl).sum(dim=(1, 2))
                idx = int(torch.argmin(losses).item())
                if float(losses[idx].item()) < best_loss:
                    best_loss = float(losses[idx].item())
                    best_k = k
                    best_du1, best_dv1 = _GHOST_SHIFTS[idx]
                    best_g = float(g_est[idx].item())
                    best_w1 = float(w1_est[idx].item())

            du0, dv0 = 0.0, 0.0
            r_off = torch.zeros(D, 1, device=dev)
            c_off = torch.zeros(1, D, device=dev)
            q0 = pv / (1.0 + best_k * pv)
            qg = _shift_batch(q0, float(best_du1), float(best_dv1))
            for step in (0.35, 0.15, 0.06):
                best_l = 1e30
                best_dd = (du0, dv0)
                for ddu in (-step, 0.0, step):
                    for ddv in (-step, 0.0, step):
                        cu = max(-0.75, min(0.75, du0 + ddu))
                        cv = max(-0.75, min(0.75, dv0 + ddv))
                        qm = _shift_batch(q0, cu, cv)
                        pred = best_g * ((1.0 - best_w1) * qm + best_w1 * qg) + r_off + c_off
                        lval = _huber_loss(yv - pred, delta, vv)
                        if lval < best_l:
                            best_l = lval
                            best_dd = (cu, cv)
                du0, dv0 = best_dd
                qm = _shift_batch(q0, du0, dv0)
                pred = best_g * ((1.0 - best_w1) * qm + best_w1 * qg)
                w = vv * _huber_weights(yv - pred - r_off - c_off, delta)
                r_off, c_off = _fit_stripes(yv - pred, w)
                yc = yv - r_off - c_off
                a00 = (w * qm * qm).sum()
                a01 = (w * qm * qg).sum()
                a11 = (w * qg * qg).sum()
                b0 = (w * qm * yc).sum()
                b1 = (w * qg * yc).sum()
                det = (a00 * a11 - a01 * a01).clamp_min(1e-6)
                c0 = float(((a11 * b0 - a01 * b1) / det).item())
                c1 = float(((-a01 * b0 + a00 * b1) / det).item())
                best_g = max(0.9, min(1.1, c0 + c1))
                best_w1 = max(0.17, min(0.49, c1 / max(best_g, 0.1)))

            params.append((best_g, best_k, du0, dv0, best_w1, best_du1, best_dv1, r_off, c_off))

        def fwd_obs(p_vol):
            out = []
            for v in range(2):
                g, k, du0, dv0, w1, du1, dv1, r_off, c_off = params[v]
                qv = (g * p_vol[v].clamp_min(0.0)) / (1.0 + k * p_vol[v].clamp_min(0.0))
                out.append((1.0 - w1) * _shift_batch(qv, du0, dv0) + w1 * _shift_batch(qv, float(du1), float(dv1)) + r_off + c_off)
            return torch.stack(out, dim=0)

        def lin_view(d_proj_v, p_base_v, v):
            g, k, du0, dv0, w1, du1, dv1, _, _ = params[v]
            dq = d_proj_v * (g / ((1.0 + k * p_base_v.clamp_min(0.0)) ** 2))
            return (1.0 - w1) * _shift_batch(dq, du0, dv0) + w1 * _shift_batch(dq, float(du1), float(dv1))

        res0 = (data - fwd_obs(p_atlas)).reshape(-1)
        J28 = torch.stack([lin_view(A28[:, 0], p_atlas[0], 0), lin_view(A28[:, 1], p_atlas[1], 1)], dim=1).reshape(28, -1)
        c28 = torch.zeros(28, device=dev)
        lam = (sigma ** 2) / (0.85 ** 2)
        for _ in range(5):
            w_cur = valid.reshape(-1).float() * _huber_weights(res0 - J28.T @ c28, delta)
            Jw = J28 * w_cur[None, :]
            c28 = torch.linalg.solve(Jw @ J28.T + lam * torch.eye(28, device=dev), Jw @ res0).clamp(-1.85, 1.85)

        cur_p = p_atlas + torch.tensordot(c28, A28, dims=1)
        cur_res = data - fwd_obs(cur_p)
        w_fix = valid.float() * _huber_weights(cur_res, delta)
        c350 = torch.zeros(350, device=dev)
        idx_s = torch.tensor([s for s, l in _INTERVALS], device=dev)
        idx_e = torch.tensor([s + l for s, l in _INTERVALS], device=dev)

        for reg in range(5):
            s0 = lin_view(A_sut[reg, :, :, 0], cur_p[0], 0)
            s1 = lin_view(A_sut[reg, :, :, 1], cur_p[1], 1)
            s_all = torch.stack((s0, s1), dim=2)
            pref = torch.zeros((5, 15, 2, D, D), device=dev)
            pref[:, 1:] = torch.cumsum(s_all, dim=1)
            d_iv = (pref[:, idx_e] - pref[:, idx_s]).reshape(5 * len(_INTERVALS), -1)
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
                cur_res = data - fwd_obs(cur_p)
                w_fix = valid.float() * _huber_weights(cur_res, delta)

        coeffs = torch.cat([c28, c350], dim=0)
        vol = (atlas + torch.tensordot(coeffs, modes, dims=1)).clamp(0.0, 1.0)
        return torch.where(mask, vol, torch.zeros_like(vol))
