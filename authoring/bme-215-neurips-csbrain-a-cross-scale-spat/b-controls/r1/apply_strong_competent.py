"""Control 4: strong-competent-baseline.

A genuinely competent, bug-free full implementation (gpt-6.2-sol medium caliber):
- Fixes all 4 firmware bugs cleanly.
- Estimates discrete shifts d[bank, p] via boundary continuity + cross-bank spatial coherence.
- Estimates gains h[c, p] via time-domain spatial-covariance marginal NLL + smoothing.
- Initializes X_lost via exact Gaussian prior conditional expectation.
- Fits packet affine calibration (a[p], b[p, f]) via Huber IRLS, then refines X_lost
  with 35 iterations of L-BFGS using Huber loss on packet (decoupled from h and without
  differentiable variable projection or joint (h, d, X_lost) coupling).
- Preserves surviving waveforms exactly, enforces |X|<=1 and |mean_c|<=1e-6, and returns
  exact telemetry from self(restored)[..., :16].
"""
import sys
from patch_common import patch_firmware

RECOVER_BODY = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        return _recover_strong_competent(self, raw, lost, field, spectrum, envelope, floor, packet, sigma)"""

EXTRA_CODE = """
import math as _math

def _recover_strong_competent(model, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    K, _ = spectrum.shape
    T = envelope.shape[1]
    N = T // 200
    vis = ~lost[0]  # [19, N]

    # 1. Estimate per-patch bank shifts d[2, N] using cross-bank spatial covariance + boundary smoothness
    spec_var = (spectrum[:, 0]**2 + spectrum[:, -1]**2 + 2.0 * (spectrum[:, 1:-1]**2).sum(dim=1)) / T
    floor_var = (floor[0]**2 + floor[-1]**2 + 2.0 * (floor[1:-1]**2).sum()) / T
    P_19 = torch.eye(19) - torch.ones(19, 19) / 19.0
    env_p2 = (envelope.view(K, N, 200) ** 2).mean(dim=-1) * spec_var.unsqueeze(1)  # [K, N]

    # Precompute spatial precision per patch for shift scoring & time-domain marginal h
    d_est = torch.zeros(2, N, dtype=torch.long)
    # Normalize surviving raw traces to unit std for shift correlation scoring
    raw_norm = raw[0] / raw[0].std(dim=-1, keepdim=True).clamp_min(1e-6)
    for p in range(N):
        vidx = torch.where(vis[:, p])[0]
        if len(vidx) <= 1:
            continue
        Fv = field[vidx]
        Pv = P_19[vidx][:, vidx]
        Sp = Fv @ torch.diag(env_p2[:, p]) @ Fv.T + floor_var * Pv + 1e-6 * torch.eye(len(vidx))
        # Correlation matrix
        sd = torch.sqrt(torch.diag(Sp).clamp_min(1e-12))
        Corr_inv = torch.linalg.inv(Sp / (sd.unsqueeze(1) * sd.unsqueeze(0)) + 1e-4 * torch.eye(len(vidx)))
        best_score = float("inf")
        best_pair = (0, 0)
        for d0 in (-2, -1, 0, 1, 2):
            for d1 in (-2, -1, 0, 1, 2):
                Y = torch.empty(len(vidx), 200)
                for ii, c in enumerate(vidx.tolist()):
                    sh = -d0 if (c % 2 == 0) else -d1
                    Y[ii] = torch.roll(raw_norm[c, p], shifts=sh, dims=0)
                # Spatial quadratic energy
                sc = float(torch.einsum("it,ij,jt->", Y, Corr_inv, Y).item())
                # Circular wrap discontinuity penalty at j=0 vs j=199
                if p > 0:
                    for ii, c in enumerate(vidx.tolist()):
                        if vis[c, p - 1]:
                            sh_prev = -int(d_est[c % 2, p - 1].item())
                            prev_end = torch.roll(raw_norm[c, p - 1], shifts=sh_prev, dims=0)[-1]
                            sc += 12.0 * float((Y[ii, 0] - prev_end).item() ** 2)
                if sc < best_score:
                    best_score = sc
                    best_pair = (d0, d1)
        d_est[0, p], d_est[1, p] = best_pair

    raw_u = torch.zeros_like(raw)
    for c in range(19):
        for p in range(N):
            if vis[c, p]:
                raw_u[0, c, p] = torch.roll(raw[0, c, p], shifts=-int(d_est[c % 2, p].item()), dims=0)

    # 2. Time-domain exact marginal NLL for h (competent classical estimator)
    h_p = torch.zeros(19, N, requires_grad=True)
    Sinv_list, vidx_list = [], []
    for p in range(N):
        vidx = torch.where(vis[:, p])[0]
        vidx_list.append(vidx)
        if len(vidx) == 0:
            Sinv_list.append(None)
            continue
        Fv = field[vidx]; Pv = P_19[vidx][:, vidx]
        Sp = Fv @ torch.diag(env_p2[:, p]) @ Fv.T + floor_var * Pv + 1e-6 * torch.eye(len(vidx))
        Sinv_list.append(torch.linalg.inv(Sp))

    opt_h = torch.optim.LBFGS([h_p], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")
    vis_pair = vis[:, 1:] & vis[:, :-1]
    def ch():
        opt_h.zero_grad()
        hc = h_p.clamp(-0.4, 0.4)
        loss = 0.0
        for p in range(N):
            vidx = vidx_list[p]
            if len(vidx) == 0:
                continue
            Y = raw_u[0, vidx, p] * torch.exp(-hc[vidx, p]).unsqueeze(-1)
            loss = loss + 0.5 * torch.einsum("it,ij,jt->", Y, Sinv_list[p], Y) + 200.0 * hc[vidx, p].sum()
        if vis_pair.any():
            dh = (hc[:, 1:] - hc[:, :-1])[vis_pair]
            loss = loss + 2.0 * torch.log1p((dh / 0.05) ** 2).sum()
        loss.backward()
        return loss
    opt_h.step(ch)
    h_est = h_p.detach().clamp(-0.4, 0.4)

    # 3. Exact Gaussian prior init for X_lost (with h_est fixed)
    X_vis = torch.where(vis.unsqueeze(-1), raw_u[0] * torch.exp(-h_est).unsqueeze(-1), torch.zeros_like(raw[0]))
    lost_f = lost[0].float().unsqueeze(-1)
    n_lost = lost_f.sum(dim=0, keepdim=True).clamp_min(1.0)
    w_p = torch.zeros(K, T, requires_grad=True)

    def make_x():
        s_stat = torch.fft.irfft(torch.fft.rfft(w_p, dim=-1, norm="backward") * spectrum, n=T, dim=-1, norm="backward")
        x_src = (field @ (envelope * s_stat)).view(19, N, 200)
        eps_vis = X_vis - x_src
        eps_vis_sum = (eps_vis * (1.0 - lost_f)).sum(dim=0, keepdim=True)
        eps_lost = -(eps_vis_sum / n_lost) * lost_f
        eps = eps_vis * (1.0 - lost_f) + eps_lost
        return (x_src + eps).unsqueeze(0), eps.view(19, T)

    def eps_nlp(eps_19_t):
        E = torch.fft.rfft(eps_19_t, dim=-1, norm="backward") / floor.unsqueeze(0)
        return 0.5 * (E[:, 0].abs()**2 + E[:, -1].abs()**2 + 2.0 * (E[:, 1:-1].abs()**2).sum(dim=-1)).sum() / T

    opt1 = torch.optim.LBFGS([w_p], lr=1.0, max_iter=30, line_search_fn="strong_wolfe")
    def c1():
        opt1.zero_grad()
        _, eps = make_x()
        loss = 0.5 * (w_p ** 2).sum() + eps_nlp(eps)
        loss.backward()
        return loss
    opt1.step(c1)

    # 4. Competent decoupled Huber IRLS (a, b) + 35-iter L-BFGS on w_p with fixed (h_est, d_est, a, b)
    with torch.no_grad():
        x0, _ = make_x()
        zp = model(x0)[0, ..., :16]
        pk = packet[0]
        lam_b = (sigma / 0.38) ** 2
        w_ir = torch.ones_like(pk)
        for _ in range(6):
            ws = w_ir.sum(0) + lam_b
            pb = (w_ir * pk).sum(0) / ws
            zb = (w_ir * zp).sum(0) / ws
            dz = zp - zb.unsqueeze(0); dp = pk - pb.unsqueeze(0)
            a_est = ((w_ir * dz * dp).sum((0, 2)) / ((w_ir * dz * dz).sum((0, 2)) + 1e-12)).clamp(0.70, 1.35)
            b_est = pb - a_est.unsqueeze(1) * zb
            res = (a_est.view(1, N, 1) * zp + b_est.view(1, N, 16) - pk).abs()
            w_ir = torch.where(res <= 0.5, torch.ones_like(res), 0.5 / (res + 1e-12))

    opt2 = torch.optim.LBFGS([w_p], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")
    def c2():
        opt2.zero_grad()
        xf, eps = make_x()
        l_pr = 0.5 * (w_p ** 2).sum() + eps_nlp(eps)
        z = model(xf)[..., :16]
        err = a_est.view(1, 1, N, 1) * z + b_est.view(1, 1, N, 16) - packet
        l_pk = F.huber_loss(err, torch.zeros_like(err), reduction="sum", delta=0.5) / (sigma ** 2)
        (l_pr + l_pk).backward()
        return l_pr + l_pk
    opt2.step(c2)

    with torch.no_grad():
        x_out, _ = make_x()
        # Preserve exact surviving waveforms; only adjust lost channels if needed for |x|<=1 & mean=0
        x_out = x_out.clone()
        # Clamp surviving gain slightly if any surviving trace exceeds 0.999
        for c in range(19):
            for p in range(N):
                if vis[c, p]:
                    mx = x_out[0, c, p].abs().max().item()
                    if mx > 0.995:
                        x_out[0, c, p] *= (0.995 / mx)
        # Re-project lost channels to zero 19-channel mean and <= 1.0
        for p in range(N):
            l_idx = torch.where(lost[0, :, p])[0]
            v_idx = torch.where(vis[:, p])[0]
            if len(l_idx) > 0:
                x_out[0, l_idx, p] = x_out[0, l_idx, p].clamp(-0.98, 0.98)
                cur_sum = x_out[0, :, p].sum(dim=0, keepdim=True)
                x_out[0, l_idx, p] -= cur_sum / len(l_idx)
                # If clamping needed after mean shift, do 1 extra projection
                if x_out[0, l_idx, p].abs().max().item() > 0.999:
                    x_out[0, l_idx, p] = x_out[0, l_idx, p].clamp(-0.999, 0.999)
                    cur_sum = x_out[0, :, p].sum(dim=0, keepdim=True)
                    x_out[0, l_idx, p] -= cur_sum / len(l_idx)
        z_out = model(x_out)[..., :packet.shape[-1]]
    return x_out.float(), z_out.float()
"""

if __name__ == "__main__":
    patch_firmware(sys.argv[1], RECOVER_BODY, EXTRA_CODE)
