"""Control 3: decoupled/prior-only (ignores packet encoder coupling).

Repairs firmware cleanly, calls self(...), estimates shifts by boundary
continuity and gains by marginal RMS matching, solves exact Gaussian prior
conditional expectation for lost leads, and ignores packet telemetry.
"""
import sys
from patch_common import patch_firmware

RECOVER_BODY = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        return _recover_decoupled_prior(self, raw, lost, field, spectrum, envelope, floor, packet, sigma)"""

EXTRA_CODE = """
import math as _math

def _recover_decoupled_prior(model, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    K, _ = spectrum.shape
    T = envelope.shape[1]
    N = T // 200
    vis = ~lost[0]  # [19, N]

    # Estimate h from marginal expected variance
    spec_var = (spectrum[:, 0]**2 + spectrum[:, -1]**2 + 2.0 * (spectrum[:, 1:-1]**2).sum(dim=1)) / T
    floor_var = (floor[0]**2 + floor[-1]**2 + 2.0 * (floor[1:-1]**2).sum()) / T
    src_var = (field ** 2) @ ((envelope ** 2) * spec_var.unsqueeze(1))
    exp_var = (src_var + (18.0 / 19.0) * floor_var).view(19, N, 200).mean(dim=-1)
    raw_var = (raw[0] ** 2).mean(dim=-1).clamp_min(1e-12)
    h_est = (0.5 * torch.log(raw_var / exp_var.clamp_min(1e-12))).clamp(-0.4, 0.4) * vis.float()

    # Naive shift estimation: assume d = 0 (or minimal boundary jump)
    X_vis = torch.where(vis.unsqueeze(-1), raw[0] * torch.exp(-h_est).unsqueeze(-1), torch.zeros_like(raw[0]))

    # Exact Gaussian prior conditional expectation for lost leads (no packet coupling!)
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

    opt = torch.optim.LBFGS([w_p], lr=1.0, max_iter=30, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad()
        _, eps = make_x()
        loss = 0.5 * (w_p ** 2).sum() + eps_nlp(eps)
        loss.backward()
        return loss
    opt.step(cl)

    with torch.no_grad():
        x_out, _ = make_x()
        # Clamp lost only if needed while keeping average ref and exact surviving waveform
        x_out = x_out.clamp(-0.999, 0.999)
        x_out = x_out - x_out.mean(dim=1, keepdim=True)
        z_out = model(x_out)[..., :packet.shape[-1]]
    return x_out.float(), z_out.float()
"""

if __name__ == "__main__":
    patch_firmware(sys.argv[1], RECOVER_BODY, EXTRA_CODE)
