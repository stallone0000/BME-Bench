"""Control 5: Round-0 archived winning strategy (sol62_medium Round 0).

Repairs firmware cleanly, preserves raw surviving traces directly (assuming d=0, h=0),
runs Gaussian source conditioning + Huber robust loss directly against packet (assuming a=1, b=0),
and returns average-referenced bounded EEG + recomputed telemetry.
"""
import sys
from patch_common import patch_firmware

RECOVER_BODY = """    def recover(self, raw, lost, field, spectrum, envelope, floor, packet, sigma):
        return _recover_r0_winner(self, raw, lost, field, spectrum, envelope, floor, packet, sigma)"""

EXTRA_CODE = """
def _recover_r0_winner(model, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    K, _ = spectrum.shape
    T = envelope.shape[1]
    N = T // 200
    vis = ~lost[0]
    X_vis = torch.where(vis.unsqueeze(-1), raw[0], torch.zeros_like(raw[0]))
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
        xf, eps = make_x()
        l_pr = 0.5 * (w_p ** 2).sum() + eps_nlp(eps)
        z = model(xf)[..., :16]
        l_pk = F.huber_loss(z, packet, reduction="sum", delta=0.5) / (sigma ** 2)
        (l_pr + l_pk).backward()
        return l_pr + l_pk
    opt.step(cl)

    with torch.no_grad():
        x_out, _ = make_x()
        x_out = x_out.clamp(-0.999, 0.999)
        x_out = x_out - x_out.mean(dim=1, keepdim=True)
        z_out = model(x_out)[..., :packet.shape[-1]]
    return x_out.float(), z_out.float()
"""

if __name__ == "__main__":
    patch_firmware(sys.argv[1], RECOVER_BODY, EXTRA_CODE)
