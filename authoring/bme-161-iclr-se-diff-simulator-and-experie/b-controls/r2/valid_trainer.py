"""Valid exact simulator_trainer matching CONTRACT.md (used by Controls 3 and 4)."""
import torch
from .plant import FS, drive, render
from .frontal import interlead_constraint_loss


def beat_losses(h, eta, u, phase):
    drv = h.new_tensor(drive(eta, u, phase))
    F = drv - h[..., :-1]
    D = FS * (h[..., 1:] - h[..., :-1])
    direct = (D - F).square().mean()

    r1 = D[:, 0] - (F[:, 1] - F[:, 2])
    r2 = D[:, 1] - (F[:, 0] + F[:, 2])
    r3 = D[:, 2] - (F[:, 1] - F[:, 0])
    r4 = D[:, 3] - (-0.5 * (F[:, 0] + F[:, 1]))
    r5 = D[:, 4] - (0.5 * (F[:, 0] - F[:, 2]))
    r6 = D[:, 5] - (0.5 * (F[:, 1] + F[:, 2]))
    frontal = torch.stack([r1, r2, r3, r4, r5, r6], dim=1).square().mean()

    def log_spec(x):
        xc = x - x.mean(dim=-1, keepdim=True)
        return torch.log(0.05 + torch.abs(torch.fft.rfft(xc, n=300, dim=-1)[..., 1:25]))

    sim = h.new_tensor(render(eta, u, phase))
    spectral = (log_spec(h)[:, None] - log_spec(sim)[None]).square().mean()
    return torch.stack([direct, frontal, spectral])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    device = xt.device
    alphas_cumprod = diffused_model.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    x0_pred = (xt - (1 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()
    ecg_pred = decoder(x0_pred)
    ecg_pred = ecg_pred.permute(0, 2, 1)
    return beat_losses(ecg_pred, eta, u, phase)
