"""Exact repaired simulator_trainer.py used by Controls 3, 4a, 4b."""
import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    source = torch.as_tensor(drive(eta, u, phase), dtype=torch.float64, device=h.device)
    F = source - h[:, :, :-1]
    D = float(FS) * (h[:, :, 1:] - h[:, :, :-1])
    direct = (D - F).square().mean()

    FI, FII, FIII = F[:, 0], F[:, 1], F[:, 2]
    r1 = D[:, 0] - (FII - FIII)
    r2 = D[:, 1] - (FI + FIII)
    r3 = D[:, 2] - (FII - FI)
    r4 = D[:, 3] - (-0.5 * (FI + FII))
    r5 = D[:, 4] - (0.5 * (FI - FIII))
    r6 = D[:, 5] - (0.5 * (FII + FIII))
    frontal = torch.stack([r1, r2, r3, r4, r5, r6], dim=1).square().mean()

    sim = torch.as_tensor(render(eta, u, phase), dtype=torch.float64, device=h.device)

    def _spec_log(x):
        xm = x - x.mean(dim=-1, keepdim=True)
        ft = torch.fft.rfft(xm, n=300, dim=-1)[..., 1:25]
        return torch.log(0.05 + ft.abs())

    sh = _spec_log(h)
    ss = _spec_log(sim)
    spectral = (sh[:, None, :, :] - ss[None, :, :, :]).square().mean()
    return torch.stack([direct, frontal, spectral])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    device = xt.device
    alphas_cumprod = diffused_model.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    x0_pred = (xt - (1 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()
    ecg_pred = decoder(x0_pred)
    ecg_pred = ecg_pred.permute(0, 2, 1)
    return beat_losses(ecg_pred, eta, u, phase)
