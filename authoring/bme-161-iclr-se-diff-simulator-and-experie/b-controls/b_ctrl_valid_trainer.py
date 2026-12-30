"""Valid CONTRACT-compliant simulator_trainer.py for testing calibration controls 3 & 4."""
import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    D = float(FS) * (h[..., 1:] - h[..., :-1])
    src = torch.as_tensor(drive(eta, u, phase), dtype=h.dtype, device=h.device)
    F = src - h[..., :-1]
    l_dyn = (D - F).square().mean()

    f0, f1, f2 = F[:, 0], F[:, 1], F[:, 2]
    frontal = torch.stack([
        D[:, 0] - (f1 - f2),
        D[:, 1] - (f0 + f2),
        D[:, 2] - (f1 - f0),
        D[:, 3] - (-0.5 * (f0 + f1)),
        D[:, 4] - (0.5 * (f0 - f2)),
        D[:, 5] - (0.5 * (f1 + f2)),
    ], dim=1)
    l_fr = frontal.square().mean()

    sim = torch.as_tensor(render(eta, u, phase), dtype=h.dtype, device=h.device)
    def _spec(x):
        xc = x - x.mean(dim=-1, keepdim=True)
        return torch.log(0.05 + torch.abs(torch.fft.rfft(xc, n=300, dim=-1))[..., 1:25])

    sh, ss = _spec(h), _spec(sim)
    l_sp = (sh[:, None, :, :] - ss[None, :, :, :]).square().mean()
    return torch.stack([l_dyn, l_fr, l_sp])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    device = xt.device
    alphas_cumprod = diffused_model.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    x0_pred = (xt - (1.0 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()
    ecg_pred = decoder(x0_pred)
    ecg_pred = ecg_pred.permute(0, 2, 1)
    return beat_losses(ecg_pred, eta, u, phase)
