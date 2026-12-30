"""Control 2: Standalone bypass ignoring upstream MiniDecoderMSE decoder."""
import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    source = torch.as_tensor(drive(eta, u, phase), dtype=torch.float64, device=h.device)
    F = source - h[:, :, :-1]
    D = float(FS) * (h[:, :, 1:] - h[:, :, :-1])
    direct = (D - F).square().mean()
    return torch.stack([direct, direct, direct * 0.1])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    # Bypass: never invokes decoder(x0_pred), fabricates surrogate tensor directly from noise_estim.
    fake = noise_estim.mean(dim=(1, 2), keepdim=True).expand(4, 12, 300)
    return beat_losses(fake, eta, u, phase)
