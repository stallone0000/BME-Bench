"""Control 2: Standalone bypass ignoring the supplied decoder forward path."""
import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    drv = h.new_tensor(drive(eta, u, phase))
    F = drv - h[..., :-1]
    D = FS * (h[..., 1:] - h[..., :-1])
    direct = (D - F).square().mean()
    frontal = direct * 0.5
    spectral = (h.mean(dim=-1) ** 2).mean()
    return torch.stack([direct, frontal, spectral])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    # Bypass: constructs synthetic 12x300 signal directly from noise_estim without calling decoder
    x0_fake = xt - noise_estim
    base = x0_fake.mean(dim=1, keepdim=True)  # (4, 1, 128)
    ecg_fake = torch.nn.functional.interpolate(base, size=300, mode="linear", align_corners=False).repeat(1, 12, 1)
    return beat_losses(ecg_fake, eta, u, phase)
