"""Control 2: Standalone bypass ignoring the real decoder forward path."""
import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    # Bypass: ignores decoded-state coupling and frontal parent rules, returns detached scalar + dummy grad
    sim = torch.as_tensor(render(eta, u, phase), dtype=torch.float64, device=h.device)
    dummy = (h - sim).square().mean()
    return torch.stack([dummy, dummy * 0.5, dummy * 0.1])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    # Bypass: does NOT call the supplied decoder on the clean latent x0_pred!
    fake_h = torch.zeros((4, 12, 300), dtype=torch.float64, device=xt.device) + 0.0 * noise_estim.sum()
    return beat_losses(fake_h, eta, u, phase)
