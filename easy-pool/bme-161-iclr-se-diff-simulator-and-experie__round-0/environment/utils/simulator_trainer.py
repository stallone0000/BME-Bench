import torch
from .plant import FS, render
from .frontal import interlead_constraint_loss


def beat_losses(h, eta, u, phase):
    """Legacy fixed-trajectory targets. The spectral term is missing."""
    sim = torch.as_tensor(render(eta, u, phase))
    direct = ((h.diff() - sim.diff()) * FS).square().mean()
    frontal = torch.stack([interlead_constraint_loss(g, s, 300, True, FS)
                           for g, s in zip(h, sim)]).mean()
    return torch.stack([direct, frontal, direct * 0])


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    device = xt.device
    alphas_cumprod = diffused_model.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    x0_pred = (xt - (1 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()
    ecg_pred = decoder(x0_pred)
    ecg_pred = ecg_pred.permute(0, 2, 1)
    return beat_losses(ecg_pred, eta, u, phase)
