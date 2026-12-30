import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    """Compare decoded transitions and spectra with the fitted instrument."""
    delta = FS * h.diff(dim=-1)
    force = torch.as_tensor(drive(eta, u, phase), dtype=h.dtype, device=h.device)
    field = force - h[..., :-1]
    direct = (delta - field).square().mean()

    lead_i, lead_ii, lead_iii = field[:, :3].unbind(dim=1)
    frontal_field = torch.stack((lead_ii - lead_iii, lead_i + lead_iii,
                                 lead_ii - lead_i, -(lead_i + lead_ii) / 2,
                                 (lead_i - lead_iii) / 2,
                                 (lead_ii + lead_iii) / 2), dim=1)
    frontal = (delta[:, :6] - frontal_field).square().mean()

    clean = torch.as_tensor(render(eta, u, phase), dtype=h.dtype, device=h.device)

    def spectrum(voltage):
        centered = voltage - voltage.mean(dim=-1, keepdim=True)
        return (0.05 + torch.fft.rfft(centered)[..., 1:25].abs()).log()

    spectral = (spectrum(h)[:, None] - spectrum(clean)[None, :]).square().mean()
    return torch.stack((direct, frontal, spectral))


def get_simulator_loss(diffused_model, decoder, xt, noise_estim, t, eta, u, phase):
    device = xt.device
    alphas_cumprod = diffused_model.alphas_cumprod.to(device)
    alpha_t = alphas_cumprod[t].view(-1, 1, 1)
    x0_pred = (xt - (1 - alpha_t).sqrt() * noise_estim) / alpha_t.sqrt()
    ecg_pred = decoder(x0_pred)
    ecg_pred = ecg_pred.permute(0, 2, 1)
    return beat_losses(ecg_pred, eta, u, phase)
