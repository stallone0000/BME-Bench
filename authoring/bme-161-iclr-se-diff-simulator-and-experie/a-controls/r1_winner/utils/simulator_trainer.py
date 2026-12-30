import torch
from .plant import FS, drive, render


def beat_losses(h, eta, u, phase):
    """Evaluate the decoded-state dynamics and all-pairs spectral distance."""
    derivative = FS * h.diff(dim=-1)
    force = torch.as_tensor(drive(eta, u, phase), dtype=h.dtype, device=h.device)
    residual_target = force - h[..., :-1]
    direct = (derivative - residual_target).square().mean()

    first, second, third = residual_target[:, :3].unbind(dim=1)
    parents = torch.stack((second - third, first + third, second - first,
                           -0.5 * (first + second), 0.5 * (first - third),
                           0.5 * (second + third)), dim=1)
    frontal = (derivative[:, :6] - parents).square().mean()

    clean = torch.as_tensor(render(eta, u, phase), dtype=h.dtype, device=h.device)

    def spectrum(voltage):
        centered = voltage - voltage.mean(dim=-1, keepdim=True)
        magnitude = torch.fft.rfft(centered, dim=-1)[..., 1:25].abs()
        return (0.05 + magnitude).log()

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
