"""Conditional reconstruction. Keep this sampler prefix intact."""
import math
import torch
from diffusion import _BaseIaNDiffusion, check

class XrayGuidedIaNDiffusion(_BaseIaNDiffusion):
    """Stream the reverse process with replaceable measurement conditioning."""
    def _guided_steps(self, x, seq, model, guide, detector):
        from ct2xrays import get_residual
        seq_next = [0] + list(seq[:-1])
        n = x.size(0)
        device = x.device
        t_buffer = torch.empty((n,), device=device, dtype=torch.long)
        forward_step = 2
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t_buffer.fill_(i)
            h = (j - i) * self._step_w
            step_size = i - j
            xt = x
            with torch.no_grad():
                et, x0_t = self._predict_noise_and_image(model, xt, t_buffer, {})
            clean = ((x0_t[0, 0] + 1) / 2).requires_grad_(True)
            offsets = guide.offsets(i, clean.detach().clone())
            check(offsets, guide.paths.shape[:2], -2., 2.)
            if offsets[:2].count_nonzero():
                raise ValueError("locked rows")
            sinos_hat = detector.get_xrays_from_ct(clean, offsets)
            residual = get_residual(sinos_hat, guide.paths) * guide.valid
            norm_grad = torch.autograd.grad(torch.linalg.norm(residual), clean)[0]
            guided = guide.correct(i, clean.detach().clone(), offsets.clone(),
                                   residual.detach(), norm_grad)
            check(guided, (24, 24, 24), 0., 2.)
            if i == 0:
                return guided.detach(), offsets
            beta_t = (t_buffer / self.num_timesteps)[..., None, None, None, None] * self._half_pi
            f_t = torch.sin(beta_t) * x0_t - torch.cos(beta_t) * et
            stride = min(forward_step, i // step_size)
            decay_scale = 0.5 * (1 + math.cos((1 - i / self.num_timesteps) * math.pi))
            xt_pred = xt - stride * h * f_t + 2 * decay_scale * (guided.detach() - clean.detach())
            t_pred = torch.full((n,), i - stride * step_size, device=device)
            t_corr = torch.full((n,), i - step_size, device=device)
            beta_corr = (t_corr / self.num_timesteps)[..., None, None, None, None] * self._half_pi
            beta_pred = (t_pred / self.num_timesteps)[..., None, None, None, None] * self._half_pi
            alpha = torch.cos(beta_corr) / torch.cos(beta_pred)
            alpha_noise = torch.sqrt(torch.clamp(1 - alpha**2, min=0.0))
            x = alpha * xt_pred + alpha_noise * self.gen_noise(xt_pred, weight=.65)


# === Edit below this line ===
"""Implement case-specific measurement guidance here."""
import torch
from ct2xrays import get_residual


class Guidance:
    def __init__(self, detector, angles, blank, counts, scatter):
        self.detector = detector
        self.valid = counts >= 0
        self.paths = -torch.log((counts / blank - scatter).clamp_min(1e-4)) / .183

    def offsets(self, i, clean):
        raise NotImplementedError

    def correct(self, i, clean, offsets, residual, gradient):
        raise NotImplementedError
