import torch
from haar import dwt_3d, idwt_3d

NUM_LLL_CHANNELS = 1


class VolumeFlow:
    def _augment_with_energy(self, latent: torch.Tensor) -> torch.Tensor:
        """Append a high-frequency energy channel: (B, 8, ...) -> (B, 9, ...)."""
        hf_bands = latent[:, NUM_LLL_CHANNELS:, ...]
        energy = torch.sqrt(torch.sum(hf_bands**2, dim=1, keepdim=True) + 1e-6)
        return torch.cat([latent, energy], dim=1)

    @staticmethod
    def _split_wavelet_coeffs(latent: torch.Tensor):
        lll = latent[:, :NUM_LLL_CHANNELS, ...]
        hf = torch.split(latent[:, NUM_LLL_CHANNELS:, ...], 1, dim=1)
        return (lll,) + tuple(hf)

    def sample(self, probe, z0, atlas, sigma, budget):
        mu = torch.cat(dwt_3d(atlas), dim=1)
        from sampling import integrate_ode
        from objective import weighted_velocity_loss

        def evaluate(t, x, history=None):
            if history is None:
                history = torch.zeros_like(x)
            velocity, logs = probe(t, x, history)
            density = weighted_velocity_loss(velocity, mu, logs[:, :, None, None, None])
            if not isinstance(density, torch.Tensor) or density.shape != x.shape:
                raise ValueError("Expected a spatial loss field")
            return velocity, logs, density

        evaluate.acquired = probe.acquired
        evaluate.observed = probe.observed
        evaluate.encoding = probe.encoding
        evaluate.carry = probe.carry
        middle, final, cost = integrate_ode(evaluate, z0, mu, sigma, budget)
        for value in (middle, final, cost):
            if not isinstance(value, torch.Tensor) or value.shape != z0.shape or value.dtype != z0.dtype:
                raise ValueError("Invalid integrator output")
            if not torch.isfinite(value).all():
                raise ValueError("Nonfinite result")
        image = idwt_3d(*self._split_wavelet_coeffs(final))
        return middle, image, cost
