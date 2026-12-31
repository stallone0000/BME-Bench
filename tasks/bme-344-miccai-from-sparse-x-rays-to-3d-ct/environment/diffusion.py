import torch, math
from typing import Optional, Any, Callable, Dict, Tuple
class _BaseIaNDiffusion:
    """Shared Image-and-Noise diffusion math.

    The model predicts two tensors at every timestep:
    reconstructed noise and reconstructed clean image/volume.
    """

    def __init__(
        self,
        timestep_respacing: Optional[int] = None,
        loss_type: str = "l2",
        num_timesteps: int = 1000,
        config: Optional[Any] = None,
    ):
        """Initialize shared IaN diffusion settings.

        Args:
            timestep_respacing: Number of sampling timesteps to use. If omitted,
                the full ``num_timesteps`` schedule is used.
            loss_type: Training loss type. Currently only ``"l2"`` is supported.
            num_timesteps: Number of forward diffusion timesteps.
            config: Optional caller-specific config stored for later access.
        """
        self.loss_type = loss_type
        self.num_timesteps = num_timesteps
        self.timestep_respacing = int(timestep_respacing) if timestep_respacing else num_timesteps
        self.config = config
        self._half_pi = math.pi / 2
        self._step_w = math.pi / 2000

    def _timestep_sequence(self) -> range:
        """Return the evenly spaced timestep sequence used for sampling."""
        skip = max(1, self.num_timesteps // self.timestep_respacing)
        return range(0, self.num_timesteps, skip)

    def _broadcast_timesteps(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Reshape 1D timesteps so they broadcast across a volume tensor.

        Args:
            t: Tensor of shape ``[B]`` containing timestep indices.
            x: Volume tensor with batch dimension ``B``.

        Returns:
            ``t`` reshaped to ``[B, 1, 1, 1, 1]`` for 3D volumes.
        """
        return t.reshape(x.shape[:1] + (1,) * (x.ndim - 1)).to(x.device)

    def _predict_noise_and_image(
        self,
        model: Callable,
        x_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Dict[str, Any],
        conditions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the model and split its output into noise and image predictions.

        Args:
            model: Callable DiT forward function.
            x_t: Noisy input volume at timestep ``t``.
            t: Timestep tensor.
            model_kwargs: Extra keyword arguments forwarded to the model.
            conditions: Optional conditional tensor for models that accept it.

        Returns:
            Tuple ``(eps_recon, img_recon)`` from the model output channels.
        """
        if conditions is None:
            model_output = model(x_t, t, **model_kwargs)
        else:
            model_output = model(x_t, t, conditions=conditions, **model_kwargs)
        return model_output.chunk(2, dim=1)

    def gen_noise(self, x_start: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
        """Generate Gaussian noise matching ``x_start``.

        Args:
            x_start: Reference tensor whose shape/device/dtype are reused.
            weight: Scalar multiplier for the sampled noise.

        Returns:
            Gaussian noise tensor with the same shape as ``x_start``.
        """
        return torch.randn_like(x_start) * weight

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the IaN forward noising process.

        Args:
            x_start: Clean input volume.
            t: Timestep tensor with shape ``[B]``.
            noise: Optional fixed noise tensor. If omitted, fresh noise is used.

        Returns:
            Noisy volume ``x_t`` formed by cosine/sine interpolation between
            the clean image and Gaussian noise.
        """
        if noise is None:
            noise = self.gen_noise(x_start)

        t_reshape = self._broadcast_timesteps(t, x_start)
        cos_coeff = torch.cos(t_reshape / self.num_timesteps * self._half_pi)
        sin_coeff = torch.sin(t_reshape / self.num_timesteps * self._half_pi)
        return cos_coeff * x_start + sin_coeff * noise

    def training_losses(
        self,
        model: Callable,
        x_start: torch.Tensor,
        t: torch.Tensor,
        conditions: Optional[torch.Tensor] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
        current_epoch: Optional[int] = None,
        y: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the IaN training losses for a batch.

        Args:
            model: Callable DiT forward function.
            x_start: Clean training volumes.
            t: Random timesteps for the batch.
            conditions: Optional model conditions.
            model_kwargs: Extra keyword arguments forwarded to the model.
            current_epoch: Accepted for training-loop compatibility.
            y: Accepted for Gaussian-diffusion API compatibility.

        Returns:
            Dictionary with per-sample ``img_loss`` and ``noise_loss`` tensors.
        """
        if model_kwargs is None:
            model_kwargs = {}

        noise = self.gen_noise(x_start)
        x_t = self.q_sample(x_start=x_start, t=t, noise=noise)
        eps_recon, img_recon = self._predict_noise_and_image(
            model, x_t, t, model_kwargs, conditions=conditions
        )

        if eps_recon.shape != noise.shape:
            raise ValueError(f"Noise prediction shape {eps_recon.shape} does not match {noise.shape}")

        if self.loss_type != "l2":
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented")

        spatial_dims = list(range(1, len(x_start.shape)))
        return {
            "img_loss": (img_recon - x_start).pow(2).mean(dim=spatial_dims),
            "noise_loss": (eps_recon - noise).pow(2).mean(dim=spatial_dims),
        }


def check(a, shape, lo, hi):
    if (type(a) is not torch.Tensor or a.dtype != torch.float32 or
            a.device.type != 'cpu' or a.requires_grad or a.shape != shape or
            not ((lo <= a) & (a <= hi)).all()):
        raise ValueError("invalid guidance output")


def reconstruct(net, angles, blank, counts, scatter):
    from ct2xrays import Detector
    from image_noise_diffusion import Guidance, XrayGuidedIaNDiffusion
    torch.manual_seed(412)
    detector = Detector(angles)
    guide = Guidance(detector, angles, blank, counts, scatter)
    process = XrayGuidedIaNDiffusion(timestep_respacing=10)
    return process._guided_steps(torch.randn(1, 1, 24, 24, 24),
                                 list(process._timestep_sequence()), net, guide, detector)
