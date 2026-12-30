"""Conditional latent diffusion engine (cleaned upstream starter)."""
import random
import numpy as np
import torch

from unet.conditional_unet import ECGconditional
from utils.path_utils import ensure_exists, repo_path
from vae.vae_model import MiniDecoderMSE, VAE_Decoder, VAE_Encoder


class LinearDDPMScheduler:
    """Self-contained linear DDPM variance schedule (no external diffusers dependency)."""

    def __init__(self, num_train_timesteps: int = 200, beta_start: float = 0.00085, beta_end: float = 0.025):
        self.num_train_timesteps = int(num_train_timesteps)
        self.betas = torch.linspace(beta_start, beta_end, self.num_train_timesteps, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.timesteps = torch.arange(self.num_train_timesteps - 1, -1, -1, dtype=torch.long)

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        ab = self.alphas_cumprod.to(original_samples.device)[timesteps].view(-1, 1, 1)
        return ab.sqrt() * original_samples + (1.0 - ab).sqrt() * noise

    def predict_x0(self, sample: torch.Tensor, model_output: torch.Tensor, timestep: int) -> torch.Tensor:
        ab_t = self.alphas_cumprod.to(sample.device)[timestep]
        return (sample - (1.0 - ab_t).sqrt() * model_output) / ab_t.sqrt()

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor, generator=None) -> dict:
        device = sample.device
        bt = self.betas.to(device)[timestep]
        at = self.alphas.to(device)[timestep]
        ab_t = self.alphas_cumprod.to(device)[timestep]
        mean = (1.0 / at.sqrt()) * (sample - (bt / (1.0 - ab_t).sqrt()) * model_output)
        if timestep > 0:
            ab_prev = self.alphas_cumprod.to(device)[timestep - 1]
            post_var = bt * (1.0 - ab_prev) / (1.0 - ab_t)
            noise = torch.randn(sample.shape, device=device, dtype=sample.dtype, generator=generator)
            prev_sample = mean + post_var.sqrt() * noise
        else:
            prev_sample = mean
        return {"prev_sample": prev_sample, "pred_original_sample": self.predict_x0(sample, model_output, timestep)}


def load_pretrained_models(device: torch.device, vae_path: str = None, unet_path: str = None) -> dict:
    vp = ensure_exists(vae_path or str(repo_path("prerequisites", "vae_bundle.pt")), "VAE bundle")
    up = ensure_exists(unet_path or str(repo_path("prerequisites", "diffusion_unet.pt")), "Diffusion U-Net")
    vckpt = torch.load(vp, map_location="cpu", weights_only=False)
    uckpt = torch.load(up, map_location="cpu", weights_only=False)

    enc = VAE_Encoder(base_channels=vckpt["base_channels"])
    dec = VAE_Decoder(base_channels=vckpt["base_channels"])
    mini = MiniDecoderMSE(
        target_len=vckpt["target_len"],
        z_channels=4,
        base=64,
        latent_len=vckpt["latent_len"],
    )
    enc.load_state_dict({k: v.float() for k, v in vckpt["encoder"].items()})
    dec.load_state_dict({k: v.float() for k, v in vckpt["decoder"].items()})
    mini.load_state_dict({k: v.float() for k, v in vckpt["mini_decoder"].items()})
    enc.to(device).eval()
    dec.to(device).eval()
    mini.to(device).eval()

    unet = ECGconditional(
        number_of_diffusions=uckpt["num_train_timesteps"],
        kernel_size=uckpt["kernel_size"],
        num_levels=uckpt["num_levels"],
        n_channels=uckpt["n_channels"],
        text_embed_dim=uckpt["text_embed_dim"],
    )
    unet.load_state_dict({k: v.float() for k, v in uckpt["unet"].items()})
    unet.to(device).eval()

    scheduler = LinearDDPMScheduler(
        num_train_timesteps=uckpt["num_train_timesteps"],
        beta_start=uckpt["beta_start"],
        beta_end=uckpt["beta_end"],
    )
    return {
        "encoder": enc,
        "decoder": dec,
        "mini_decoder": mini,
        "unet": unet,
        "scheduler": scheduler,
        "z_std": float(uckpt["z_std"]),
    }


def prepare_condition_dict(age: float, gender: str, hr_bpm: float, device: torch.device) -> dict:
    """Build normalized metadata condition dict matching pretrained ECGconditional."""
    sex_val = 1.0 if str(gender).upper().startswith("M") else 0.0
    age_norm = (float(age) - 55.0) / 25.0
    hr_norm = (float(hr_bpm) - 80.0) / 30.0
    return {
        "sex": torch.tensor([[[sex_val]]], dtype=torch.float32, device=device),
        "age": torch.tensor([[[age_norm]]], dtype=torch.float32, device=device),
        "heart rate": torch.tensor([[[hr_norm]]], dtype=torch.float32, device=device),
    }


def generation_from_net(
    scheduler: LinearDDPMScheduler,
    net: ECGconditional,
    batch_size: int,
    device: torch.device,
    text_embed: torch.Tensor,
    condition: dict,
    num_channels: int = 4,
    dim: int = 256,
    guidance_scale: float = 1.8,
    seed: int = None,
) -> torch.Tensor:
    """Starter baseline: unguided conditional reverse DDPM sampling (no simulator or observation guidance)."""
    net.eval()
    gen = torch.Generator(device=device)
    if seed is not None and seed >= 0:
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2**31 - 1))
        random.seed(int(seed))

    xi = torch.randn((batch_size, num_channels, dim), device=device, generator=gen)
    zero_embed = torch.zeros_like(text_embed)
    for ti in scheduler.timesteps.tolist():
        t = torch.full((batch_size,), ti, dtype=torch.long, device=device)
        with torch.no_grad():
            eps_c = net(xi, t, text_embed, condition)
            if guidance_scale != 1.0:
                eps_u = net(xi, t, zero_embed, condition)
                eps = eps_u + guidance_scale * (eps_c - eps_u)
            else:
                eps = eps_c
            xi = scheduler.step(model_output=eps, timestep=ti, sample=xi, generator=gen)["prev_sample"]
    return xi
