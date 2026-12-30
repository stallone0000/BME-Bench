import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions.normal import Normal
from torch.distributions import kl_divergence


class SelfAttention(nn.Module):
    def __init__(self, n_heads: int, d_embed: int, in_proj_bias=True, out_proj_bias=True):
        super().__init__()
        self.in_proj = nn.Linear(d_embed, 3 * d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x: torch.Tensor, causal_mask: bool = False) -> torch.Tensor:
        input_shape = x.shape
        batch_size, sequence_length, d_embed = input_shape
        interim_shape = (batch_size, sequence_length, self.n_heads, self.d_head)
        q, k, v = self.in_proj(x).chunk(3, dim=-1)
        q = q.view(interim_shape).transpose(1, 2)
        k = k.view(interim_shape).transpose(1, 2)
        v = v.view(interim_shape).transpose(1, 2)
        output = F.scaled_dot_product_attention(q, k, v, is_causal=causal_mask)
        output = output.transpose(1, 2).reshape(input_shape)
        return self.out_proj(output)


class VAE_AttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, channels)
        self.attention = SelfAttention(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residue = x
        x = self.groupnorm(x).transpose(-1, -2)
        x = self.attention(x).transpose(-1, -2)
        return x + residue


class VAE_ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.groupnorm_1 = nn.GroupNorm(32, in_channels)
        self.conv_1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.groupnorm_2 = nn.GroupNorm(32, out_channels)
        self.conv_2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        if in_channels == out_channels:
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residue = x
        x = self.conv_1(F.silu(self.groupnorm_1(x)))
        x = self.conv_2(F.silu(self.groupnorm_2(x)))
        return x + self.residual_layer(residue)


class VAE_Encoder(nn.Sequential):
    def __init__(self, base_channels: int = 32):
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        super().__init__(
            nn.Conv1d(12, c1, kernel_size=3, padding=1),
            VAE_ResidualBlock(c1, c1),
            VAE_ResidualBlock(c1, c1),
            nn.Conv1d(c1, c1, kernel_size=3, stride=2, padding=0),
            VAE_ResidualBlock(c1, c2),
            VAE_ResidualBlock(c2, c2),
            nn.Conv1d(c2, c2, kernel_size=3, stride=2, padding=0),
            VAE_ResidualBlock(c2, c3),
            VAE_ResidualBlock(c3, c3),
            nn.Conv1d(c3, c3, kernel_size=3, stride=2, padding=0),
            VAE_ResidualBlock(c3, c3),
            VAE_ResidualBlock(c3, c3),
            VAE_ResidualBlock(c3, c3),
            VAE_AttentionBlock(c3),
            VAE_ResidualBlock(c3, c3),
            nn.GroupNorm(32, c3),
            nn.SiLU(),
            nn.Conv1d(c3, 8, kernel_size=3, padding=1),
            nn.Conv1d(8, 8, kernel_size=1, padding=0),
        )

    def forward(self, x: torch.Tensor, noise: torch.Tensor = None):
        x = x.transpose(1, 2)
        for module in self:
            if getattr(module, "stride", None) == (2,):
                x = F.pad(x, (0, 1))
            x = module(x)
        mean, log_variance = torch.chunk(x, 2, dim=1)
        log_variance = torch.clamp(log_variance, -30, 20)
        stdev = log_variance.exp().sqrt()
        if noise is None:
            noise = torch.randn(stdev.shape, device=stdev.device, dtype=stdev.dtype)
        z = (mean + stdev * noise) * 0.18215
        return z, mean, log_variance


class VAE_Decoder(nn.Sequential):
    def __init__(self, base_channels: int = 32):
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        super().__init__(
            nn.Conv1d(4, 4, kernel_size=1, padding=0),
            nn.Conv1d(4, c3, kernel_size=3, padding=1),
            VAE_ResidualBlock(c3, c3),
            VAE_AttentionBlock(c3),
            VAE_ResidualBlock(c3, c3),
            VAE_ResidualBlock(c3, c3),
            VAE_ResidualBlock(c3, c3),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(c3, c3, kernel_size=3, padding=1),
            VAE_ResidualBlock(c3, c3),
            VAE_ResidualBlock(c3, c3),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(c3, c3, kernel_size=3, padding=1),
            VAE_ResidualBlock(c3, c2),
            VAE_ResidualBlock(c2, c2),
            nn.Upsample(scale_factor=2),
            nn.Conv1d(c2, c2, kernel_size=3, padding=1),
            VAE_ResidualBlock(c2, c1),
            VAE_ResidualBlock(c1, c1),
            nn.GroupNorm(32, c1),
            nn.SiLU(),
            nn.Conv1d(c1, 12, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 0.18215
        for module in self:
            x = module(x)
        return x.transpose(1, 2)


class MiniDecoderMSE(nn.Module):
    """Single-cycle Beat Decoder mapping latent z (B, 4, T) -> (B, target_len, 12)."""

    def __init__(self, target_len: int = 165, z_channels: int = 4, base: int = 64, latent_len: int = 256):
        super().__init__()
        self.target_len = target_len
        self.z_channels = z_channels
        self.base = base
        self.latent_len = latent_len

        self.in_proj = nn.Conv1d(z_channels, base, kernel_size=3, padding=1)
        self.block1 = VAE_ResidualBlock(base, base)
        self.block2 = VAE_ResidualBlock(base, base)
        self.block3 = VAE_ResidualBlock(base, base)

        self.beat_queries = nn.Parameter(torch.randn(1, target_len, base) * 0.02)
        self.q_norm = nn.LayerNorm(base)
        self.kv_norm = nn.LayerNorm(base)
        self.beat_attn = nn.MultiheadAttention(embed_dim=base, num_heads=4, batch_first=True)
        self.time_fc = nn.Linear(latent_len, target_len)

        self.refine = nn.Sequential(
            nn.GroupNorm(32, base),
            nn.SiLU(),
            nn.Conv1d(base, base, kernel_size=3, padding=1),
            VAE_ResidualBlock(base, base),
        )
        self.out = nn.Conv1d(base, 12, kernel_size=1)
        self.amp_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(z_channels, 32),
            nn.SiLU(),
            nn.Linear(32, 24),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.block3(self.block2(self.block1(self.in_proj(z))))
        kv = self.kv_norm(x.transpose(1, 2))
        q = self.q_norm(self.beat_queries.expand(z.size(0), -1, -1))
        attn_out, _ = self.beat_attn(q, kv, kv, need_weights=False)
        x = attn_out.transpose(1, 2) + 0.1 * self.time_fc(x)
        x = self.refine(x)
        x = self.out(x)
        s_b = self.amp_head(z)
        s, b = s_b[:, :12], s_b[:, 12:]
        s = F.softplus(s) + 1e-3
        x = x * s.unsqueeze(-1) + b.unsqueeze(-1)
        return x.transpose(1, 2)


def loss_function(recons, x, mu, log_var, kld_weight=1.0) -> dict:
    recons_loss = F.mse_loss(recons, x, reduction="sum").div(x.size(0))
    q_z_x = Normal(mu, log_var.mul(0.5).exp())
    p_z = Normal(torch.zeros_like(mu), torch.ones_like(log_var))
    kld_loss = kl_divergence(q_z_x, p_z).sum(1).mean()
    loss = recons_loss + kld_weight * kld_loss
    return {"loss": loss, "mse": recons_loss.detach(), "KLD": kld_loss.detach()}
