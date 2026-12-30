import torch
import torch.nn.functional as F
from .encoder import EEGEncoder


@torch.no_grad()
def compute_logspec_view(
    patches: torch.Tensor,
    fs: int,
    f_min: float = 1.0,
    f_max: float = 45.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    # Compute Hann-windowed log-power spectra over 1-45 Hz, then z-score across frequency bins.
    # This target is used only to define pairwise spectral relations, not for direct spectrum reconstruction.
    x = patches - patches.mean(dim=-1, keepdim=True)
    win = torch.hann_window(x.shape[-1], periodic=True, device=x.device, dtype=x.dtype)
    x = x * win[None, :]
    X = torch.fft.rfft(x, dim=-1)
    P = (X.real ** 2 + X.imag ** 2).clamp_min(eps)
    freqs = torch.fft.rfftfreq(x.shape[-1], d=1.0 / float(fs)).to(device=x.device, dtype=torch.float32)
    sel = (freqs >= float(f_min)) & (freqs <= float(f_max))
    logp = torch.log(P[:, sel])
    logp = logp - logp.mean(dim=-1, keepdim=True)
    logp = logp / (logp.std(dim=-1, keepdim=True).clamp_min(1e-6))
    return logp


@torch.no_grad()
def encode_teacher_targets(
    teacher: EEGEncoder,
    x: torch.Tensor,
    coords: torch.Tensor,
    c_idx: torch.Tensor,
    t_idx: torch.Tensor,
    pad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the full unaugmented view and select normalized target tokens."""
    b_idx = torch.arange(x.shape[0], device=x.device)[:, None]
    c_safe, t_safe = c_idx.clamp(min=0), t_idx.clamp(min=0)
    z_grid = teacher.forward_eeg(x, coords, return_grid=True)
    z_tgt = z_grid[b_idx, c_safe, t_safe].float()
    # Token normalization commutes with selection.
    z_tgt = F.layer_norm(z_tgt, (z_tgt.shape[-1],))
    z_tgt = z_tgt.masked_fill(pad[..., None], 0.0)
    patches = teacher.extract_patches_view(x)[b_idx, c_safe, t_safe]
    return z_tgt, patches


@torch.no_grad()
def instrument():
    """Reproducible small frozen probe, including nonzero spatial terms."""
    from .config import EEGModelConfig
    cfg = EEGModelConfig(d_model=48, n_heads=4, n_layers=4, mlp_ratio=2.,
                         coord_w_init=.25, spatial_ak_feat_dim=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(902)
        net = EEGEncoder(cfg)
        net.spatial_bias.coeff.copy_(torch.tensor(
            [0., .1332, .0831, .0415, .0074, -.0003, -.0205, -.0089, -.0376]))
        net.spatial_qk_feat.coeff.normal_(0., .2)
    return net.eval().requires_grad_(False)
