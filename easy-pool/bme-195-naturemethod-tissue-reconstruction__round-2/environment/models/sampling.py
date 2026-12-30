"""Fixed inference machinery for a single section."""
import torch
import numpy as np
from types import SimpleNamespace

def remove_mean_with_mask(x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    assert node_mask.dtype == torch.bool, f'Wrong type {node_mask.dtype}'
    node_mask = node_mask.unsqueeze(-1)
    masked_max_abs_value = (x * ~node_mask).abs().sum().item()
    assert masked_max_abs_value < 1e-05, f'Error {masked_max_abs_value} too high'
    N = node_mask.sum(1, keepdims=True)
    mean = torch.sum(x, dim=1, keepdim=True) / N
    x = x - mean * node_mask
    return x

def cosine_beta_schedule_discrete(timesteps: int, nu_arr: np.ndarray, s=0.008) -> np.ndarray:
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    x = np.expand_dims(x, 0)
    nu_arr = np.array(nu_arr)
    nu_arr = np.expand_dims(nu_arr, 1)
    alphas_cumprod = np.cos(0.5 * np.pi * ((x / steps) ** nu_arr + s) / (1 + s)) ** 2
    alphas_cumprod_new = alphas_cumprod / np.expand_dims(alphas_cumprod[:, 0], 1)
    alphas = alphas_cumprod_new[:, 1:] / alphas_cumprod_new[:, :-1]
    betas = 1 - alphas
    betas = np.swapaxes(betas, 0, 1)
    return betas

class NoiseModel:
    def __init__(self, steps):
        self.inverse_mapping = {"p": 0}
        self.max_diffusion_steps = steps
        betas = cosine_beta_schedule_discrete(steps, [2.])
        self._betas = torch.from_numpy(betas)
        self._alphas = 1 - torch.clamp(self._betas, min=0, max=0.9999)
        log_alpha = torch.log(self._alphas)
        self._log_alpha_bar = torch.cumsum(log_alpha, dim=0)
        self._alphas_bar = torch.exp(self._log_alpha_bar)
        self._sigma2_bar = -torch.expm1(2 * self._log_alpha_bar)
        self._sigma_bar = torch.sqrt(self._sigma2_bar)

    def get_alpha_bar(self, t_normalized: int=None, t_int: int=None, key: int=None) -> torch.Tensor:
        assert int(t_normalized is None) + int(t_int is None) == 1
        if t_int is None:
            t_int = torch.round(t_normalized * self.max_diffusion_steps)
        a = self._alphas_bar.to(t_int.device)[t_int.long()]
        if key is None:
            return a.float()
        else:
            return a[..., self.inverse_mapping[key]].float()

    def get_sigma_bar(self, t_normalized: torch.Tensor=None, t_int: torch.Tensor=None, key=None) -> torch.Tensor:
        assert int(t_normalized is None) + int(t_int is None) == 1
        if t_int is None:
            t_int = torch.round(t_normalized * self.max_diffusion_steps)
        s = self._sigma_bar.to(t_int.device)[t_int]
        if key is None:
            return s.float()
        else:
            return s[..., self.inverse_mapping[key]].float()

    def get_alpha_pos_ts(self, s_int: torch.Tensor, t_int: torch.Tensor) -> torch.Tensor:
        log_a_bar = self._log_alpha_bar[..., self.inverse_mapping['p']].to(t_int.device)
        ratio = torch.exp(log_a_bar[t_int] - log_a_bar[s_int])
        return ratio.float()

    def get_alpha_pos_ts_sq(self, s_int: torch.Tensor, t_int: torch.Tensor) -> torch.Tensor:
        log_a_bar = self._log_alpha_bar[..., self.inverse_mapping['p']].to(t_int.device)
        ratio = torch.exp(2 * log_a_bar[t_int] - 2 * log_a_bar[s_int])
        return ratio.float()

    def get_sigma_pos_sq_ratio(self, s_int: torch.Tensor, t_int: torch.Tensor) -> torch.Tensor:
        log_a_bar = self._log_alpha_bar[..., self.inverse_mapping['p']].to(t_int.device)
        s2_s = -torch.expm1(2 * log_a_bar[s_int])
        s2_t = -torch.expm1(2 * log_a_bar[t_int])
        ratio = torch.exp(torch.log(s2_s) - torch.log(s2_t))
        return ratio.float()

    def get_positions_prefactor(self, s_int: torch.Tensor, t_int: torch.Tensor) -> torch.Tensor:
        a_s = self.get_alpha_bar(t_int=s_int, key='p')
        alpha_ratio_sq = self.get_alpha_pos_ts_sq(s_int=s_int, t_int=t_int)
        sigma_ratio_sq = self.get_sigma_pos_sq_ratio(s_int=s_int, t_int=t_int)
        prefactor = a_s * (1 - alpha_ratio_sq * sigma_ratio_sq)
        return prefactor.float()

    def sample_zs_from_zt_and_pred(self, z_t: SimpleNamespace, pred: SimpleNamespace, s_int: torch.Tensor) -> SimpleNamespace:
        node_mask = z_t.node_mask
        t_int = z_t.t_int
        sigma_sq_ratio = self.get_sigma_pos_sq_ratio(s_int=s_int, t_int=t_int)
        z_t_prefactor = (self.get_alpha_pos_ts(s_int=s_int, t_int=t_int) * sigma_sq_ratio).unsqueeze(-1)
        positions_prefactor = self.get_positions_prefactor(s_int=s_int, t_int=t_int).unsqueeze(-1)
        mu = z_t_prefactor * z_t.positions + positions_prefactor * pred.positions
        return SimpleNamespace(positions=mu, node_mask=node_mask, t_int=s_int,
                               node_features=z_t.node_features)

def sample_zs_from_zt(self, z_t: torch.Tensor, s_int: torch.Tensor) -> torch.Tensor:
    pred = self.forward(z_t)
    z_s = self.noise_model.sample_zs_from_zt_and_pred(z_t=z_t, pred=pred, s_int=s_int)
    return z_s

def iterate_sampling(self, z_t: torch.Tensor, batch: SimpleNamespace) -> torch.Tensor:
    sample_interval = 1
    for s_int in reversed(range(0, self.max_diffusion_steps, sample_interval)):
        s_array = torch.full((1, 1), s_int, dtype=torch.long, device=batch.node_features.device)
        z_s = sample_zs_from_zt(self, z_t, s_array)
        z_t = z_s
    return z_t
