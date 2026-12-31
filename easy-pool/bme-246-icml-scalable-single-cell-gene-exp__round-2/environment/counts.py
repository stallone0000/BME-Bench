from collections.abc import Callable

import torch
import torch.nn as nn


def log_nb_positive(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
    eps: float = 1e-8,
    log_fn: Callable[[torch.Tensor], torch.Tensor] = torch.log,
    lgamma_fn: Callable[[torch.Tensor], torch.Tensor] = torch.lgamma,
) -> torch.Tensor:
    """Log likelihood (scalar) of a minibatch according to a nb model.

    Parameters
    ----------
    x
        data
    mu
        mean of the negative binomial (has to be positive support) (shape: minibatch x vars)
    theta
        inverse dispersion parameter (has to be positive support) (shape: minibatch x vars)
    eps
        numerical stability constant
    log_fn
        log function
    lgamma_fn
        log gamma function
    """
    log = log_fn
    lgamma = lgamma_fn
    log_theta_mu_eps = log(theta + mu + eps)
    res = (
        theta * (log(theta + eps) - log_theta_mu_eps)
        + x * (log(mu + eps) - log_theta_mu_eps)
        + lgamma(x + theta)
        - lgamma(theta)
        - lgamma(x + 1)
    )

    return res


class NegativeBinomialTransformerLayer(nn.Module):
    def __init__(
        self,
        *,
        n_genes: int,
        shared_theta: bool = False,
        n_embed: int | None = None,
        norm_layer: str = "layernorm",
        layernorm_eps: float = 1e-8,
        eps_: float = 1e-6,
        t: float = 1.0,
    ):
        super().__init__()
        self.shared_theta = shared_theta

        if shared_theta:
            self.theta = nn.Embedding(n_genes + 1, 1)
            torch.nn.init.ones_(self.theta.weight)
            self.params = nn.Linear(n_embed, 1, bias=True)
        else:
            self.theta = None
            self.params = nn.Linear(n_embed, 2, bias=True)

        self.eps_ = eps_
        self.t = t

    def forward(
        self,
        counts: torch.Tensor,
        genes: torch.Tensor,
        library_size: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.theta, nn.Embedding):
            mu = self.params(counts)
            theta = self.theta(genes.long())
        else:
            params = self.params(counts)
            mu, theta = torch.chunk(params, 2, dim=-1)
        mu, theta = mu.squeeze(-1), torch.exp(theta).squeeze(-1)
        mu = nn.functional.softmax(mu / self.t, dim=1) * library_size
        return mu, theta
