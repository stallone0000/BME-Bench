"""Frozen codec adapters."""
import numpy as np
import torch
from gaussian_diffusion import GaussianDiffusion, ModelMeanType, ModelVarType, LossType


def schedule():
    return GaussianDiffusion(betas=np.linspace(0.0001, 0.02, 1000),
                             model_mean_type=ModelMeanType.EPSILON,
                             model_var_type=ModelVarType.FIXED_SMALL,
                             loss_type=LossType.MSE)


def reverse(process, x, t, eps):
    # A recording is a single batch element.
    return process.p_mean_variance(lambda *_: torch.from_numpy(eps[None]),
                                   torch.from_numpy(x[None]), torch.tensor([t]),
                                   clip_denoised=False)["pred_xstart"][0].numpy()
