from pathlib import Path
import numpy as np
import torch
from network import MLPModel
from diffusion import GaussianDiffusion, ModelMeanType, ModelVarType


def load():
    torch.manual_seed(11)
    torch.set_num_threads(2)
    model = MLPModel(24, 24, 2, hidden_sizes=96, time_pos_dim=96,
                     time_embed_dim=96, use_encoder=True)
    with np.load(Path(__file__).with_name('frozen.npz')) as state:
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in state})
    cumulative = np.cumprod(1 - np.linspace(.001, .01, 500))[::40]
    clock = GaussianDiffusion(
        betas=1-cumulative/np.r_[1., cumulative[:-1]],
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.FIXED_LARGE, loss_type=None)
    return model.eval(), clock


@torch.no_grad()
def run(model, clock, batch):
    start = torch.from_numpy(batch['start']).flatten(0, 1)
    finish = torch.from_numpy(batch['finish']).flatten(0, 1)
    codes = model.encoder.trajectory_codes(start, finish, 11)
    profiles = clock.atlas(model, start, codes)
    profiles = profiles.numpy().reshape(len(start)//3, 3, 11, 24).astype('float64')
    cell, capture = clock.resolve(profiles.copy(), batch)
    return profiles, cell, capture
