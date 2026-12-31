import numpy as np
import torch
from diffusion import Diffusion, PETNoiseModulator

def make_beta_schedule(n_timestep=1000, linear_start=1e-4, linear_end=2e-2):
    betas = (
        torch.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float64) ** 2
    )
    return betas.numpy()


class MedicalRunner:
    def __init__(self):
        betas = make_beta_schedule(n_timestep=200, linear_end=0.35 / 200)
        betas = np.concatenate([betas[:100], np.flip(betas[:100])])
        self.diffusion = Diffusion(betas, "cpu")

    def compute_pred_x0(self, step, xt, net_out, clip_denoise=False):
        """Given network output, recover x0. This should be the inverse of Eq 12"""
        std_fwd = self.diffusion.get_std_fwd(step, xdim=xt.shape[1:])
        pred_x0 = xt - std_fwd * net_out
        if clip_denoise: 
            pred_x0.clamp_(-1., 1.)
        return pred_x0

    def predict(self, clean, x1, pet, body, scale, table, step, xt, sigma):
        """Return the standardized endpoint residual."""
        raise NotImplementedError


def modulation(pet, region, organs):
    """Fixed phantom calibration for the spatial noise encoder."""
    with torch.no_grad():
        net = PETNoiseModulator(hidden_ch=16, min_scale=.2, max_scale=2.,
                                num_body_parts=5, num_organs=4, semantic_embed_dim=4)
        for p in net.parameters():
            p.zero_()
        for i in (0, 3):
            net.encoder[i].weight[0, 0, 1, 1] = 1
            net.encoder[i + 1].weight.fill_(1)
        net.body_part_embed.weight[:, 0] = torch.linspace(-.4, .6, 6)
        net.organ_proj.weight[0] = torch.tensor([.3, -.3, .2, -.2])
        net.semantic_mlp[0].weight[0, [0, 4]] = 1
        net.semantic_mlp[2].weight[0, 0] = 1
        net.semantic_scale.bias[0] = 1
        net.semantic_shift.weight[0, 0] = 1
        net.head[0].weight[0, 0, 1, 1] = 1
        net.head[1].weight.fill_(1)
        net.head[3].weight[0, 0, 0, 0] = .75
        net.head[3].bias.fill_(-.62)
        return net(pet, region, organs)
