"""Frozen prior and acquisition protocol."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import FlowNet
from path import ICPlan

torch.manual_seed(631)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Sampler:
    def __init__(self):
        self.model = FlowNet(8,2,1,64,3,4,2.,.25,2,False).eval()
        weights = np.load(Path(__file__).with_name('prior.npy'))
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), self.model.parameters())
        self.path = ICPlan()

    @torch.no_grad()
    def advance(self, x, mask, stage, token, scale):
        field = torch.tensor(x[:,None],dtype=torch.float32)
        n = x.shape[-1]
        tile = F.unfold(field,8,padding=4,stride=4).transpose(1,2).reshape(-1,1,8,8)
        center = tile.mean((2,3),keepdim=True)
        t = torch.full((len(tile),), (0.72,0.83,0.91,0.965)[stage])
        z = self.path.compute_mu_t(t, torch.zeros_like(tile), (tile-center)/.18)
        labels = torch.full((len(tile),), token, dtype=torch.long)
        guided = self.model.forward_with_cfg(z.repeat(2,1,1,1),t.repeat(2),
                     torch.cat((labels,torch.full_like(labels,2))),scale)[:len(tile)]
        score = self.path.get_score_from_velocity(guided,z,t)
        dt = self.path.compute_sigma_t(t)[0][:,None,None,None]
        mean_x = z + dt * (guided + .5*dt*score)
        tiles = (center + .18*mean_x).reshape(2,-1,64).transpose(1,2)
        merged = F.fold(tiles,(n,n),8,padding=4,stride=4)[:,0]/4
        return np.clip(merged.numpy().astype(float),0.,2.5)*mask
