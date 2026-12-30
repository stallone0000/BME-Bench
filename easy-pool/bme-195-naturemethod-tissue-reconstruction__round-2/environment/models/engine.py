"""Fixed interface for inference and replay."""
from types import SimpleNamespace
import numpy as np
import torch
from models.sampling import NoiseModel, remove_mean_with_mask, iterate_sampling


class Section:
    def __init__(self, data, predict):
        self.predict = predict
        self.max_diffusion_steps = 8
        self.noise_model = NoiseModel(self.max_diffusion_steps)
        self.origin = data['anchor'].mean(0)
        self.anchor = torch.from_numpy(data['anchor'] - self.origin)
        self.features = torch.from_numpy(data['x'].copy())[None]
        self.q = self.features.size(1) - len(self.anchor)
        self.trace = []
        self.seed = int(data['seed'])

    def forward(self, z):
        t = int(z.t_int.item())
        xy = z.positions[0].numpy() + self.origin
        out = np.asarray(self.predict(t, xy.copy()), dtype=np.float64)
        if out.shape != (self.q, 2) or not np.isfinite(out).all() or abs(out).max() > 1.:
            raise ValueError('invalid clean coordinates')
        self.trace.append(out.copy())
        return SimpleNamespace(positions=torch.from_numpy(out - self.origin)[None])

    def run(self):
        mask = torch.ones((1, self.q), dtype=torch.bool)
        noise = torch.randn(1, self.q, 2, dtype=torch.float64,
                            generator=torch.Generator().manual_seed(self.seed))
        start = SimpleNamespace(node_mask=mask, node_features=self.features,
                                t_int=torch.tensor([[self.max_diffusion_steps]]),
                                positions=remove_mean_with_mask(noise, mask))
        end = iterate_sampling(self, start, start)
        return self.trace, end.positions[0].numpy() + self.origin


def inputs(data, t, state, captures):
    n = len(data['x'])
    return SimpleNamespace(node_features=torch.from_numpy(data['x'].copy())[None],
                           node_mask=torch.ones((1, n), dtype=torch.bool),
                           diffusion_time=torch.tensor([[t / 8]], dtype=torch.float64),
                           positions=torch.from_numpy(np.vstack((data['anchor'], state)))[None],
                           t=t, captures=captures)
