"""CPU inference core. Fixed-width sensor windows. See LICENSE."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from network import Backbone


class Engine(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = 'cpu'
        config_diff = dict(channels=48, layers=2, nheads=4,
                           diffusion_embedding_dim=48, num_steps=50,
                           beta_start=0.0001, beta_end=0.5, schedule="quad")
        self.diffmodel = Backbone(config_diff, self.device, 256, 1)
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )
        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)
        self.register_buffer('alpha_torch', alpha_torch)
        raw = np.fromfile(Path(__file__).with_name('weights.bin'), '<f4')
        pos = 0
        for v in self.diffmodel.state_dict().values():
            end = pos + v.numel()
            v.copy_(torch.from_numpy(raw[pos:end]).view_as(v))
            pos = end
        if pos != raw.size:
            raise ValueError('weight layout')
        self.eval()

    def generate(self, packet):
        """Return the calibrated paths, one bank per candidate."""
        raise NotImplementedError('implement mixed-condition inference')

    def start(self, packet):
        """Reset the device and return the path bank for this deployment."""
        raise NotImplementedError('initialize stream')

    def step(self, y, symbols):
        """Consume one simultaneous frame. Return joint mass and reserve-policy loss forecast."""
        raise NotImplementedError('process frame')
