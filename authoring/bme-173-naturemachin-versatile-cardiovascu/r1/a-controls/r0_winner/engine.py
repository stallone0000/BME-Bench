"""CPU inference core. Fixed-width sensor windows. See LICENSE."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from network import Backbone
from telemetry import infer_mass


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

    @torch.inference_mode()
    def generate(self, packet):
        """Return the calibrated paths, one bank per candidate."""
        target = packet['target']
        channels = packet['channels']
        atlas = torch.as_tensor(packet['atlas'], dtype=torch.float32)
        probes = torch.as_tensor(packet['probe'], dtype=torch.float32)
        candidates, probe_count = len(atlas), len(probes)
        mode = 3 if target in channels else target

        slots = torch.zeros(candidates, probe_count, 4, 64, dtype=torch.float32)
        for column, channel in enumerate(channels):
            slots[:, :, channel] = atlas[:, None, column]
        if mode == 3:
            slots[:, :, target, packet['gap']] = -2.5
        slots[:, :, mode] = probes

        slot_ids = torch.arange(4).repeat_interleave(64)
        condition_keys = torch.isin(slot_ids, torch.as_tensor(channels))
        mask = ~((slot_ids[:, None] == slot_ids[None, :]) | condition_keys[None, :])

        batch = candidates * probe_count
        windows = slots.view(batch, 1, 256)
        state = slots.view(batch, 4, 64)[:, mode]
        paths = torch.empty(batch, 7, 64, dtype=torch.float32)
        paths[:, 0] = state

        levels = (48, 40, 32, 24, 16, 8, 0)
        signal = np.sqrt(self.alpha)
        noise = np.sqrt(1 - self.alpha)
        for step, (current, following) in enumerate(zip(levels, levels[1:]), 1):
            level = torch.tensor([current], dtype=torch.long)
            clean = self.diffmodel(windows, level, mask, mode, target)[:, 0]
            residual = (state - signal[current] * clean) / noise[current]
            state.copy_(signal[following] * clean + noise[following] * residual)
            paths[:, step] = state

        return paths.view(candidates, probe_count, 7, 64).numpy()

    def reconstruct(self, packet):
        """Return the beat probabilities and the target path bank."""
        return infer_mass(packet), self.generate(packet)
