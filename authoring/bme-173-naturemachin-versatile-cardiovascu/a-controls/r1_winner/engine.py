"""CPU inference core. Fixed-width sensor windows. See LICENSE."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from network import Backbone
from telemetry import TelemetryFilter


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
        self.diffmodel.eval()
        target = packet['target']
        channels = packet['channels']
        atlas = packet['atlas']
        probes = packet['probe']
        candidates, probe_count = len(atlas), len(probes)
        restoring = target in channels
        mode = 3 if restoring else target

        slots = torch.zeros((candidates, probe_count, 4, 64), dtype=torch.float32)
        for source, channel in enumerate(channels):
            condition = torch.tensor(atlas[:, source], dtype=torch.float32)
            if channel == target:
                condition[:, packet['gap']] = -2.5
            slots[:, :, channel, :] = condition[:, None, :]

        slot_ids = np.repeat(np.arange(4), 64)
        allowed = (slot_ids[:, None] == slot_ids) | np.isin(slot_ids, channels)
        mask = torch.from_numpy(~allowed)
        paths = np.empty((candidates, probe_count, 7, 64), dtype=np.float32)
        paths[:, :, 0] = probes
        state = torch.tensor(probes).repeat(candidates, 1)
        windows = slots.view(-1, 4, 64)
        levels = (48, 40, 32, 24, 16, 8, 0)
        for i, (current, following) in enumerate(zip(levels, levels[1:])):
            windows[:, mode, :] = state
            clean = self.diffmodel(windows.view(-1, 1, 256),
                                   torch.tensor([current], dtype=torch.long),
                                   mask, mode, target)[:, 0]
            noise = (state - np.sqrt(self.alpha[current]) * clean) / np.sqrt(
                1 - self.alpha[current]
            )
            state = np.sqrt(self.alpha[following]) * clean + np.sqrt(
                1 - self.alpha[following]
            ) * noise
            paths[:, :, i + 1] = state.reshape(candidates, probe_count, 64).numpy()
        return paths

    def start(self, packet):
        """Reset the device and return the path bank for this deployment."""
        paths = self.generate(packet)
        waveform = paths[:, :, -1].astype(np.float64)
        target_channel = np.flatnonzero(packet['channels'] == packet['target'])
        if target_channel.size:
            known = ~packet['gap']
            waveform[:, :, known] = packet['atlas'][:, target_channel[0], known][:, None]
        self._stream = TelemetryFilter(packet, waveform)
        return paths

    def step(self, y, symbols):
        """Consume one simultaneous frame. Return joint mass and forecast."""
        return self._stream.step(y, symbols)
