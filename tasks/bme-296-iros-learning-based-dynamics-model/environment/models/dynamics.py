import torch
from torch import nn
from .plant import Drive


class Dynamics(nn.Module):
    """Stateful or explicit-state residual dynamics, in physical units."""
    def __init__(self):
        super().__init__()
        self.drive = Drive()
        self._dynamics = Transmission()
        self.h = None

    def forward(self, input, h):
        obs, u, load = input.split([30, 9, 1], dim=1)
        lv, new_h = self.drive.advance(obs[:, :18], u, h)
        q = obs[:, 18:24]
        dq = self._dynamics(obs, lv, new_h, load)
        denormed_prediction = torch.cat([lv - obs[:, :18], dq, q - obs[:, 24:]], 1)
        prediction = denormed_prediction + input[:, :30]
        return prediction, new_h

    def recur_forward(self, input):
        prediction, new_h = self.forward(input, self.h)
        self.h = new_h
        return prediction


# EDIT BELOW
class Transmission(nn.Module):
    def fit(self, observations, commands, loads, memory):
        """Calibrate in place before deployment."""
        pass

    def forward(self, obs, lv, new_h, load):
        """Predict six increments in marker bend coordinates."""
        return torch.zeros_like(obs[:, 18:24])
