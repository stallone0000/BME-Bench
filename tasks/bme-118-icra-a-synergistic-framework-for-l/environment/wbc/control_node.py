"""Closed-loop drive interface."""
import numpy as np

from .runtime import Firmware, LIMIT


def downsample(P, m=10):
    idx = np.linspace(0, P.shape[0] - 1, m + 1).round().astype(int)[1:]
    return P[idx]


class Controller:
    def __init__(self, robot):
        self.robot = robot
        self.center = np.zeros(9)
        self.range = LIMIT.copy()
        self.firmware = Firmware()

    def forward(self, frame, body):
        drive = self.firmware.drive(frame, body, downsample(body))
        return self.advance(frame, body, drive)

    def advance(self, frame, body, drive):
        return np.clip(frame.command + drive, -self.range, self.range) - frame.command - drive
