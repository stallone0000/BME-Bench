# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import torch
from torch import nn
from readout import Fusion
import preprocess


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = Fusion()

    @torch.inference_mode()
    def forward(self, wrist, witness, noise):
        clean = preprocess.restore(wrist, witness, noise)
        # Complete the aligned views and frozen inference.
        raise NotImplementedError
