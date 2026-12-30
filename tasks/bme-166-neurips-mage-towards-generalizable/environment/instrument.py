"""Frozen acquisition and readout modules."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from backbone import MultiScalePatchEmbedding, ChannelTimeSignalEncoder, SignalAggregator

SCALES = [50, 100, 200]


class Instrument(nn.Module):
    def __init__(self, length):
        super().__init__()
        self.patch_embed = MultiScalePatchEmbedding(length, 19, SCALES, 64)
        self.encoder = ChannelTimeSignalEncoder(3, 6, 64, 4, no_inter_attn=True)
        self.aggregator = SignalAggregator(length, 19, SCALES, hidden_dim=32, freq_dim=16)
        root = Path(__file__).parent
        state = {}
        with (root / 'frozen.bin').open('rb') as stream:
            for key, dtype, shape in json.loads((root / 'layout.json').read_text()):
                arr = np.fromfile(stream, dtype, int(np.prod(shape))).reshape(shape)
                state[key] = torch.from_numpy(arr)
        self.load_state_dict(state)
        self.requires_grad_(False)
        self.eval()

    def forward(self, signal):
        patches = self.patch_embed(signal)
        codes, _ = self.encoder(patches)
        weights, _ = self.aggregator(signal)
        return codes, weights
