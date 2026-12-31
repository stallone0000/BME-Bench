"""Frozen regional readout for contrast series."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dictionary import SparseMetadataEncoder
from fusion import SliceFeatureFusion, BiDirectionalCrossModalAttentionFusionV2
from heads import MultiTaskHead


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.regional = nn.Linear(5, 16)
        self.visual = SliceFeatureFusion(16, 16, 2)
        self.header = SparseMetadataEncoder(3, 12, 24, 16, reduce=False, learn_missing_emb=True)
        self.joint = BiDirectionalCrossModalAttentionFusionV2(16, 16, 16, 16, 2)
        self.head = MultiTaskHead(16, {"phase": 4})

    def forward(self, pixels, tags):
        # B x stations x tissues x rows x columns
        signal = pixels.mean((-2, -1)).clamp_min(1).log()
        features = torch.cat((signal[..., :1] - 6, signal[..., 1:] - signal[..., :1]), -1)
        image = self.visual(self.regional(features))
        code = self.header(tags.contiguous())
        joint = self.joint(image, code)
        return joint, self.head(joint)[0]


def load():
    model = Readout()
    vec = np.loadtxt(Path(__file__).with_name('calibration.txt'), dtype=np.float32)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(vec), model.parameters())
    return model.eval().requires_grad_(False)


@torch.no_grad()
def recover(model, pixels, tags):
    shape = tags.shape[:-1]
    _, logits = model(torch.from_numpy(pixels.reshape(-1, 1, 5, 5, 5)),
                      torch.from_numpy(tags.reshape(-1, 1, 3)))
    logits = logits.numpy().reshape(*shape, 4)
    trust, context = model.header.evidence(pixels, tags, logits)
    assignment = model.joint.assemble(pixels, tags, logits, trust, context)
    return trust, assignment
