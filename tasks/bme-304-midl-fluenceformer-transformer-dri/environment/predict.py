# Modified for projected slices and batched CPU inference. SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
import torch.nn.functional as F
from network import FieldNet


def deg2vec(deg: float):
    rad = np.deg2rad(deg)
    return np.sin(rad), np.cos(rad)


def channels(anatomy, angles):
    anatomy_t = torch.from_numpy(anatomy.astype(np.float32))
    H, W = anatomy.shape[-2:]
    frames = []
    for b in range(9):
        sin_v, cos_v = deg2vec(angles[b])
        geo = torch.zeros((2, H, W), dtype=torch.float32)
        geo[0] = sin_v
        geo[1] = cos_v
        frames.append(torch.cat([anatomy_t[b], geo], dim=0))
    return torch.stack(frames)


def predict_patient_9_fluences(anatomy, angles):
    model = FieldNet(5, 1, 8)
    weights = np.fromfile("/workspace/field.f32", dtype="<f4")
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), model.parameters())
    model.eval()
    with torch.no_grad():
        return F.relu(model(channels(anatomy, angles)))[:, 0].numpy().astype(float)
