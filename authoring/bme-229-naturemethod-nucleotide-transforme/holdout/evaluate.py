import torch
import numpy as np


def measurements(p, ids, bias):
    out = p.model(p.tokens, ids, bias)
    features = torch.zeros(len(p.tokens[0]), len(p.intervals), dtype=torch.float64)
    i = 0
    for t, code in enumerate(p.tokens[0, 1:].tolist(), 1):
        j = i + (6 if 3 <= code < 4099 else 1)
        for k, (a, b) in enumerate(p.intervals):
            features[t, k] = (i < b and j > a)
        i = j
    assert i == len(p.dna)
    maps = torch.stack([out[f'attention_map_{l}'] for l in (1, 2)])
    z = out['embeddings']
    diff = (z[1:] - z[:1])[p.tokens[1:] != 2]
    mass = maps @ (features if ids is None else features[ids])
    return z, diff, mass, out['logits'], torch.stack((z[0].mean(0), z[1:].mean((0,1)))), torch.stack(
        (mass[:,0].mean((1,2)), mass[:,1:].mean((1,2,3))))


def score(p, ids, bias):
    assert type(ids) is torch.Tensor and ids.dtype == torch.long
    assert type(bias) is torch.Tensor and bias.dtype == torch.float64
    assert ids.shape == (p.capacity,) and bias.shape == (2, 3, p.capacity)
    assert ids[0] == 0 and ids[-1] < p.tokens.shape[1] and (ids.diff() > 0).all()
    assert torch.isfinite(bias).all() and bias.abs().max() <= 5
    dense = measurements(p, None, (None, None))
    sparse = measurements(p, ids, bias)
    errors = np.array([(a-b).square().mean().sqrt().item() for a,b in zip(dense, sparse)])
    # Joint error on withheld outputs and their unmasked context.
    errors[3] = (errors[3] + errors[1]) * 0.5
    return errors
