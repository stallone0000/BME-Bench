import numpy as np
import torch

def past_context(X, k):
    """Stack frames t-k ... t within each segment: (N, T, d) -> (N * T, d * (k + 1)).

    The first k frames of a segment repeat its frame 0, so no frame looks ahead and no
    frame reaches into another segment.
    """
    N, T, d = X.shape
    if k == 0:
        return X.reshape(-1, d)
    padded = np.pad(X, ((0, 0), (k, 0), (0, 0)), mode='edge')
    stacked = np.concatenate([padded[:, i:i + T, :] for i in range(k + 1)], axis=-1)
    return stacked.reshape(-1, d * (k + 1))


def r2_axes(pred, target):
    """R2 of each velocity axis, computed as in compute_r2_per_axis."""
    p, t = torch.from_numpy(pred).float(), torch.from_numpy(target).float()
    out = []
    for i in range(t.shape[-1]):
        ss_res = torch.sum((t[:, i] - p[:, i]) ** 2)
        ss_tot = torch.sum((t[:, i] - t[:, i].mean()) ** 2)
        out.append((1 - ss_res / (ss_tot + 1e-8)).item())
    return out


# EDIT BELOW
class Readout:
    def __init__(self, calibration, velocity, batch):
        pass

    def step(self, restored, embedding):
        return np.zeros((len(restored), 2))
