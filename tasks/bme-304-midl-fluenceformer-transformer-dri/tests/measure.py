import numpy as np
import torch
from losses import corr_loss


def measure(args, ref, truth, pred):
    A, _, _, ptv, organ, *_ = args
    if not (
        type(pred) is np.ndarray
        and pred.shape == ref.shape
        and pred.dtype in (np.float32, np.float64)
        and np.isfinite(pred).all()
        and pred.min() >= 0
        and pred.max() <= 4
    ):
        raise ValueError("invalid fluence")
    pred = pred.astype(float)
    err = pred - ref
    dose = (A @ pred.ravel()).reshape(truth.shape)

    def dvh(mask, p):
        return abs(np.quantile(dose[mask], p) - np.quantile(truth[mask], p))

    def energy(f):
        return f.sum(axis=(1, 2)) * 25

    def edges(f):
        return sum(abs(np.diff(f, axis=k)).sum() for k in [1, 2])

    return np.array(
        [
            np.sqrt(np.sum(err**2) / np.sum(ref**2)),
            edges(err) / edges(ref),
            corr_loss(torch.tensor(pred.copy()), torch.tensor(ref.copy())).item(),
            np.mean(abs(energy(err)) / energy(ref)),
            np.sqrt(np.mean((dose[truth > 0] - truth[truth > 0]) ** 2)),
            np.mean(abs(np.sort(dose[ptv]) - np.sort(truth[ptv]))),
            dvh(ptv, 0.05),
            dvh(organ, 0.98),
        ]
    )
