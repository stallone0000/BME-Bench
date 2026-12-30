import numpy as np
import torch


def metrics(model, x, mask, y):
    if not np.isfinite(y).all() or np.max(np.abs(y))>12:
        raise ValueError("invalid voltage")
    if not np.array_equal(x[~mask],y[~mask]):
        raise ValueError("changed intact samples")
    d = y.astype('d')-x
    spectrum = np.fft.rfft(d,axis=-1)
    spectrum[...,:32] = 0
    spectrum[...,121:] = 0
    rhythm = np.fft.irfft(spectrum,axis=-1)
    codes, weights = model(torch.from_numpy(x))
    recovered, _ = model(torch.from_numpy(y))
    alignment = torch.stack([(u.double()-v).abs().mean((1,2,3))
                             for u,v in zip(codes,recovered)],1)
    return np.array([
        np.mean(np.abs(d[mask])),
        np.mean(np.abs(np.diff(d,axis=-1))),
        np.mean(np.abs(rhythm)),
        np.mean(np.abs(d.reshape(-1,50)).max(-1)),
        (alignment*weights.double()).sum(1).mean().item()
    ])
