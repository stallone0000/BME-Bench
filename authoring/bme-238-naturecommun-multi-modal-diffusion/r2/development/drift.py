"""Synthetic paired technical controls in the two encoder coordinate systems."""
import numpy as np
import torch

# Two distinct biological panels within each instrument stratum.
REGIMES = (
    ("balanced",       (0, 6), (3,1,1), (.020,.020), .045),
    ("shallow_R",      (1, 2), (2,2,1), (.029,.016), .055),
    ("variable_A",     (3, 4), (2,1,2), (.016,.029), .060),
    ("shared_shift",   (5, 7), (4,1,1), (.023,.023), .055),
    ("private_shift",  (8, 9), (2,2,2), (.022,.022), .070),
    ("mixed_stress", (10, 11), (3,2,2), (.027,.027), .075),
)


def acquire(rng, panel, clean):
    _, _, dims, noise, artifact = next(reg for reg in REGIMES if panel in reg[1])
    common, r, a = dims
    rank = sum(dims)

    def basis():
        u = np.linalg.qr(rng.normal(size=(24, common+r)))[0]
        v = np.linalg.qr(rng.normal(size=(24, common+a)))[0]
        b = np.zeros((48, rank))
        share = rng.uniform(.35, .65, common)
        b[:24, :common] = u[:, :common]*np.sqrt(share)
        b[24:, :common] = v[:, :common]*np.sqrt(1-share)
        b[:24, common:common+r] = u[:, common:]
        b[24:, common+r:] = v[:, common:]
        return b

    current = basis()
    history = rng.normal(0, .52, (128, rank))
    cut = rng.integers(32, 81)
    log = np.vstack((history[:cut] @ basis().T, history[cut:] @ current.T))
    log += rng.normal(0, .006, log.shape)
    coeff = rng.normal(0, .52, rank)
    parts = np.stack((current[:, :common] @ coeff[:common],
                      current[:, common:] @ coeff[common:]))
    offset = parts.sum(0)
    witnesses = offset + rng.normal(size=(2, 48))*np.repeat(noise,24)
    for x in (log, witnesses):
        hit = rng.random(x.shape) < (artifact + .08 if x is log else artifact)
        x[hit] += rng.normal(0, .43, hit.sum())
    return (clean + torch.from_numpy(offset.reshape(2,24)),
            torch.from_numpy(log.reshape(128,2,24)),
            torch.from_numpy(witnesses.reshape(2,2,24)),
            torch.from_numpy(np.array(noise)),
            torch.from_numpy(parts.reshape(2,2,24)))
