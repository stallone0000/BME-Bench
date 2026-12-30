"""Joint robust estimation of the present technical offset."""
import numpy as np
import torch


def subspace(x):
    # Separate sparse impulses from the background using successively
    # finer clipping. Early shrinkage keeps isolated spikes out of the basis.
    fit = np.zeros_like(x)
    for limit in (.32, .24, .17, .12, .08, .05, .032, .020, .016, .016, .016, .016, .016, .016):
        z = fit + np.clip(x-fit, -limit, limit)
        u, s, v = np.linalg.svd(z, full_matrices=False)
        k = 5 + np.argmax(s[4:7]/s[5:8])
        fit = (u[:,:k] * np.maximum(0,s[:k]-max(0,limit-.032)*3)) @ v[:k]
    # Refit using only observations consistent with the noise floor.
    for _ in range(5):
        z = np.where(abs(x-fit)<.020, x, fit)
        u, s, v = np.linalg.svd(z, full_matrices=False)
        fit = (u[:,:k] * s[:k]) @ v[:k]
    return v[:k].T


def calibrate(history, monitors, sd):
    log = history.numpy().reshape(-1,48)
    b = subspace(log[-48:])
    resid = log - (log @ b) @ b.T
    # Compare a robust row loss before and after a possible change.
    loss = np.minimum(abs(resid),.12).mean(axis=1)
    split = np.arange(32,81)
    sums = loss.cumsum()[split-1]
    start = split[np.argmax(sums**2/split+(loss.sum()-sums)**2/(128-split))]
    b = subspace(log[start:])
    # Diagonalize the fraction of energy in the RNA portion. Private
    # directions cluster at 0 or 1 even under arbitrary factor rotations.
    energy, rot = np.linalg.eigh(b[:24].T @ b[:24])
    shared = (energy > .16) & (energy < .84)
    b = b @ rot
    # Project private directions back onto their own assay.
    b[:24, energy < .16] = 0
    b[24:, energy > .84] = 0
    y = monitors.numpy().reshape(-1)
    sigma = np.tile(np.repeat(sd.numpy(),24),2)
    x = np.tile(b,(2,1))
    coef = np.zeros(b.shape[1])
    for width in (8,5,3,2.5,2.5,2.5,2.5,2.5):
        e = (y-x@coef)/sigma
        w = 1/(sigma**2 * (1+(e/width)**4))
        coef = np.linalg.solve((x.T*w)@x + 4*np.eye(len(coef)), (x.T*w)@y)
    result = np.stack((b@(coef*shared), b@(coef*~shared)))
    return torch.from_numpy(result.reshape(2,2,24))
