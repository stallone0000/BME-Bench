"""Detect the lot boundary and fit a joint robust PCA calibration."""
import numpy as np
import torch


def factors(x):
    scale = np.median(abs(x)) / .6745
    clipped = np.clip(x, -2.5*scale, 2.5*scale)
    u,s,v = np.linalg.svd(clipped,full_matrices=False)
    rank = 5 + np.argmax(s[4:7] / s[5:8])
    for cutoff in [.12,.06,.03]:
        fitted = (u[:,:rank]*s[:rank]) @ v[:rank]
        clipped = fitted + np.clip(x-fitted, -cutoff, cutoff)
        u,s,v = np.linalg.svd(clipped, full_matrices=False)
        rank = 5 + np.argmax(s[4:7] / s[5:8])
    return v[:rank].T


def calibrate(history, monitors, sd):
    log = history.numpy().reshape(128,48)
    tail = factors(log[-48:])
    dist = np.median(abs(log-(log@tail)@tail.T),axis=1)
    cut = min(range(32,81),key=lambda i: i*np.var(dist[:i])+(128-i)*np.var(dist[i:]))
    basis = factors(log[cut:])
    eig,rot = np.linalg.eigh(basis[:24].T @ basis[:24])
    split = (eig > .17) & (eig < .83)
    basis = basis @ rot
    scale = np.tile(np.repeat(sd.numpy(),24),2)
    design = np.tile(basis,(2,1))/scale[:,None]
    data = monitors.numpy().ravel()/scale
    # Huber regression in noise units
    w = np.ones(len(data))
    for _ in range(12):
        z = np.linalg.solve((design.T*w)@design+4*np.eye(len(split)), (design.T*w)@data)
        w = np.minimum(1,1.345/np.maximum(abs(data-design@z),1e-10))
    return torch.from_numpy(np.stack([basis@(z*mask) for mask in (split,~split)]).reshape(2,2,24))
