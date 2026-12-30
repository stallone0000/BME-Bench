"""Standalone cine decoder and projector, disconnected from the mesh pipeline."""
import numpy as np
from scipy.spatial import cKDTree


def reconstruct(x, phase, basis, period, quality, normal, distance, weight):
    a = np.concatenate([np.zeros_like(phase[:1]),phase])
    delta = np.diff(a,axis=0)
    raw = np.cumsum((delta - delta.round())*period,axis=0)
    d,i = cKDTree(x[:phase.shape[1]]).query(x,k=28)
    w = quality[:,i]**2 * np.exp(-(d/9)**2)[None,:,:,None]
    y = (w*raw[:,i]).sum(2) / w.sum(2).clip(1e-8)
    u = y@basis
    residual = distance - (u*normal).sum(-1)
    return u + (weight*residual)[...,None]*normal
