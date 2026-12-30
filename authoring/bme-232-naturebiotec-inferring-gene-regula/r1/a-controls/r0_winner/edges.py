"""Binding and target-specific edge extraction."""
import numpy as np

def cosine_similarity_0(X):
    A=X.T/((X**2).sum(axis=1)**(1/2)+((X**2).sum(axis=1)**(1/2)).mean()/1000000)
    return np.dot(A.T,A)


def network(net, AA0, t):
    temps = list(net.parameters())[0]
    corr_matrix = cosine_similarity_0(temps.detach().numpy().T)
    corr_matrix = corr_matrix[:t,t:]
    temps=np.abs(AA0).mean(axis=0)
    zscored_arr = np.nan_to_num(temps, nan=0.0)
    return corr_matrix, zscored_arr[:t], zscored_arr[t:]


# EDIT BELOW
from functools import lru_cache
from math import comb

import torch


@lru_cache(maxsize=None)
def _coalitions(d):
    subset = np.arange(1 << d)
    bits = 1 << np.arange(d)
    mask = (subset[:, None] & bits) != 0
    cardinality = mask.sum(axis=1)
    weight = np.array([1 / (d * comb(d - 1, size)) for size in range(d)])
    # Positive coefficients are for coalitions after the feature joins.
    coefficients = np.where(mask, 1., -1.) * weight[cardinality[:, None] - mask]
    return mask, coefficients


def contributions(net, query):
    """Average each signed marginal response over all feature orders."""
    d = query.shape[1]
    mask, coefficients = _coalitions(d)
    profiles = (query[:, None, :] * mask).reshape(-1, d)
    with torch.no_grad():
        output = net(torch.from_numpy(profiles)).numpy().reshape(len(query), -1)
    return (output - output[:, :1]) @ coefficients
