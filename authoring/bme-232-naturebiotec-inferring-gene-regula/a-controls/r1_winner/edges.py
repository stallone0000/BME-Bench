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


@lru_cache(maxsize=8)
def _coalitions(d):
    codes = np.arange(1 << d)
    bits = 1 << np.arange(d)
    mask = (codes[:, None] & bits) != 0
    size = mask.sum(axis=1)
    weight = np.array([1 / (d * comb(d - 1, s)) for s in range(d)])
    coefficients = np.where(mask, weight[np.maximum(0, size - 1)][:, None],
                            -weight[np.minimum(d - 1, size)][:, None])
    return torch.from_numpy(mask), torch.from_numpy(coefficients)


def contributions(net, query):
    """Average signed marginal changes over all feature orders."""
    mask, coefficients = _coalitions(query.shape[1])
    with torch.no_grad():
        profiles = torch.from_numpy(query)[:, None, :] * mask
        response = net(profiles).squeeze(-1)
        # Removing the empty-coalition value improves numerical cancellation.
        return ((response - response[:, :1]) @ coefficients).numpy()
