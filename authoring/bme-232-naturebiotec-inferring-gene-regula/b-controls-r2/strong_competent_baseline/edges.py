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

import math as _math
_SHAP_CACHE = {}

def _shap_tables(d):
    if d not in _SHAP_CACHE:
        n_sub = 1 << d
        bits = ((np.arange(n_sub, dtype=np.int64)[:, None] >> np.arange(d, dtype=np.int64)[None, :]) & 1)
        sizes = bits.sum(axis=1)
        fact = [_math.factorial(i) for i in range(d + 1)]
        w_add = np.array([fact[s] * fact[d - s - 1] / fact[d] for s in range(d)], dtype=np.float64)
        idx0, idx1, wts = [], [], []
        for j in range(d):
            m0 = np.where(bits[:, j] == 0)[0]
            idx0.append(m0)
            idx1.append(m0 | (1 << j))
            wts.append(w_add[sizes[m0]])
        _SHAP_CACHE[d] = (bits.astype(np.float64), idx0, idx1, wts)
    return _SHAP_CACHE[d]

def contributions(net, query):
    q = np.asarray(query, dtype=np.float64)
    Q, d = q.shape
    w = net.fc1.weight.detach().cpu().numpy()
    b = net.fc1.bias.detach().cpu().numpy()
    v = net.fc2.weight.detach().cpu().numpy()
    c = net.fc2.bias.detach().cpu().numpy()
    u = net.fc3.weight.detach().cpu().numpy()
    h = net.fc3.bias.detach().cpu().numpy()
    bits, idx0, idx1, wts = _shap_tables(d)
    X = (q[:, None, :] * bits[None, :, :]).reshape(-1, d)
    h1 = np.maximum(0.0, X @ w.T + b)
    h2 = np.maximum(0.0, h1 @ v.T + c)
    out = (h2 @ u.T + h).reshape(Q, -1)
    phi = np.empty((Q, d), dtype=np.float64)
    for j in range(d):
        phi[:, j] = (out[:, idx1[j]] - out[:, idx0[j]]) @ wts[j]
    return phi
