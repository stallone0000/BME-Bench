"""Local single-target expression model and atlas transfer."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

output_size = 1

class Net(nn.Module):
    def __init__(self,input_size,activef):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 16)
        self.fc3 = nn.Linear(16, output_size)
        self.activef=activef
    def forward(self, x):
        if self.activef=='ReLU':
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
        if self.activef=='sigmoid':
            x = F.sigmoid(self.fc1(x))
            x = F.sigmoid(self.fc2(x))
        if self.activef=='tanh':
            x = F.tanh(self.fc1(x))
            x = F.tanh(self.fc2(x))
        x = self.fc3(x)
        return x

#EWC
def EWC(fisher,params,net):
    params_n = list(net.parameters())
    EWC=0
    i=0
    p=params_n[0]
    cost=(p-params[i])*fisher*(p-params[i])
    EWC=EWC+cost.sum()
    return EWC


def graph(AA):
    eps = 1e-12
    r, t = AA.shape
    adj_matrix = np.zeros((t+r, t+r))
    adj_matrix[:t,-r:]=AA.T
    adj_matrix[-r:,:t]=AA
    A = torch.tensor(adj_matrix, dtype=torch.float64)
    D = torch.diag(A.sum(1))
    degree = A.sum(dim=1)
    degree += eps
    D_sqrt_inv = 1 / degree.sqrt()
    D_sqrt_inv = torch.diag(D_sqrt_inv)
    L = D_sqrt_inv@(D - A)@D_sqrt_inv
    return L


def model(case, change):
    net = Net(len(change), 'ReLU').double()
    with torch.no_grad():
        for p, key in zip(net.parameters(), ('w','b','v','c','u','h')):
            p.copy_(torch.as_tensor(case[key]))
        net.fc1.weight.add_(torch.as_tensor(case['direction'] * change))
    return net.eval()


def penalty(case, change):
    net = model(case, change)
    ref = torch.as_tensor(case['w'])
    diff = net.fc1.weight - ref
    return (EWC(torch.as_tensor(case['precision']), [ref], net)
            + case['smooth'] * torch.trace(diff @ graph(case['motif']) @ diff.T))


# EDIT BELOW

import itertools as _it
import math as _math

_PERMS = np.array([[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]], dtype=np.int64)

def _enum_progs(d, k, limit=256):
    progs = []
    for cols in _it.combinations(range(d), k):
        for signs in _it.product((-1.0, 1.0), repeat=k):
            z = np.zeros(d, dtype=np.float64)
            for ci, si in zip(cols, signs):
                z[ci] = si
            progs.append(z)
            if len(progs) >= limit:
                return np.array(progs, dtype=np.float64)
    return np.array(progs, dtype=np.float64)

def _eval_batch(case, progs, X):
    w, b, v, c, u, h = case["w"], case["b"], case["v"], case["c"], case["u"], case["h"]
    direction = case["direction"]
    base_pre = X @ w.T + b
    nz = np.where(np.any(direction != 0.0, axis=1))[0]
    base_h1 = np.maximum(0.0, base_pre)
    base_h2_pre = base_h1 @ v.T + c
    if len(nz) == 0:
        out = (np.maximum(0.0, base_h2_pre) @ u.T + h)[:, 0]
        return np.broadcast_to(out[None, :], (len(progs), len(X))).copy()
    v_nz = v[:, nz]
    rest = base_h2_pre - base_h1[:, nz] @ v_nz.T
    dir_nz = direction[nz]
    M, N, R = len(progs), len(X), len(nz)
    WD = (progs[:, None, :] * dir_nz[None, :, :]).reshape(M * R, -1)
    delta = (WD @ X.T).reshape(M, R, N).transpose(0, 2, 1)
    h1_nz = np.maximum(0.0, base_pre[None, :, nz] + delta)
    h2 = np.maximum(0.0, rest[None, :, :] + h1_nz @ v_nz.T)
    return (h2 @ u.T + h)[..., 0]

def infer(case):
    d = case["w"].shape[1]
    t = d // 2
    k = int(case["k"])
    progs = _enum_progs(d, k)
    M = len(progs)
    # Prior penalty
    direction = case["direction"]
    precision = case["precision"]
    L = graph(case["motif"]).detach().cpu().numpy()
    diag_ewc = (precision * (direction ** 2)).sum(axis=0)
    Q = np.diag(diag_ewc) + float(case["smooth"]) * ((direction.T @ direction) * L)
    log_p = -0.5 * np.einsum("mi,ij,mj->m", progs, Q, progs)
    # Decoupled single-release likelihood ignoring carryover, switching, and echo
    tf, re, y, cov = case["tf"], case["re"], case["y"], case["cov"]
    load, scatter = case["load"], case["scatter"]
    inv_var = 1.0 / (scatter ** 2)
    n = tf.shape[0]
    for g in range(n):
        mean_re = tf[g] @ load
        best_p = 0
        best_ll = -1e300
        for p in range(6):
            rp = re[g, _PERMS[p]]
            nz = rp != 0.0
            ll = -0.5 * float(np.sum((((rp - mean_re) ** 2) * inv_var[None, :])[nz])) if np.any(nz) else 0.0
            if ll > best_ll:
                best_ll = ll
                best_p = p
        Xg = np.concatenate([tf[g], re[g, _PERMS[best_p]]], axis=1)
        Fm = _eval_batch(case, progs, Xg)  # (M, 3)
        Cinv = np.linalg.inv(cov[g])
        res_p = y[g][None, :] - Fm - case["shift"][g][None, :]
        res_m = y[g][None, :] - Fm + case["shift"][g][None, :]
        d2p = np.einsum("mi,ij,mj->m", res_p, Cinv, res_p)
        d2m = np.einsum("mi,ij,mj->m", res_m, Cinv, res_m)
        log_p += np.maximum(-0.5 * d2p, -0.5 * d2m)
    log_p -= np.max(log_p)
    w_p = np.exp(log_p)
    w_p /= w_p.sum()
    return w_p @ progs
