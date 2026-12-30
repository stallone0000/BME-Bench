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

def _enum_progs(d, k, case):
    total = _math.comb(d, k) * (1 << k)
    if total <= 96:
        progs = []
        for cols in _it.combinations(range(d), k):
            for signs in _it.product((-1.0, 1.0), repeat=k):
                z = np.zeros(d, dtype=np.float64)
                for ci, si in zip(cols, signs):
                    z[ci] = si
                progs.append(z)
        return np.array(progs, dtype=np.float64)
    # Bounded top-K by diagonal EWC for huge boundary (d=11, k=4)
    diag = (case["precision"] * (case["direction"] ** 2)).sum(axis=0)
    order = np.argsort(diag)[:min(d, k + 3)]
    progs = []
    for cols in _it.combinations(order.tolist(), k):
        for signs in _it.product((-1.0, 1.0), repeat=k):
            z = np.zeros(d, dtype=np.float64)
            for ci, si in zip(cols, signs):
                z[ci] = si
            progs.append(z)
            if len(progs) >= 32:
                return np.array(progs, dtype=np.float64)
    return np.array(progs, dtype=np.float64)

def _binding_mat(w, direction, z, t):
    W = w + direction * z
    norms = np.sqrt((W ** 2).sum(axis=0))
    A = W / (norms + norms.mean() / 1e6)
    return (A.T @ A)[:t, t:]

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

def _prune(st, cap=256):
    # Exact-weight pruning of negligible states to keep boundary & regime fast
    if st["alpha"] is None:
        return
    S_n = st["seq_z"].shape[0]
    if S_n <= cap:
        return
    sa = np.sum(st["alpha"], axis=1)
    lp = np.where(sa > 0.0, st["log_scale"] + np.log(np.where(sa > 0.0, sa, 1.0)), -1e300)
    keep_idx = np.argpartition(lp, -cap)[-cap:]
    keep_idx.sort()
    st["seq_z"] = st["seq_z"][keep_idx]
    st["m_last"] = st["m_last"][keep_idx]
    st["H"] = st["H"][keep_idx]
    st["O"] = st["O"][keep_idx]
    st["alpha"] = st["alpha"][keep_idx]
    st["log_scale"] = st["log_scale"][keep_idx]
    for item in st["pending"]:
        item["H_g"] = item["H_g"][keep_idx]
        item["O_g"] = item["O_g"][keep_idx]
        item["seq_z_g"] = item["seq_z_g"][keep_idx]

def infer(case):
    st = case["state"]
    epoch = case["epoch"]
    w, direction = case["w"], case["direction"]
    d = w.shape[1]
    t = d // 2
    k = int(case["k"])
    n = case["tf"].shape[0]

    if epoch == 0:
        progs = _enum_progs(d, k, case)
        M = len(progs)
        L = graph(case["motif"]).detach().cpu().numpy()
        diag_ewc = (case["precision"] * (direction ** 2)).sum(axis=0)
        Q = np.diag(diag_ewc) + float(case["smooth"]) * ((direction.T @ direction) * L)
        log_p0 = -0.5 * np.einsum("mi,ij,mj->m", progs, Q, progs)
        log_p0 -= np.max(log_p0)
        p0 = np.exp(log_p0); p0 /= p0.sum()
        log_p0 = np.log(np.maximum(p0, 1e-300))
        pmap = {tuple(np.round(p).tolist()): idx for idx, p in enumerate(progs)}
        B_all = np.stack([_binding_mat(w, direction, progs[i], t) for i in range(M)], axis=0)
        st.update(dict(
            progs=progs, M=M, log_p0=log_p0, pmap=pmap, B_all=B_all,
            seq_z=np.arange(M, dtype=np.int64)[:, None],
            m_last=np.zeros(M, dtype=np.int64),
            H=np.zeros((M, 6), dtype=np.float64),
            O=np.zeros((M, 6), dtype=np.float64),
            alpha=None, log_scale=None, pending=[], global_j=0,
            log_prior_branch=log_p0.copy(),
        ))
        st["H"][:, 0] = 1.0
        st["O"][:, 0] = 1.0
    elif epoch == 1:
        _prune(st, cap=32)
        M, log_p0 = st["M"], st["log_p0"]
        S_old = st["seq_z"].shape[0]
        st["seq_z"] = np.concatenate([np.repeat(st["seq_z"], M, axis=0), np.tile(np.arange(M, dtype=np.int64), S_old)[:, None]], axis=1)
        st["m_last"] = np.zeros(S_old * M, dtype=np.int64)
        st["H"] = np.repeat(st["H"], M, axis=0)
        st["O"] = np.repeat(st["O"], M, axis=0)
        if st["alpha"] is not None:
            st["alpha"] = np.repeat(st["alpha"], M, axis=0)
            st["log_scale"] = np.repeat(st["log_scale"], M, axis=0) + np.tile(log_p0, S_old)
        else:
            st["pending"][0]["log_prior_branch"] = np.repeat(st["pending"][0]["log_prior_branch"], M, axis=0) + np.tile(log_p0, S_old)
        for item in st["pending"]:
            item["H_g"] = np.repeat(item["H_g"], M, axis=0)
            item["O_g"] = np.repeat(item["O_g"], M, axis=0)
            item["seq_z_g"] = np.repeat(item["seq_z_g"], M, axis=0)
    else:
        _prune(st, cap=128)
        progs, pmap, B_all = st["progs"], st["pmap"], st["B_all"]
        programs, bias, drive = case["programs"], case["bias"], case["drive"]
        next_idx = np.empty((3, st["M"]), dtype=np.int64)
        for m in range(3):
            mapped = progs @ programs[m].T
            for i in range(st["M"]):
                key = tuple(np.round(mapped[i]).tolist())
                next_idx[m, i] = pmap.get(key, i)
        drive_dot = np.einsum("jab,iab->ij", drive, B_all)
        seq_old, m_old = st["seq_z"], st["m_last"]
        S_old = seq_old.shape[0]
        z_ret_idx = seq_old[:, epoch - 2]
        logits = bias[m_old] + drive_dot[z_ret_idx]
        logits -= np.max(logits, axis=1, keepdims=True)
        log_pm = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
        st["seq_z"] = np.concatenate([np.repeat(seq_old, 3, axis=0), next_idx[np.tile(np.arange(3, dtype=np.int64), S_old), np.repeat(z_ret_idx, 3)][:, None]], axis=1)
        st["m_last"] = np.tile(np.arange(3, dtype=np.int64), S_old)
        st["H"] = np.repeat(st["H"], 3, axis=0)
        st["O"] = np.repeat(st["O"], 3, axis=0)
        st["alpha"] = np.repeat(st["alpha"], 3, axis=0)
        st["log_scale"] = np.repeat(st["log_scale"], 3, axis=0) + log_pm.reshape(-1)
        for item in st["pending"]:
            item["H_g"] = np.repeat(item["H_g"], 3, axis=0)
            item["O_g"] = np.repeat(item["O_g"], 3, axis=0)
            item["seq_z_g"] = np.repeat(item["seq_z_g"], 3, axis=0)

    progs, M = st["progs"], st["M"]
    load, scatter = case["load"], case["scatter"]
    inv_var_re = 1.0 / (scatter ** 2)
    tf, re, y, echo = case["tf"], case["re"], case["y"], case["echo"]
    cov, burst = case["cov"], float(case["burst"])
    retain, alternate = case["retain"], case["alternate"]
    keep, shift, tap_shift = case["keep"], case["shift"], case["tap_shift"]
    scale = case["scale"]
    start, bridge, move = case["start"], case["bridge"], case["move"]

    def make_T(P6, kg):
        T = np.zeros((12, 12), dtype=np.float64)
        for r1 in range(6):
            for r2 in range(6):
                p = P6[r1, r2]
                if p <= 0.0:
                    continue
                if r1 == r2:
                    T[2*r1, 2*r2] = p * kg
                    T[2*r1, 2*r2 + 1] = p * (1.0 - kg)
                    T[2*r1 + 1, 2*r2] = p * (1.0 - kg)
                    T[2*r1 + 1, 2*r2 + 1] = p * kg
                else:
                    T[2*r1:2*r1+2, 2*r2:2*r2+2] = p * 0.5
        return T

    def emit_ll(item, echo_val=None):
        S_n = item["H_g"].shape[0]
        e_g = item["seq_z_g"].shape[1] - 1
        F_m = item["F_m"]
        O_g, seq_z_g = item["O_g"], item["seq_z_g"]
        mu_y = np.zeros((S_n, 6, 3), dtype=np.float64)
        for i in range(e_g + 1):
            wi = O_g[:, i]
            if np.any(wi != 0.0):
                mu_y += wi[:, None, None] * F_m[seq_z_g[:, i]]
        L_inv = item["L_inv"]
        wy = (item["y_g"] - mu_y) @ L_inv.T
        wsh = item["shift_g"] @ L_inv.T
        d2_y = np.empty((S_n, 6, 2), dtype=np.float64)
        d2_y[:, :, 0] = np.sum((wy + wsh) ** 2, axis=2)
        d2_y[:, :, 1] = np.sum((wy - wsh) ** 2, axis=2)
        logdet = item["logdet"]
        b_p = item["burst"]
        if echo_val is None:
            c0 = -0.5 * (3.0 * _math.log(2.0 * _math.pi) + logdet)
            ll1 = c0 - 0.5 * d2_y
            if b_p <= 0.0:
                ll = ll1
            elif b_p >= 1.0:
                ll = c0 - 1.5 * _math.log(16.0) - 0.5 * (d2_y / 16.0)
            else:
                ll16 = c0 - 1.5 * _math.log(16.0) - 0.5 * (d2_y / 16.0)
                a1 = _math.log(1.0 - b_p) + ll1
                a2 = _math.log(b_p) + ll16
                mx = np.maximum(a1, a2)
                ll = mx + np.log(np.exp(a1 - mx) + np.exp(a2 - mx))
        else:
            # STRONG BASELINE APPROXIMATION: shared burst q, exact H_g & tap_shift & scale,
            # BUT assumes zero cross-channel noise correlation (rho = 0) conditional on q!
            H_g = item["H_g"]
            mu_A = np.zeros((S_n, 6, 3), dtype=np.float64)
            for i in range(e_g + 1):
                wi = H_g[:, i]
                if np.any(wi != 0.0):
                    mu_A += wi[:, None, None] * F_m[seq_z_g[:, i]]
            wA = (echo_val - mu_A) @ L_inv.T
            wtsh = item["tap_shift_g"] @ L_inv.T
            sc2 = item["scale_g"] ** 2
            d2_tot = d2_y.copy()
            d2_tot[:, :, 0] += np.sum((wA + wtsh) ** 2, axis=2) / sc2
            d2_tot[:, :, 1] += np.sum((wA - wtsh) ** 2, axis=2) / sc2
            c0 = -0.5 * (6.0 * _math.log(2.0 * _math.pi) + 2.0 * logdet + 3.0 * _math.log(sc2))
            ll1 = c0 - 0.5 * d2_tot
            if b_p <= 0.0:
                ll = ll1
            elif b_p >= 1.0:
                ll = c0 - 3.0 * _math.log(16.0) - 0.5 * (d2_tot / 16.0)
            else:
                ll16 = c0 - 3.0 * _math.log(16.0) - 0.5 * (d2_tot / 16.0)
                a1 = _math.log(1.0 - b_p) + ll1
                a2 = _math.log(b_p) + ll16
                mx = np.maximum(a1, a2)
                ll = mx + np.log(np.exp(a1 - mx) + np.exp(a2 - mx))
        ll += item["log_re_ll"][None, :, None]
        return ll.reshape(S_n, 12)

    def advance(alpha, log_scale, item, echo_val=None):
        ll = emit_ll(item, echo_val=echo_val)
        mx = np.max(ll, axis=1)
        em = np.exp(ll - mx[:, None])
        if alpha is None:
            p_init = np.repeat(item["start"] * 0.5, 2)
            new_a = p_init[None, :] * em
            new_ls = item["log_prior_branch"] + mx
        else:
            new_a = (alpha @ item["T"]) * em
            new_ls = log_scale + mx
        rmax = np.max(new_a, axis=1)
        nz = rmax > 0.0
        new_a[nz] /= rmax[nz, None]
        new_ls = np.where(nz, new_ls + np.log(np.where(nz, rmax, 1.0)), -1e300)
        return new_a, new_ls

    H, O, m_last = st["H"], st["O"], st["m_last"]
    S_n = H.shape[0]
    for g in range(n):
        if st["global_j"] >= 2:
            done_item = st["pending"].pop(0)
            st["alpha"], st["log_scale"] = advance(st["alpha"], st["log_scale"], done_item, echo_val=echo[g])
        if epoch < 2:
            a_g = np.full(S_n, retain[g, 0])
            b_g = np.full(S_n, retain[g, 1])
        else:
            a_vals = np.array([retain[g, 0], alternate[0, g, 0], alternate[1, g, 0]])
            b_vals = np.array([retain[g, 1], alternate[0, g, 1], alternate[1, g, 1]])
            a_g = a_vals[m_last]
            b_g = b_vals[m_last]
        H = a_g[:, None] * H
        H[:, epoch] += (1.0 - a_g)
        O = b_g[:, None] * O + (1.0 - b_g)[:, None] * H

        mean_re = tf[g] @ load
        log_re_ll = np.zeros(6, dtype=np.float64)
        for p_idx in range(6):
            rp = re[g, _PERMS[p_idx]]
            nz = rp != 0.0
            if np.any(nz):
                log_re_ll[p_idx] = -0.5 * float(np.sum((((rp - mean_re) ** 2) * inv_var_re[None, :])[nz]))

        X_all = np.empty((18, d), dtype=np.float64)
        for p_idx in range(6):
            X_all[3*p_idx:3*(p_idx+1), :t] = tf[g]
            X_all[3*p_idx:3*(p_idx+1), t:] = re[g, _PERMS[p_idx]]
        F_m = _eval_batch(case, progs, X_all).reshape(M, 6, 3)

        L_chol = np.linalg.cholesky(cov[g])
        L_inv = np.linalg.inv(L_chol)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L_chol))))
        item = dict(
            F_m=F_m, H_g=H.copy(), O_g=O.copy(), seq_z_g=st["seq_z"].copy(),
            log_re_ll=log_re_ll, y_g=y[g].copy(), shift_g=shift[g].copy(),
            tap_shift_g=tap_shift[g].copy(), L_inv=L_inv, logdet=logdet,
            burst=burst, scale_g=float(scale[g]),
        )
        if st["global_j"] == 0:
            item["start"] = start.copy()
            item["log_prior_branch"] = st["log_prior_branch"]
        else:
            item["T"] = make_T(bridge if g == 0 else move[g - 1], float(keep[g]))
        st["pending"].append(item)
        st["global_j"] += 1

    st["H"] = H
    st["O"] = O

    tmp_a, tmp_ls = st["alpha"], st["log_scale"]
    for item in st["pending"]:
        tmp_a, tmp_ls = advance(tmp_a, tmp_ls, item, echo_val=None)
    sa = np.sum(tmp_a, axis=1)
    lp = np.where(sa > 0.0, tmp_ls + np.log(np.where(sa > 0.0, sa, 1.0)), -1e300)
    lp -= np.max(lp)
    post_S = np.exp(lp)
    post_S /= post_S.sum()
    post_z = np.bincount(st["seq_z"][:, epoch], weights=post_S, minlength=M)
    return post_z @ progs
