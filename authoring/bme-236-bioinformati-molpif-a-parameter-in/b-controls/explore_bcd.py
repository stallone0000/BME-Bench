import ctypes, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from explore_quant import (
    SMILES, make_mol_case, compute_contacts, exact_dp, case_targets, eval_ensemble, dirichlet_kl
)
from explore_opt import opt_lib

def solve_strong_bcd(case, contacts, mass, bonds, weights=(1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)):
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape
    P = case["pocket"].shape[0]
    wX, wY, wB, wR = weights
    xyz_f = np.ascontiguousarray(tgt["xyz_f"], dtype=np.float64)
    con_f = np.ascontiguousarray(tgt["con_f"], dtype=np.float64)
    onehot = tgt["onehot"]
    kinds_f = np.ascontiguousarray(case["kinds"][:N], dtype=np.int32)
    adj_f = tgt["adj"]
    adj_i = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    muX, varX = np.ascontiguousarray(tgt["muX"]), tgt["varX"]
    muY, varY = np.ascontiguousarray(tgt["muY"]), tgt["varY"]
    muB, varB = np.ascontiguousarray(tgt["muB"]), tgt["varB"]
    muR, varR = np.ascontiguousarray(tgt["muR"]), tgt["varR"]

    cX, cY, cB, cR = wX / varX, wY / varY, wB / varB, wR / varR
    eye13 = np.eye(13, dtype=np.float64)

    def exact_cost_matrix(h, remX, remY, remB, remR, k, ref_p=None, b_alpha=1.0):
        # Exact X cost: ||(remX[i] + xyz[h,a])/k - muX[i]||^2
        # Drop constant terms -> (2*(remX - k*muX)*xyz + ||xyz||^2) / k^2
        invk2 = 1.0 / (k * k)
        dX = (remX - k * muX)  # (N, 3)
        C = (cX * invk2) * (2.0 * (dX @ xyz_f[h].T) + np.sum(xyz_f[h] ** 2, axis=1)[None, :])
        dR = (remR - k * muR)  # (N, P)
        C += (cR * invk2) * (2.0 * (dR @ con_f[h].T) + np.sum(con_f[h] ** 2, axis=1)[None, :])
        # Exact Y KL cost for all (i, c): q = (remY[i] + e_c)/k
        q_all = (remY[:, None, :] + eye13[None, :, :]) / k  # (N, 13, 13)
        kl_ic = dirichlet_kl(q_all, muY[:, None, :])        # (N, 13)
        C += cY * kl_ic[:, kinds_f]
        if ref_p is not None and b_alpha > 0.0:
            # Linearized B gradient around ref_p:
            # grad_{i,a} = 4 * invk2 * sum_{j!=i} (remB[i,j] + B_ref[i,j] - k*muB[i,j]) * adj[a, ref_p[j]]
            B_ref = adj_f[np.ix_(ref_p, ref_p)]
            resB = (remB + B_ref - k * muB)  # (N, N)
            np.fill_diagonal(resB, 0.0)
            # M[i, a] = sum_j resB[i, j] * adj[ref_p[j], a]
            adj_ref = adj_f[ref_p]  # (N, N): row j is adj[ref_p[j], :]
            C += (b_alpha * 4.0 * cB * invk2) * (resB @ adj_ref)
        return C

    def obj_val(poses, labels):
        eX, eY, eB, eR = eval_ensemble(poses, labels, tgt)
        return wX * eX + wY * eY + wB * eB + wR * eR

    def run_cpp_2opt(poses, labels, iters=30):
        p_c = np.ascontiguousarray(poses, dtype=np.int32)
        l_c = np.ascontiguousarray(labels, dtype=np.int32)
        opt_lib.refine_ensemble(
            H, N, P,
            xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varX,
            muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varY,
            muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varB,
            muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varR,
            wX, wY, wB, wR,
            iters,
            p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return p_c, l_c

    # 1. Greedy exact-Hungarian initialization
    poses = np.zeros(8, dtype=np.int32)
    labels = np.zeros((8, N), dtype=np.int32)
    sumX = np.zeros_like(muX)
    sumY = np.zeros_like(muY)
    sumB = np.zeros_like(muB)
    sumR = np.zeros_like(muR)
    for s in range(8):
        best_v, best_h, best_p = 1e30, 0, None
        for h in range(H):
            C = exact_cost_matrix(h, sumX, sumY, sumB, sumR, s + 1)
            _, perm = linear_sum_assignment(C)
            aX = (sumX + xyz_f[h, perm]) / (s + 1)
            aY = (sumY + onehot[perm]) / (s + 1)
            aB = (sumB + adj_f[np.ix_(perm, perm)]) / (s + 1)
            aR = (sumR + con_f[h, perm]) / (s + 1)
            v = (cX * np.sum((aX - muX)**2) + cY * np.sum(dirichlet_kl(aY, muY)) +
                 cB * np.sum((aB - muB)**2) + cR * np.sum((aR - muR)**2))
            if v < best_v:
                best_v, best_h, best_p = v, h, perm
        poses[s] = best_h
        labels[s] = best_p
        sumX += xyz_f[best_h, best_p]
        sumY += onehot[best_p]
        sumB += adj_f[np.ix_(best_p, best_p)]
        sumR += con_f[best_h, best_p]

    poses, labels = run_cpp_2opt(poses, labels, iters=30)
    cur_obj = obj_val(poses, labels)

    # 2. Alternating exact-Hungarian particle replacement (with linearized B) + C++ 2-opt!
    for outer in range(6):
        improved = False
        sumX = np.sum([xyz_f[poses[s], labels[s]] for s in range(8)], axis=0)
        sumY = np.sum([onehot[labels[s]] for s in range(8)], axis=0)
        sumB = np.sum([adj_f[np.ix_(labels[s], labels[s])] for s in range(8)], axis=0)
        sumR = np.sum([con_f[poses[s], labels[s]] for s in range(8)], axis=0)
        for s in range(8):
            h0, p0 = poses[s], labels[s].copy()
            rX = sumX - xyz_f[h0, p0]
            rY = sumY - onehot[p0]
            rB = sumB - adj_f[np.ix_(p0, p0)]
            rR = sumR - con_f[h0, p0]
            best_v, best_h, best_p = cur_obj, h0, p0
            for h in range(H):
                for b_alpha in (0.0, 0.5, 1.0):
                    C = exact_cost_matrix(h, rX, rY, rB, rR, 8, ref_p=p0, b_alpha=b_alpha)
                    _, perm = linear_sum_assignment(C)
                    aX = (rX + xyz_f[h, perm]) / 8
                    aY = (rY + onehot[perm]) / 8
                    aB = (rB + adj_f[np.ix_(perm, perm)]) / 8
                    aR = (rR + con_f[h, perm]) / 8
                    v = (cX * np.sum((aX - muX)**2) + cY * np.sum(dirichlet_kl(aY, muY)) +
                         cB * np.sum((aB - muB)**2) + cR * np.sum((aR - muR)**2))
                    if v < best_v - 1e-12:
                        best_v, best_h, best_p = v, h, perm
            if best_v < cur_obj - 1e-12:
                poses[s] = best_h
                labels[s] = best_p
                sumX = rX + xyz_f[best_h, best_p]
                sumY = rY + onehot[best_p]
                sumB = rB + adj_f[np.ix_(best_p, best_p)]
                sumR = rR + con_f[best_h, best_p]
                cur_obj = best_v
                improved = True
        poses, labels = run_cpp_2opt(poses, labels, iters=30)
        new_obj = obj_val(poses, labels)
        if new_obj < cur_obj - 1e-12:
            cur_obj = new_obj
            improved = True
        if not improved:
            break

    return poses, labels, eval_ensemble(poses, labels, tgt)

rng = np.random.default_rng(123)
for name, cfg in [
    ("N=6, H=3, t=0.12, s=2.5", (6, 3, 12, 0.12, 2.5, 50.0)),
    ("N=10, H=4, t=0.10, s=2.5", (10, 4, 16, 0.10, 2.5, 60.0)),
    ("N=12, H=4, t=0.08, s=2.5", (12, 4, 18, 0.08, 2.5, 70.0)),
    ("N=14, H=5, t=0.06, s=3.0", (14, 5, 20, 0.06, 3.0, 80.0)),
    ("N=10, H=3, t=0.22, s=2.5", (10, 3, 14, 0.22, 2.5, 45.0)),
    ("N=10, H=3, t=0.30, s=2.0", (10, 3, 14, 0.30, 2.0, 40.0)),
    ("N=8, H=1, t=0.15, s=2.0",  (8, 1, 10, 0.15, 2.0, 0.0)),
    ("N=10, H=4, t=0.15, s=1.8", (10, 4, 12, 0.15, 1.8, 40.0)),
]:
    N_t, H_t, P_t, tv, sv, deg = cfg
    es = []
    for k in range(30):
        case = make_mol_case(rng, SMILES[k % len(SMILES)], N_t, H_t, P_t, tv, sv, deg)
        contacts = compute_contacts(case["xyz"], case["pocket"])
        mass, bonds, _ = exact_dp(case)
        _, _, e = solve_strong_bcd(case, contacts, mass, bonds)
        es.append(e)
    m = np.mean(es, 0)
    print(f"{name:26s} | ExactBCD+2opt: X={m[0]:.5f} (<=.00621) Y={m[1]:.5f} (<=.0485) B={m[2]:.5f} (<=.0382) R={m[3]:.5f} (<=.01515)")
