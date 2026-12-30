import os, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from explore_quant import (
    SMILES, make_mol_case, compute_contacts, exact_dp, case_targets, eval_ensemble, dirichlet_kl
)

def solve_fw_2opt(case, contacts, mass, bonds, weights=(1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)):
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape
    wX, wY, wB, wR = weights
    xyz_f = tgt["xyz_f"]   # (H, N, 3)
    con_f = tgt["con_f"]   # (H, N, P)
    onehot = tgt["onehot"] # (N, 13)
    adj = tgt["adj"]       # (N, N)
    muX, varX = tgt["muX"], tgt["varX"]
    muY, varY = tgt["muY"], tgt["varY"]
    muB, varB = tgt["muB"], tgt["varB"]
    muR, varR = tgt["muR"], tgt["varR"]

    def obj_from_avgs(avgX, avgY, avgB, avgR):
        eX = float(np.sum((avgX - muX) ** 2)) / varX
        eY = float(np.sum(dirichlet_kl(avgY, muY))) / varY
        eB = float(np.sum((avgB - muB) ** 2)) / varB
        eR = float(np.sum((avgR - muR) ** 2)) / varR
        return wX * eX + wY * eY + wB * eB + wR * eR

    # Precompute pairwise squared norms / linear costs per particle
    # Initialize greedily one particle at a time (Frank-Wolfe / herding!)
    poses = np.zeros(8, dtype=int)
    labels = np.zeros((8, N), dtype=int)
    sumX = np.zeros_like(muX)
    sumY = np.zeros_like(muY)
    sumB = np.zeros_like(muB)
    sumR = np.zeros_like(muR)

    # First particle: pick best (h, perm) minimizing distance to (muX, muY, muR)
    for s in range(8):
        # Target for particle s: (s+1)*mu - sum_so_far
        k = s + 1
        tX = k * muX - sumX
        tY = k * muY - sumY
        tR = k * muR - sumR
        best_cost = 1e30
        best_h = 0
        best_perm = None
        for h in range(H):
            # Linearized cost matrix C[i, a]
            # ||xyz_f[h,a] - tX[i]||^2 / varX
            cX = np.sum((xyz_f[h][None, :, :] - tX[:, None, :]) ** 2, axis=-1) / varX
            cR = np.sum((con_f[h][None, :, :] - tR[:, None, :]) ** 2, axis=-1) / varR
            cY = np.sum((onehot[None, :, :] - tY[:, None, :]) ** 2, axis=-1) / varY
            C = wX * cX + wR * cR + (wY * 0.5) * cY
            _, perm = linear_sum_assignment(C)
            # Evaluate actual objective over k particles
            aX = (sumX + xyz_f[h, perm]) / k
            aY = (sumY + onehot[perm]) / k
            aB = (sumB + adj[np.ix_(perm, perm)]) / k
            aR = (sumR + con_f[h, perm]) / k
            val = obj_from_avgs(aX, aY, aB, aR)
            if val < best_cost:
                best_cost = val
                best_h = h
                best_perm = perm
        poses[s] = best_h
        labels[s] = best_perm
        sumX += xyz_f[best_h, best_perm]
        sumY += onehot[best_perm]
        sumB += adj[np.ix_(best_perm, best_perm)]
        sumR += con_f[best_h, best_perm]

    cur_obj = obj_from_avgs(sumX / 8, sumY / 8, sumB / 8, sumR / 8)

    # Alternating: (1) Full particle replacement via Hungarian (Frank-Wolfe), (2) 2-opt swaps + pose switches
    for outer in range(6):
        improved = False
        # 1. Full particle replacement
        for s in range(8):
            h0, p0 = poses[s], labels[s]
            remX = sumX - xyz_f[h0, p0]
            remY = sumY - onehot[p0]
            remB = sumB - adj[np.ix_(p0, p0)]
            remR = sumR - con_f[h0, p0]
            tX = 8 * muX - remX
            tY = 8 * muY - remY
            tR = 8 * muR - remR
            best_h, best_p, best_val = h0, p0, cur_obj
            for h in range(H):
                cX = np.sum((xyz_f[h][None, :, :] - tX[:, None, :]) ** 2, axis=-1) / varX
                cR = np.sum((con_f[h][None, :, :] - tR[:, None, :]) ** 2, axis=-1) / varR
                cY = np.sum((onehot[None, :, :] - tY[:, None, :]) ** 2, axis=-1) / varY
                # Include linearized bond gradient from current p0
                # d/dB ||(remB + B)/8 - muB||^2 -> 2*(remB - 8*muB)
                # Use approximate degree/neighbor match or evaluate candidate
                for lamY in (0.3, 1.0):
                    C = wX * cX + wR * cR + (wY * lamY) * cY
                    _, perm = linear_sum_assignment(C)
                    aX = (remX + xyz_f[h, perm]) / 8
                    aY = (remY + onehot[perm]) / 8
                    aB = (remB + adj[np.ix_(perm, perm)]) / 8
                    aR = (remR + con_f[h, perm]) / 8
                    val = obj_from_avgs(aX, aY, aB, aR)
                    if val < best_val - 1e-12:
                        best_val = val
                        best_h = h
                        best_p = perm
            if best_val < cur_obj - 1e-12:
                poses[s] = best_h
                labels[s] = best_p
                sumX = remX + xyz_f[best_h, best_p]
                sumY = remY + onehot[best_p]
                sumB = remB + adj[np.ix_(best_p, best_p)]
                sumR = remR + con_f[best_h, best_p]
                cur_obj = best_val
                improved = True

        # 2. Pose switches + 2-opt swaps
        for it in range(10):
            loc_imp = False
            if H > 1:
                for s in range(8):
                    h0, p0 = poses[s], labels[s]
                    remX = sumX - xyz_f[h0, p0]
                    remR = sumR - con_f[h0, p0]
                    best_h = h0
                    for h2 in range(H):
                        if h2 == h0: continue
                        aX = (remX + xyz_f[h2, p0]) / 8
                        aR = (remR + con_f[h2, p0]) / 8
                        val = obj_from_avgs(aX, sumY / 8, sumB / 8, aR)
                        if val < cur_obj - 1e-12:
                            cur_obj = val
                            best_h = h2
                            loc_imp = True
                    if best_h != h0:
                        poses[s] = best_h
                        sumX = remX + xyz_f[best_h, p0]
                        sumR = remR + con_f[best_h, p0]
            for s in range(8):
                h = poses[s]
                p = labels[s]
                for i in range(N):
                    for j in range(i + 1, N):
                        # Swap p[i], p[j]
                        ai, aj = p[i], p[j]
                        p[i], p[j] = aj, ai
                        # Recompute fast
                        # Update sumX, sumY, sumR at rows i, j
                        dXi = xyz_f[h, aj] - xyz_f[h, ai]
                        dYi = onehot[aj] - onehot[ai]
                        dRi = con_f[h, aj] - con_f[h, ai]
                        sumX[i] += dXi; sumX[j] -= dXi
                        sumY[i] += dYi; sumY[j] -= dYi
                        sumR[i] += dRi; sumR[j] -= dRi
                        # Update sumB
                        oldB = adj[np.ix_(p, p)] # wait p already swapped!
                        # Instead track diff cleanly:
                        p[i], p[j] = ai, aj
                        b_old = adj[np.ix_(p, p)]
                        p[i], p[j] = aj, ai
                        b_new = adj[np.ix_(p, p)]
                        sumB += (b_new - b_old)
                        val = obj_from_avgs(sumX / 8, sumY / 8, sumB / 8, sumR / 8)
                        if val < cur_obj - 1e-12:
                            cur_obj = val
                            loc_imp = True
                            improved = True
                        else:
                            sumX[i] -= dXi; sumX[j] += dXi
                            sumY[i] -= dYi; sumY[j] += dYi
                            sumR[i] -= dRi; sumR[j] += dRi
                            sumB -= (b_new - b_old)
                            p[i], p[j] = ai, aj
            if not loc_imp:
                break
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
    ("N=4, H=2, t=0.15, s=2.5",  (4, 2, 8, 0.15, 2.5, 45.0)),
]:
    N_t, H_t, P_t, tv, sv, deg = cfg
    errs = []
    for k in range(30):
        case = make_mol_case(rng, SMILES[k % len(SMILES)], N_t, H_t, P_t, tv, sv, deg)
        contacts = compute_contacts(case["xyz"], case["pocket"])
        mass, bonds, _ = exact_dp(case)
        _, _, e = solve_fw_2opt(case, contacts, mass, bonds)
        errs.append(e)
    m = np.mean(errs, axis=0)
    print(f"{name:28s} | FW+2opt: X={m[0]:.5f} (<=.00621) Y={m[1]:.5f} (<=.0485) B={m[2]:.5f} (<=.0382) R={m[3]:.5f} (<=.01515)")
