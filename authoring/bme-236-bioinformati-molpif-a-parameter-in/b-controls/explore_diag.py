import ctypes, os
import numpy as np
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from explore_quant import (
    SMILES, make_mol_case, compute_contacts, compute_logL, exact_dp, case_targets, eval_ensemble, dirichlet_kl
)

def sample_exact_posterior(case, n_samples, rng):
    """Exact ancestral sampling from exact forward DP F[S] (Python for small test)."""
    logL = compute_logL(case)
    prior = case["prior"]
    H, N, _ = logL.shape
    from scipy.optimize import linear_sum_assignment
    num_masks = 1 << N
    full = num_masks - 1
    F_all = []
    W_all = []
    logZ = np.empty(H)
    masks_by_pop = [[] for _ in range(N + 1)]
    for s in range(num_masks):
        masks_by_pop[s.bit_count()].append(s)

    for h in range(H):
        Lh = logL[h]
        # Simple max shift per row + hungarian shift
        # Use row/col shift via linear_sum_assignment? Need duals, or just subtract row max after checking
        # Actually use exact max-matching value for safe shift:
        r_ind, c_ind = linear_sum_assignment(-Lh)
        # Shift each row by Lh[i, c_ind[i]] so optimal matching has weight 1, Wait: off-diag could be > 0!
        # Better: just subtract row max (usually fine when no huge conflict, or check F[full]>0)
        rmax = Lh.max(axis=1, keepdims=True)
        Wh = np.exp(Lh - rmax)
        F = np.zeros(num_masks)
        F[0] = 1.0
        for k in range(N):
            wrow = Wh[k]
            for s in masks_by_pop[k]:
                fs = F[s]
                if fs == 0.0: continue
                avail = full ^ s
                while avail:
                    bit = avail & -avail
                    a = bit.bit_length() - 1
                    F[s | bit] += fs * wrow[a]
                    avail ^= bit
        F_all.append(F)
        W_all.append(Wh)
        logZ[h] = np.log(prior[h]) + float(rmax.sum()) + np.log(max(F[full], 1e-300))

    p_h = np.exp(logZ - logZ.max())
    p_h /= p_h.sum()

    poses = rng.choice(H, size=n_samples, p=p_h)
    labels = np.empty((n_samples, N), dtype=int)
    for m in range(n_samples):
        h = poses[m]
        F = F_all[h]
        Wh = W_all[h]
        s = full
        for k in range(N - 1, -1, -1):
            # choose a in s with prob ~ F[s ^ (1<<a)] * Wh[k, a]
            opts = []
            wts = []
            tmp = s
            while tmp:
                bit = tmp & -tmp
                a = bit.bit_length() - 1
                opts.append(a)
                wts.append(F[s ^ bit] * Wh[k, a])
                tmp ^= bit
            wts = np.array(wts)
            tot = wts.sum()
            if tot <= 0:
                a = opts[0]
            else:
                a = opts[int(rng.choice(len(opts), p=wts / tot))]
            labels[m, k] = a
            s ^= (1 << a)
    return poses, labels

def solve_pool_herding(case, contacts, mass, bonds, rng, M=256, weights=(1/0.00621, 1/0.0485, 1/0.0382, 1/0.01515)):
    tgt = case_targets(case, contacts, mass, bonds)
    H, N, _ = mass.shape
    wX, wY, wB, wR = weights
    muX, varX = tgt["muX"], tgt["varX"]
    muY, varY = tgt["muY"], tgt["varY"]
    muB, varB = tgt["muB"], tgt["varB"]
    muR, varR = tgt["muR"], tgt["varR"]

    pool_h, pool_p = sample_exact_posterior(case, M, rng)
    # Precompute feature arrays for pool
    pX = np.array([tgt["xyz_f"][pool_h[m], pool_p[m]] for m in range(M)])           # (M, N, 3)
    pY = np.array([tgt["onehot"][pool_p[m]] for m in range(M)])                     # (M, N, 13)
    pB = np.array([tgt["adj"][np.ix_(pool_p[m], pool_p[m])] for m in range(M)])     # (M, N, N)
    pR = np.array([tgt["con_f"][pool_h[m], pool_p[m]] for m in range(M)])           # (M, N, P)

    def eval_batch(sumX, sumY, sumB, sumR, k):
        aX = (sumX[None] + pX) / k
        aY = (sumY[None] + pY) / k
        aB = (sumB[None] + pB) / k
        aR = (sumR[None] + pR) / k
        eX = np.sum((aX - muX[None]) ** 2, axis=(1, 2)) / varX
        eY = np.sum(dirichlet_kl(aY, muY[None]), axis=1) / varY
        eB = np.sum((aB - muB[None]) ** 2, axis=(1, 2)) / varB
        eR = np.sum((aR - muR[None]) ** 2, axis=(1, 2)) / varR
        return wX * eX + wY * eY + wB * eB + wR * eR

    # Greedy herding from pool
    chosen = np.zeros(8, dtype=int)
    sumX = np.zeros_like(muX)
    sumY = np.zeros_like(muY)
    sumB = np.zeros_like(muB)
    sumR = np.zeros_like(muR)
    for s in range(8):
        scores = eval_batch(sumX, sumY, sumB, sumR, s + 1)
        m = int(np.argmin(scores))
        chosen[s] = m
        sumX += pX[m]; sumY += pY[m]; sumB += pB[m]; sumR += pR[m]

    # Swap refinement against pool
    for _ in range(10):
        imp = False
        for s in range(8):
            m0 = chosen[s]
            rX, rY, rB, rR = sumX - pX[m0], sumY - pY[m0], sumB - pB[m0], sumR - pR[m0]
            scores = eval_batch(rX, rY, rB, rR, 8)
            m1 = int(np.argmin(scores))
            if scores[m1] < scores[m0] - 1e-12:
                chosen[s] = m1
                sumX, sumY, sumB, sumR = rX + pX[m1], rY + pY[m1], rB + pB[m1], rR + pR[m1]
                imp = True
        if not imp:
            break

    poses = pool_h[chosen].copy()
    labels = pool_p[chosen].copy()
    e_pool = eval_ensemble(poses, labels, tgt)

    # Also check pure i.i.d. (first 8 samples from pool)
    e_iid = eval_ensemble(pool_h[:8], pool_p[:8], tgt)
    return poses, labels, e_pool, e_iid

rng = np.random.default_rng(123)
for name, cfg in [
    ("N=6, H=3, t=0.12, s=2.5", (6, 3, 12, 0.12, 2.5, 50.0)),
    ("N=10, H=4, t=0.10, s=2.5", (10, 4, 16, 0.10, 2.5, 60.0)),
    ("N=10, H=3, t=0.22, s=2.5", (10, 3, 14, 0.22, 2.5, 45.0)),
    ("N=10, H=3, t=0.30, s=2.0", (10, 3, 14, 0.30, 2.0, 40.0)),
    ("N=8, H=1, t=0.15, s=2.0",  (8, 1, 10, 0.15, 2.0, 0.0)),
]:
    N_t, H_t, P_t, tv, sv, deg = cfg
    ep, ei = [], []
    for k in range(30):
        case = make_mol_case(rng, SMILES[k % len(SMILES)], N_t, H_t, P_t, tv, sv, deg)
        contacts = compute_contacts(case["xyz"], case["pocket"])
        mass, bonds, _ = exact_dp(case)
        _, _, e1, e2 = solve_pool_herding(case, contacts, mass, bonds, rng, M=256)
        ep.append(e1); ei.append(e2)
    ep = np.array(ep); ei = np.array(ei)
    mp, mi = ep.mean(0), ei.mean(0)
    medp = np.median(ep, axis=0)
    print(f"{name:26s} | IID: X={mi[0]:.4f} Y={mi[1]:.4f} B={mi[2]:.4f} R={mi[3]:.4f}")
    print(f"{'':26s} | Pool256 mean:   X={mp[0]:.5f} Y={mp[1]:.5f} B={mp[2]:.5f} R={mp[3]:.5f}")
    print(f"{'':26s} | Pool256 median: X={medp[0]:.5f} Y={medp[1]:.5f} B={medp[2]:.5f} R={medp[3]:.5f} | maxX={ep[:,0].max():.5f}")
