# SPDX-License-Identifier: GPL-3.0-only
# Modified 2026-12-30. CPU conditional inference with finite support.
import numpy as np
import torch
import torch.nn.functional as F
from .bridge import BFNBase
from .common import GaussianSmearing


class ScoreModel(BFNBase):
    num_classes = 13
    sigma1_coord = torch.tensor(0.009, dtype=torch.float64)

    def observe(self, t, ligand_pos, ligand_v, gen_flag_lig):
        K = self.num_classes
        ligand_v = F.one_hot(ligand_v, K).double()
        mu_coord = self.continuous_var_interpolation_update(
            t, x=ligand_pos, sigma1=self.sigma1_coord
        )
        theta = self.discrete_var_interpolation_update(
            t, x=ligand_v, K=K, sigma1=self.sigma1_coord
        )
        mu_coord = mu_coord * gen_flag_lig[..., None] + ligand_pos * (1.0 - gen_flag_lig[..., None])
        theta = theta * gen_flag_lig[..., None] + ligand_v * (1.0 - gen_flag_lig[..., None])
        return mu_coord, theta

    def reconstruct(self, case):
        dist = torch.cdist(torch.from_numpy(case["xyz"]), torch.from_numpy(case["pocket"]),
                           compute_mode="donot_use_mm_for_euclid_dist")
        contacts = GaussianSmearing().double()(dist)[:, 10].reshape(dist.shape).numpy()
        mass, bonds = self.interdependency_modeling(case)
        poses, labels = self.sample(case, contacts, mass, bonds)
        return dict(mass=np.asarray(mass), bonds=np.asarray(bonds),
                    poses=np.asarray(poses), labels=np.asarray(labels))

    def interdependency_modeling(self, case):
        import ctypes, hashlib, math, os
        if not hasattr(ScoreModel, "_dp_lib"):
            so = os.path.join(os.path.dirname(__file__), "libctrl_dp.so")
            lib = ctypes.CDLL(so)
            lib.dp_and_sample.argtypes = [
                ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.dp_and_sample.restype = ctypes.c_int
            ScoreModel._dp_lib = lib
        xyz = case["xyz"]
        hist = case["history"]
        H, L, _ = xyz.shape
        N = case["obs"].shape[0]
        x_all = np.concatenate([hist, xyz[:, None, :, :]], axis=1)
        x_free = x_all[:, :, :N, :]
        dwell = case["dwell"]
        t = float(case["time"])
        scale = float(case["scale"])
        v = 0.009 ** t
        obs = case["obs"]
        simplex = case["simplex"]
        kinds = case["kinds"][:N]
        restraint = case["restraint"]
        sd = case["sd"]
        readout = case["readout"]
        pocket = case["pocket"]

        diff = x_free[:, :, :, None, :] - pocket[None, None, None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        C = np.exp(-0.5 * (dist - 3.5) ** 2)
        lam = np.sum(C, axis=-1)
        S = np.ones((H, 5, N), dtype=np.float64)
        for e in range(4):
            S[:, e + 1, :] = S[:, e, :] * np.exp(-dwell[e] * lam[:, e, :])
        dS = S[:, :4, :] - S[:, 1:5, :]
        nz = lam > 0.0
        ratio = np.zeros_like(lam)
        ratio[nz] = dS[nz] / lam[nz]
        J = C * ratio[:, :, :, None]
        q_lat = np.empty((H, N, 5), dtype=np.float64)
        q_lat[:, :, :4] = np.transpose(dS, (0, 2, 1))
        q_lat[:, :, 4] = S[:, 4, :]

        mean_obs = (1.0 - v) * x_free[:, 3, :, :] / scale
        U_obs = -0.5 / v * np.sum((obs[None, :, None, :] - mean_obs[:, None, :, :]) ** 2, axis=-1)
        U_simp = (1.0 - v) * np.log(simplex)[:, kinds][None, :, :]
        p_read = 0.70 * q_lat[:, :, readout] + 0.06
        U_read = np.log(np.transpose(p_read, (0, 2, 1)))
        U = np.ascontiguousarray(U_obs + U_simp + U_read, dtype=np.float64)

        d_pair = np.linalg.norm(x_free[:, :, :, None, :] - x_free[:, :, None, :, :], axis=-1)
        eye = np.eye(N, dtype=bool)[None, None, :, :]
        d_safe = np.where(eye, 1.0, d_pair)
        d_eff = np.sum(dwell[None, :, None, None] * (d_safe ** -6), axis=1) ** (-1.0 / 6.0)
        z = (restraint[None, :, None, None] - d_eff[:, None, :, :]) / sd[None, :, None, None]
        W = np.ascontiguousarray(
            np.where((np.abs(z) <= 2.5) & (~np.eye(N, dtype=bool)[None, None, :, :]), -0.5 * z ** 2, -np.inf),
            dtype=np.float64,
        )
        lp = np.ascontiguousarray(np.log(case["prior"]), dtype=np.float64)
        G_free = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.uint8)
        mass = np.zeros((H, N, N), dtype=np.float64)
        bonds = np.zeros((N, N), dtype=np.float64)
        n_samp = 256
        max_c = H + n_samp + 4
        ch = np.zeros(max_c, dtype=np.int32)
        cp = np.zeros((max_c, N), dtype=np.int32)
        clp = np.zeros(max_c, dtype=np.float64)
        nc = np.zeros(1, dtype=np.int32)
        # Deterministic per-case seed derived strictly from current case inputs
        seed_bytes = hashlib.blake2b(obs.tobytes() + restraint.tobytes(), digest_size=8).digest()
        seed = int.from_bytes(seed_bytes, "little")
        ScoreModel._dp_lib.dp_and_sample(
            H, N,
            lp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            G_free.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_samp, ctypes.c_uint64(seed),
            ch.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            clp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        n_got = int(nc[0])
        seen = {}
        for idx in range(n_got):
            key = (int(ch[idx]), tuple(int(v) for v in cp[idx]))
            seen[key] = float(clp[idx])
        cands = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:128]
        self._last_cache = (cands, J)
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        import math
        from scipy.special import gammaln, digamma
        MODE = "greedy_herding"
        cands, J_free = self._last_cache
        keys = [k for k, _ in cands]
        lps = np.array([v for _, v in cands], dtype=np.float64)
        probs = np.exp(lps - np.max(lps))
        probs /= np.sum(probs)

        H, N, _ = mass.shape
        M = len(keys)
        if M == 1:
            return np.full(8, keys[0][0], dtype=np.int64), np.tile(np.array(keys[0][1], dtype=np.int64), (8, 1))

        if MODE == "prob_round":
            raw = 8.0 * probs
            counts = np.floor(raw).astype(int)
            rem = 8 - int(counts.sum())
            if rem > 0:
                for idx in np.argsort(-(raw - counts), kind="mergesort")[:rem]:
                    counts[idx] += 1
            sel = [idx for idx, c in enumerate(counts) for _ in range(c)]
            return np.array([keys[i][0] for i in sel], dtype=np.int64), np.array([keys[i][1] for i in sel], dtype=np.int64)

        x3 = case["xyz"][:, :N, :]
        kinds = case["kinds"][:N]
        G = case["graph"][:N, :N].astype(np.float64)
        R_tbl = contacts[:, :N, :]
        Y_tbl = np.zeros((N, 13), dtype=np.float64)
        Y_tbl[np.arange(N), kinds] = 1.0

        def dkl_rows(q, r):
            a1 = 0.64 * q + 0.36 / 13.0
            a2 = 0.64 * r + 0.36 / 13.0
            return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * (digamma(a1) - digamma(1.0)), axis=1)

        mu_X = np.einsum("hia,had->id", mass, x3)
        var_X = max(1e-8, float(np.sum(np.einsum("hia,had->id", mass, x3 ** 2) - mu_X ** 2)))
        mu_Y = np.einsum("hia,ak->ik", mass, Y_tbl)
        eye13 = np.eye(13, dtype=np.float64)
        var_Y = max(1e-8, sum(float(np.sum(mu_Y[:, k] * dkl_rows(np.broadcast_to(eye13[k], (N, 13)), mu_Y))) for k in range(13)))
        mu_B = bonds
        var_B = max(1e-8, float(np.sum(mu_B * (1.0 - mu_B))))
        mu_R = np.einsum("hia,hap->ip", mass, R_tbl)
        var_R = max(1e-8, float(np.sum(np.einsum("hia,hap->ip", mass, R_tbl ** 2) - mu_R ** 2)))
        mu_F = np.einsum("hia,ak,heap->ikep", mass, Y_tbl, J_free)
        var_F = max(1e-8, float(np.sum(np.einsum("hia,ak,heap->ikep", mass, Y_tbl, J_free ** 2) - mu_F ** 2)))

        CX = np.zeros((M, N * 3), dtype=np.float64)
        CY = np.zeros((M, N, 13), dtype=np.float64)
        CB = np.zeros((M, N * N), dtype=np.float64)
        CR = np.zeros((M, N * R_tbl.shape[2]), dtype=np.float64)
        CF = np.zeros((M, N * 13 * 4 * R_tbl.shape[2]), dtype=np.float64)
        for m, (h, A) in enumerate(keys):
            Aa = np.array(A, dtype=np.int64)
            CX[m] = (x3[h, Aa] - mu_X).ravel() / math.sqrt(var_X)
            CY[m] = Y_tbl[Aa]
            CB[m] = (G[np.ix_(Aa, Aa)] - mu_B).ravel() / math.sqrt(var_B)
            CR[m] = (R_tbl[h, Aa] - mu_R).ravel() / math.sqrt(var_R)
            if MODE != "round0_no_F":
                Fm = np.zeros_like(mu_F)
                for i in range(N):
                    Fm[i, kinds[A[i]]] = J_free[h, :, A[i], :]
                CF[m] = (Fm - mu_F).ravel() / math.sqrt(var_F)

        if MODE == "round0_no_F":
            # Upgraded Round-0 winner: exact 4-objective (X, Y, B, R) with 1-opt + 2-opt, ignoring F!
            wX, wY, wB, wR, wF = 2.0 / 0.01005, 1.0 / 0.05380, 1.0 / 0.03435, 1.2 / 0.01432, 0.0
            V = np.hstack([math.sqrt(wX) * CX, math.sqrt(wB) * CB, math.sqrt(wR) * CR])
        elif MODE == "greedy_herding":
            # Competent 1-pass unweighted greedy herding over all 5 objectives (no swap refinement)
            wX, wY, wB, wR, wF = 1.0, 1.0, 1.0, 1.0, 1.0
            V = np.hstack([CX, CB, CR, CF])
        elif MODE == "no_B_l2Y":
            # 1-opt optimizing X, R, F + naive L2 on Y, ignoring covalent bond map B and Dirichlet KL
            wX, wY, wB, wR, wF = 2.0 / 0.01005, 0.0, 0.0, 1.2 / 0.01432, 1.2 / 0.01940
            var_Yl2 = max(1e-8, float(np.sum(mu_Y * (1.0 - mu_Y))))
            CYl2 = ((CY - mu_Y[None, :, :]).reshape(M, -1)) / math.sqrt(var_Yl2)
            V = np.hstack([math.sqrt(wX) * CX, math.sqrt(wR) * CR, math.sqrt(wF) * CF, math.sqrt(1.0 / 0.05380) * CYl2])

        V_n2 = np.sum(V ** 2, axis=1)
        a2 = 0.64 * mu_Y + 0.36 / 13.0
        lg_a2 = gammaln(a2)
        dg1 = digamma(1.0)

        sel = []
        sV = np.zeros(V.shape[1], dtype=np.float64)
        sY = np.zeros((N, 13), dtype=np.float64)
        for k in range(1, 9):
            lc = (np.sum(sV ** 2) + 2.0 * (V @ sV) + V_n2) / (k * k)
            if wY > 0:
                a1 = 0.64 * ((sY[None, :, :] + CY) / k) + 0.36 / 13.0
                yc = wY * np.sum(np.sum(lg_a2[None, :, :] - gammaln(a1) + (a1 - a2[None, :, :]) * (digamma(a1) - dg1), axis=2), axis=1) / var_Y
            else:
                yc = 0.0
            bm = int(np.argmin(lc + yc))
            sel.append(bm)
            sV += V[bm]
            sY += CY[bm]

        if MODE in ("round0_no_F", "no_B_l2Y"):
            for _ in range(15):
                imp = False
                for s in range(8):
                    om = sel[s]
                    rV = sV - V[om]
                    rY = sY - CY[om]
                    lc = (np.sum(rV ** 2) + 2.0 * (V @ rV) + V_n2) / 64.0
                    if wY > 0:
                        a1 = 0.64 * ((rY[None, :, :] + CY) / 8.0) + 0.36 / 13.0
                        yc = wY * np.sum(np.sum(lg_a2[None, :, :] - gammaln(a1) + (a1 - a2[None, :, :]) * (digamma(a1) - dg1), axis=2), axis=1) / var_Y
                    else:
                        yc = 0.0
                    tot = lc + yc
                    bm = int(np.argmin(tot))
                    if bm != om and tot[bm] + 1e-12 < tot[om]:
                        sel[s] = bm
                        sV = rV + V[bm]
                        sY = rY + CY[bm]
                        imp = True
                if not imp:
                    break

        if MODE == "round0_no_F" and M > 1:
            Kt = min(M, 20)
            Vt = V[:Kt]
            Yt = CY[:Kt]
            pi, pj = np.triu_indices(Kt)
            Vp = Vt[pi] + Vt[pj]
            Vpn2 = np.sum(Vp ** 2, axis=1)
            Yp = Yt[pi] + Yt[pj]
            for _ in range(3):
                imp = False
                for s1 in range(8):
                    for s2 in range(s1 + 1, 8):
                        rV = sV - V[sel[s1]] - V[sel[s2]]
                        rY = sY - CY[sel[s1]] - CY[sel[s2]]
                        a1c = 0.64 * (sY / 8.0) + 0.36 / 13.0
                        cur = float(np.sum(sV ** 2)) / 64.0 + wY * float(np.sum(lg_a2 - gammaln(a1c) + (a1c - a2) * (digamma(a1c) - dg1))) / var_Y
                        lc = (np.sum(rV ** 2) + 2.0 * (Vp @ rV) + Vpn2) / 64.0
                        a1 = 0.64 * ((rY[None, :, :] + Yp) / 8.0) + 0.36 / 13.0
                        yc = wY * np.sum(np.sum(lg_a2[None, :, :] - gammaln(a1) + (a1 - a2[None, :, :]) * (digamma(a1) - dg1), axis=2), axis=1) / var_Y
                        tot = lc + yc
                        bp = int(np.argmin(tot))
                        if tot[bp] + 1e-11 < cur:
                            sel[s1] = int(pi[bp])
                            sel[s2] = int(pj[bp])
                            sV = rV + V[sel[s1]] + V[sel[s2]]
                            sY = rY + CY[sel[s1]] + CY[sel[s2]]
                            imp = True
                if not imp:
                    break

        return np.array([keys[i][0] for i in sel], dtype=np.int64), np.array([keys[i][1] for i in sel], dtype=np.int64)
