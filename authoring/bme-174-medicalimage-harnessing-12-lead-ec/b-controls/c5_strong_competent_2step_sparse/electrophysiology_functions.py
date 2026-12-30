"""Spatial duration template and inverse model."""
from warnings import warn
import numpy as np


class ElectrophysiologyAPDmap:
    def __init__(self, geometry):
        self.propagation_model = geometry
        self.apd_min_name, self.apd_max_name = "lo", "hi"
        self.parameter_name_list_in_order = ["lo", "hi", "ab", "tm", "tv", "pa"]

    def __repack_particle_params(self, parameter_particle):
        if len(parameter_particle) != len(self.parameter_name_list_in_order):
            warn('Parameter length definition not matching input!')
        param_dict = {}
        for param_i in range(len(self.parameter_name_list_in_order)):
            param_name = self.parameter_name_list_in_order[param_i]
            param_dict[param_name] = parameter_particle[param_i]
        return param_dict
    def generate_node_apd(self, parameter_particle):
        param_dict = self.__repack_particle_params(parameter_particle)
        apd_max = param_dict[self.apd_max_name]
        apd_min = param_dict[self.apd_min_name]
        node_vc = self.propagation_model.get_node_vc()
        vc_name_list = list(node_vc.keys())
        gradient_map_list = []
        for vc_name in vc_name_list:
            if vc_name in param_dict:
                gradient_map_list.append(node_vc[vc_name] * param_dict[vc_name])
        gradient_map = sum(gradient_map_list)
        normalised_gradient_map = (gradient_map - np.amin(gradient_map))/(np.amax(gradient_map) - np.amin(gradient_map) + 1e-8)
        return normalised_gradient_map * (apd_max - apd_min) + apd_min

    def fit(self, case, nominal, ecg):
        H_stack = _build_H_stack(ecg, float(case["scale"].item()), case["time"])
        M_inv = np.linalg.inv(case["mix"])
        obs_src = np.einsum("sl,blt->bst", M_inv, case["observed"])
        B = case["basis"]
        rho = float(case["rho"].item())
        sigma = case["sigma"]
        level = case["level"]

        def build_diff_system(dY_src, r_src, B_sub, w_prec):
            K = B_sub.shape[1]
            # Mean-subtract in whitened space to remove constant offset (1-rho)*c (drops t=0!)
            yw = r_src[:, :, 1:] - rho * r_src[:, :, :-1]
            yw_c = yw - np.sum(w_prec[:, :, 1:] * yw, axis=2, keepdims=True) / (np.sum(w_prec[:, :, 1:], axis=2, keepdims=True) + 1e-12)
            H = np.zeros((2 * K, 2 * K), dtype=np.float64)
            g = np.zeros(2 * K, dtype=np.float64)
            for b in range(4):
                Jd = np.einsum("stn,nk->stk", dY_src[b], B_sub)
                Wd = Jd[:, 1:, :] - rho * Jd[:, :-1, :]
                lb = level[b]
                for s in range(8):
                    ws = w_prec[b, s, 1:]
                    iv = ws / (sigma[b, s] ** 2)
                    wm = np.sum(ws[:, None] * Wd[s], axis=0, keepdims=True) / (np.sum(ws) + 1e-12)
                    Wc = Wd[s] - wm
                    A = Wc.T @ (iv[:, None] * Wc)
                    gd = Wc.T @ (iv * yw_c[b, s])
                    H[:K, :K] += A; H[:K, K:] += lb * A
                    H[K:, :K] += lb * A; H[K:, K:] += (lb * lb) * A
                    g[:K] += gd; g[K:] += lb * gd
            return H, g, yw_c

        # Step 1: Linearize at (nominal, reserve) and score all 32 columns with Huber weights
        D0 = np.clip(nominal, 150.0, 400.0)
        R0 = np.clip(case["reserve"], 0.0, np.minimum(100.0, 450.0 - D0))
        Y0, dY0 = _fwd_and_jac(case, H_stack, D0, R0)
        r0 = obs_src - np.einsum("sl,blt->bst", M_inv, Y0)
        yw0 = r0[:, :, 1:] - rho * r0[:, :, :-1]
        z0 = (yw0 - np.median(yw0, axis=2, keepdims=True)) / sigma[:, :, None]
        w_prec = np.ones((4, 8, 81), dtype=np.float64)
        w_prec[:, :, 1:] = np.minimum(1.0, 2.5 / (np.abs(z0) + 1e-12))
        dY_src0 = np.einsum("sl,bltn->bstn", M_inv, dY0)
        H37, g37, _ = build_diff_system(dY_src0, r0, B, w_prec)
        P05 = np.zeros(74); P05[:5] = 1.0 / 16.0; P05[37:42] = 1.0 / 9.0
        Q = H37 + np.diag(P05)

        # Greedy forward 4-of-32 selection on linearized Step-1 quadratic
        selected = []
        for _ in range(4):
            bc, bv = -1, -1e30
            for c in range(5, 37):
                if c in selected:
                    continue
                idx = np.r_[np.arange(5), selected + [c], 37 + np.arange(5), 37 + np.array(selected + [c])]
                th = np.linalg.solve(Q[np.ix_(idx, idx)] + 1e-6 * np.eye(len(idx)), g37[idx])
                val = float(g37[idx] @ th)
                if val > bv:
                    bv, bc = val, c
            selected.append(bc)
        act = np.r_[np.arange(5), sorted(selected)]
        Ba = B[:, act]

        # Step 2: 4 damped Huber-IRLS GN iterations on the selected 9 columns
        ad_s = np.zeros(9, dtype=np.float64); ar_s = np.zeros(9, dtype=np.float64)
        P_sub = np.zeros(18); P_sub[:5] = 1.0 / 16.0; P_sub[9:14] = 1.0 / 9.0
        for it in range(5):
            D = np.clip(nominal + Ba @ ad_s, 150.0, 400.0)
            R = np.clip(case["reserve"] + Ba @ ar_s, 0.0, np.minimum(100.0, 450.0 - D))
            Y, dY = _fwd_and_jac(case, H_stack, D, R)
            r_src = obs_src - np.einsum("sl,blt->bst", M_inv, Y)
            yw = r_src[:, :, 1:] - rho * r_src[:, :, :-1]
            z = (yw - np.median(yw, axis=2, keepdims=True)) / sigma[:, :, None]
            w_prec[:, :, 1:] = np.minimum(1.0, 2.0 / (np.abs(z) + 1e-12))
            dY_src = np.einsum("sl,bltn->bstn", M_inv, dY)
            H, g, _ = build_diff_system(dY_src, r_src, Ba, w_prec)
            step = np.linalg.solve(H + np.diag(P_sub) + 1e-4 * np.eye(18), g - P_sub * np.r_[ad_s, ar_s])
            damp = min(1.0, 15.0 / (float(np.max(np.abs(step))) + 1e-12))
            ad_s += damp * step[:9]; ar_s += damp * step[9:]
        D = np.clip(nominal + Ba @ ad_s, 150.0, 400.0)
        R = np.clip(case["reserve"] + Ba @ ar_s, 0.0, np.minimum(100.0, 450.0 - D))
        return D.astype(np.float64), R.astype(np.float64)

def _build_H_stack(ecg, scale, t_grid):
    N = ecg.geometry.xyz.shape[0]
    tet = ecg.tetra
    lead_mat = np.zeros((8, 10), dtype=np.float64)
    lead_mat[0, 0] = 1.0; lead_mat[0, 1] = -1.0
    lead_mat[1, 2] = 1.0; lead_mat[1, 1] = -1.0
    for k in range(6):
        lead_mat[2 + k, 4 + k] = 1.0
        lead_mat[2 + k, 0:3] = -1.0 / 3.0
    w = np.einsum("kec,eca->kea", ecg.dr, ecg.dxyz)
    wl = np.einsum("lk,kea->lea", lead_mat, w) * float(scale)
    L = np.zeros((8, N), dtype=np.float64)
    for a in range(3):
        np.add.at(L, (slice(None), tet[:, a]), wl[:, :, a])
    np.add.at(L, (slice(None), tet[:, 3]), -wl.sum(axis=2))
    smooth_times = np.arange(100, 441, 20, dtype=np.int64)
    counts = np.array([int(np.sum(smooth_times <= t)) for t in t_grid], dtype=np.int64)
    uniq_k = np.unique(counts)
    max_k = int(uniq_k.max())
    ST = ecg.geometry.S.T.tocsr()
    H_by_k = {}
    cur = L.T.copy()
    for k in range(max_k + 1):
        if k in uniq_k:
            H_by_k[k] = cur.T.copy()
        if k < max_k:
            cur = ST @ cur
    return np.stack([H_by_k[int(k)] for k in counts], axis=0)


def _fwd_and_jac(case, H_stack, D, R):
    table = case["table"]; lat = case["lat"]; level = case["level"]; t_grid = case["time"]
    N = len(D); T = len(t_grid)
    Y = np.zeros((4, 8, T), dtype=np.float64)
    dY = np.zeros((4, 8, T, N), dtype=np.float64)
    for b in range(4):
        apd = np.clip(D + level[b] * R, 150.0, 450.0)
        x = (apd - 150.0) / 3.0
        j0 = np.minimum(np.floor(x).astype(np.int64), 99)
        wf = x - j0
        ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
        v0 = table[j0[:, None], ages]; v1 = table[j0[:, None] + 1, ages]
        V = (1.0 - wf[:, None]) * v0 + wf[:, None] * v1
        dV = (v1 - v0) / 3.0
        Y[b] = np.einsum("tln,nt->lt", H_stack, V)
        dY[b] = np.einsum("tln,nt->ltn", H_stack, dV)
    return Y, dY
