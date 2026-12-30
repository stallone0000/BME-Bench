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
        B = case["basis"]
        obs = case["observed"]
        level = case["level"]
        ad = np.zeros(37, dtype=np.float64)
        ar = np.zeros(37, dtype=np.float64)
        prior_diag = np.zeros(74, dtype=np.float64)
        prior_diag[:5] = 1.0 / 16.0; prior_diag[5:37] = 1.0 / 60.5
        prior_diag[37:42] = 1.0 / 9.0; prior_diag[42:74] = 1.0 / 36.125
        # Naive mean-centered lead-space residuals ignoring mix and rho!
        sig_eff = float(np.mean(case["sigma"]))
        for it in range(8):
            D = np.clip(nominal + B @ ad, 150.0, 400.0)
            R = np.clip(case["reserve"] + B @ ar, 0.0, np.minimum(100.0, 450.0 - D))
            Y, dY = _fwd_and_jac(case, H_stack, D, R)
            res = obs - Y
            res = res - res.mean(axis=2, keepdims=True)
            z = res / (sig_eff + 1e-9)
            w = 3.0 / (3.0 + z * z)
            H = np.zeros((74, 74), dtype=np.float64)
            g = np.zeros(74, dtype=np.float64)
            for b in range(4):
                Jd = np.einsum("ltn,nk->ltk", dY[b], B)
                Jd = Jd - Jd.mean(axis=1, keepdims=True)
                lb = level[b]
                for l in range(8):
                    wl = w[b, l] / (sig_eff ** 2)
                    A = Jd[l].T @ (wl[:, None] * Jd[l])
                    gd = Jd[l].T @ (wl * res[b, l])
                    H[:37, :37] += A; H[:37, 37:] += lb * A
                    H[37:, :37] += lb * A; H[37:, 37:] += (lb * lb) * A
                    g[:37] += gd; g[37:] += lb * gd
            th = np.r_[ad, ar]
            step = np.linalg.solve(H + np.diag(prior_diag) + 1e-2 * np.eye(74), g - prior_diag * th)
            damp = min(1.0, 12.0 / (float(np.max(np.abs(step))) + 1e-12))
            ad += damp * step[:37]; ar += damp * step[37:]
        D = np.clip(nominal + B @ ad, 150.0, 400.0)
        R = np.clip(case["reserve"] + B @ ar, 0.0, np.minimum(100.0, 450.0 - D))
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
