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
        a_vec = np.full(81, 1.0 - rho, dtype=np.float64); a_vec[0] = 1.0
        prior_diag = np.zeros(74, dtype=np.float64)
        prior_diag[:5] = 1.0 / 16.0; prior_diag[5:37] = 1.0 / 60.5
        prior_diag[37:42] = 1.0 / 9.0; prior_diag[42:74] = 1.0 / 36.125

        def offsets_innov(r_src, wp):
            yw = np.empty_like(r_src)
            yw[:, :, 0] = r_src[:, :, 0]
            yw[:, :, 1:] = r_src[:, :, 1:] - rho * r_src[:, :, :-1]
            iv = wp / (sigma[:, :, None] ** 2)
            denom = 100.0 + np.sum(iv * (a_vec[None, None, :] ** 2), axis=2)
            c_hat = np.sum(iv * yw * a_vec[None, None, :], axis=2) / denom
            eps = yw - c_hat[:, :, None] * a_vec[None, None, :]
            return c_hat, eps, yw

        def eval_obj(ad_v, ar_v, wp):
            D = np.clip(nominal + B @ ad_v, 150.0, 400.0)
            R = np.clip(case["reserve"] + B @ ar_v, 0.0, np.minimum(100.0, 450.0 - D))
            Y, _ = _fwd_and_jac(case, H_stack, D, R)
            r_src = obs_src - np.einsum("sl,blt->bst", M_inv, Y)
            c_hat, eps, _ = offsets_innov(r_src, wp)
            th = np.r_[ad_v, ar_v]
            return 0.5 * float(np.sum(wp * (eps / sigma[:, :, None]) ** 2)) + 50.0 * float(np.sum(c_hat ** 2)) + 0.5 * float(np.sum(prior_diag * th * th))

        ad = np.zeros(37, dtype=np.float64); ar = np.zeros(37, dtype=np.float64)
        w_prec = np.ones((4, 8, 81), dtype=np.float64)
        lam = 1e-1
        for it in range(12):
            D = np.clip(nominal + B @ ad, 150.0, 400.0)
            R = np.clip(case["reserve"] + B @ ar, 0.0, np.minimum(100.0, 450.0 - D))
            Y, dY = _fwd_and_jac(case, H_stack, D, R)
            r_src = obs_src - np.einsum("sl,blt->bst", M_inv, Y)
            _, eps, yw = offsets_innov(r_src, w_prec)
            z = eps / sigma[:, :, None]
            mad = max(1.0, float(np.median(np.abs(z))) / 0.6745) if it < 4 else 1.0
            zs = z / mad
            w_prec = 3.0 / (3.0 + zs * zs)
            f_cur = eval_obj(ad, ar, w_prec)
            dY_src = np.einsum("sl,bltn->bstn", M_inv, dY)
            iv_all = w_prec / (sigma[:, :, None] ** 2)
            H = np.zeros((74, 74), dtype=np.float64); g = np.zeros(74, dtype=np.float64)
            for b in range(4):
                Jd = np.einsum("stn,nk->stk", dY_src[b], B)
                Wd = np.empty_like(Jd); Wd[:, 0, :] = Jd[:, 0, :]; Wd[:, 1:, :] = Jd[:, 1:, :] - rho * Jd[:, :-1, :]
                lb = level[b]
                for s in range(8):
                    iv = iv_all[b, s]
                    H_cc = 100.0 + float(np.dot(iv, a_vec * a_vec))
                    iv_w = iv[:, None] * Wd[s]
                    h_cd = a_vec @ iv_w
                    A_s = (Wd[s].T @ iv_w) - np.outer(h_cd, h_cd) / H_cc
                    y_s = yw[b, s]
                    g_d = (y_s @ iv_w) - (float(np.dot(iv * a_vec, y_s)) / H_cc) * h_cd
                    H[:37, :37] += A_s; H[:37, 37:] += lb * A_s
                    H[37:, :37] += lb * A_s; H[37:, 37:] += (lb * lb) * A_s
                    g[:37] += g_d; g[37:] += lb * g_d
            th = np.r_[ad, ar]
            rhs = g - prior_diag * th
            dH = np.diag(H)
            for _ in range(6):
                step = np.linalg.solve(H + np.diag(prior_diag + lam * (dH + 1e-3)), rhs)
                if eval_obj(ad + step[:37], ar + step[37:], w_prec) < f_cur:
                    ad += step[:37]; ar += step[37:]
                    lam = max(lam * 0.3, 1e-6)
                    break
                lam = min(lam * 5.0, 1e4)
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
