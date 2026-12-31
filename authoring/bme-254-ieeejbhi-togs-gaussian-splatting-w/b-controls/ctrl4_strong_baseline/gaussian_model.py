#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
import ctypes
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from utils.general_utils import build_scaling_rotation


class GaussianModel:
    """Fixed scaffold, in activated units."""
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(0, 2, 1)
            return actual_covariance
        self.covariance_activation = build_covariance_from_scaling_rotation

    def __init__(self, scan):
        self.setup_functions()
        self.scan = scan
        self._xyz = scan['xyz']
        self._scaling = scan['scale']
        self._rotation = scan['rotation']
        self._opacity = scan['base'][:, None]
        self._time_opacity = np.zeros((len(self._xyz), len(scan['knots'])))

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return self._opacity

    @property
    def get_time_opacity(self):
        return self._time_opacity

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self._scaling, scaling_modifier, self._rotation)

    def fit(self, state):
        """Super-strong classical joint nonlinear solver (exact C++ adjoint + 9x9 bilinear bg
        + pseudo-Huber continuation + spatial/temporal Tikhonov smoothness), WITHOUT
        coupled hemodynamic bolus transit modeling."""
        lib = state["lib"]
        uv = state["uv"]
        axial = state["axial"]
        radial = state["radial"]
        W_t = state["W_t"]
        H = state["H"]

        img = np.ascontiguousarray(self.scan["image"], dtype=np.float64)
        base = np.ascontiguousarray(self.scan["base"], dtype=np.float64)
        branch = np.ascontiguousarray(self.scan["branch"], dtype=np.int64)

        F, N, _ = uv.shape
        K = W_t.shape[1]
        B = int(np.max(branch)) + 1
        G = 9

        if float(np.max(np.abs(img))) < 1e-12:
            return (
                np.zeros((N, K), dtype=np.float64),
                np.ones((B,), dtype=np.float64),
                np.zeros((F, 2), dtype=np.float64),
            )

        same_branch = (branch[1:] == branch[:-1])
        sp_idx = np.nonzero(same_branch)[0]

        size = [N * K, B, 2 * F, F * G * G]
        scale = np.repeat([1.0, 0.65, 0.72, 0.50], size)
        x = np.repeat([0.09, 1.0, 0.0, 0.0], size) / scale
        lo = np.repeat([0.0, 0.6, -2.0, -0.24], size) / scale
        hi = np.repeat([0.8, 1.4, 2.0, 0.24], size) / scale
        bounds = list(zip(lo, hi))

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int64)
        g_alpha = np.empty((F, N), dtype=np.float64)
        g_R = np.empty((B,), dtype=np.float64)
        g_D = np.empty((F, 2), dtype=np.float64)
        g_bg = np.empty((F, G * G), dtype=np.float64)

        splits = np.cumsum(size)[:-1]

        def unpack(vec):
            p, r, s, b = np.split(vec * scale, splits)
            return p.reshape(N, K), r, s.reshape(F, 2), b.reshape(F, G, G)

        def loss_fg(vec, delta):
            P, R, D, bg = unpack(vec)
            alpha = np.ascontiguousarray(base[None, :] + W_t @ P.T, dtype=np.float64)
            R_c = np.ascontiguousarray(R, dtype=np.float64)
            D_c = np.ascontiguousarray(D, dtype=np.float64)
            bg_c = np.ascontiguousarray(bg, dtype=np.float64)
            val = float(lib.eval_huber_fg(
                uv.ctypes.data_as(c_dp),
                axial.ctypes.data_as(c_dp),
                radial.ctypes.data_as(c_dp),
                alpha.ctypes.data_as(c_dp),
                branch.ctypes.data_as(c_ip),
                R_c.ctypes.data_as(c_dp),
                D_c.ctypes.data_as(c_dp),
                bg_c.ctypes.data_as(c_dp),
                img.ctypes.data_as(c_dp),
                ctypes.c_int32(F),
                ctypes.c_int32(N),
                ctypes.c_int32(B),
                ctypes.c_int32(H),
                ctypes.c_int32(G),
                ctypes.c_double(delta),
                g_alpha.ctypes.data_as(c_dp),
                g_R.ctypes.data_as(c_dp),
                g_D.ctypes.data_as(c_dp),
                g_bg.ctypes.data_as(c_dp),
            ))
            gP = g_alpha.T @ W_t
            gR = g_R.copy()
            gD = g_D.copy()
            gB = g_bg.reshape(F, G, G).copy()

            # Smoothness regularization (standard classical Tikhonov without hemodynamic bolus prior)
            val += 0.5 * 0.045 * float(np.sum((R - 1.0) ** 2))
            gR += 0.045 * (R - 1.0)

            val += 0.5 * 0.003 * float(np.sum(D * D))
            gD += 0.003 * D

            val += 0.5 * 1.5 * float(np.sum(bg * bg))
            gB += 1.5 * bg
            db1 = bg[:, 1:, :] - bg[:, :-1, :]
            val += 0.5 * 0.65 * float(np.sum(db1 * db1))
            gB[:, 1:, :] += 0.65 * db1
            gB[:, :-1, :] -= 0.65 * db1
            db2 = bg[:, :, 1:] - bg[:, :, :-1]
            val += 0.5 * 0.65 * float(np.sum(db2 * db2))
            gB[:, :, 1:] += 0.65 * db2
            gB[:, :, :-1] -= 0.65 * db2

            dt = P[:, 1:] - P[:, :-1]
            val += 0.5 * 0.04 * float(np.sum(dt * dt))
            gP[:, 1:] += 0.04 * dt
            gP[:, :-1] -= 0.04 * dt

            if len(sp_idx) > 0:
                ds = P[sp_idx + 1] - P[sp_idx]
                val += 0.5 * 0.50 * float(np.sum(ds * ds))
                np.add.at(gP, sp_idx + 1, 0.50 * ds)
                np.add.at(gP, sp_idx, -0.50 * ds)

            grad = np.concatenate([gP.ravel(), gR.ravel(), gD.ravel(), gB.ravel()]) * scale
            return val, grad

        for delta, maxit in ((0.14, 18), (0.055, 28), (0.042, 22)):
            x, _, _ = fmin_l_bfgs_b(loss_fg, x, args=(delta,), bounds=bounds, maxiter=maxit, factr=1e5, m=8)

        P, R, D, _ = unpack(x)
        return (
            np.clip(P, 0.0, 0.8).astype(np.float64),
            np.clip(R, 0.6, 1.4).astype(np.float64),
            np.clip(D, -2.0, 2.0).astype(np.float64),
        )
