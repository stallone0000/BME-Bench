"""Run independent Round 2 discrimination controls against frozen tasks/.../tests/."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks" / "bme-236-bioinformati-molpif-a-parameter-in"
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = ROOT / "authoring" / "bme-236-bioinformati-molpif-a-parameter-in"
R1_CTRL_DIR = AUTH_DIR / "b-controls" / "r1_controls"
R2_CTRL_DIR = AUTH_DIR / "b-controls" / "r2_controls"
IMAGE = "bmebench-b-bme-236-bioinformati-molpif-a-parameter-in:verify"

ORIG_MODEL = (ENV_DIR / "core" / "models" / "model.py").read_text(encoding="utf-8")
PREFIX_MARKER = "    def interdependency_modeling("
PREFIX_END = ORIG_MODEL.index(PREFIX_MARKER) + len(PREFIX_MARKER)
MODEL_PREFIX = ORIG_MODEL[:PREFIX_END]

COMMON_BODY = r'''self, case):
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
        obs = case["obs"].copy()
        simplex = case["simplex"].copy()
        kinds = case["kinds"][:N]
        restraint = case["restraint"]
        sd = case["sd"]
        readout = case["readout"]
        pocket = case["pocket"]

        if case["load"].shape[1] == 9 and CTRL_MODE != "no_drift":
            d_hat = self._estimate_drift(case["load"], case["standard"], case["noise"])
            obs = obs - d_hat[:, :3]
            log_q = np.log(simplex) - d_hat[:, 3:]
            log_q -= np.max(log_q, axis=1, keepdims=True)
            log_q = np.maximum(log_q, -680.0)
            q = np.exp(log_q)
            simplex = q / np.sum(q, axis=1, keepdims=True)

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
        n_samp = 192
        max_c = H + n_samp + 4
        ch = np.zeros(max_c, dtype=np.int32)
        cp = np.zeros((max_c, N), dtype=np.int32)
        clp = np.zeros(max_c, dtype=np.float64)
        nc = np.zeros(1, dtype=np.int32)
        seed_bytes = hashlib.blake2b(
            case["obs"].tobytes() + case["simplex"].tobytes() + restraint.tobytes(),
            digest_size=8,
        ).digest()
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
        cands = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:96]
        self._last_cache = (cands, J)
        return mass, bonds

    def _fit_segment_ols(self, load_s, std_s, noi_s):
        # load_s: (m, 9), std_s: (m, 8, 16), noi_s: (m, 8, 16)
        m = load_s.shape[0]
        u = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
        X = np.empty((m * 8, 3), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1] = np.repeat(u, 8)
        X[:, 2] = load_s[:, :8].reshape(-1)
        Y = std_s.reshape(m * 8, 16)
        S = noi_s.reshape(m * 8, 16)
        valid = S > 0.0
        w = np.where(valid, 1.0 / np.where(valid, S * S, 1.0), 0.0)  # (K, 16)
        # Prior precision
        scales = np.r_[np.ones(3), np.full(13, 3.5)]
        p_sd = np.array([0.78, 0.095, 0.57], dtype=np.float64)[:, None] * scales[None, :]
        P0 = 1.0 / (p_sd * p_sd)  # (3, 16)
        # Normal equations per channel: A_c = X^T diag(w_c) X + diag(P0_c)
        # X: (K, 3), w: (K, 16)
        Xw = X[:, :, None] * w[:, None, :]  # (K, 3, 16)
        A = np.einsum("ki,kjc->cij", X, Xw)  # (16, 3, 3)
        A[:, 0, 0] += P0[0]
        A[:, 1, 1] += P0[1]
        A[:, 2, 2] += P0[2]
        rhs = np.einsum("kic,kc->ci", Xw, Y)  # (16, 3)
        beta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]  # (16, 3)
        X_pred = np.column_stack([np.ones(m), u, load_s[:, 8]])
        pred = X_pred @ beta.T  # (m, 16)
        return pred, beta

    def _fit_segment_huber(self, load_s, std_s, noi_s):
        m = load_s.shape[0]
        u = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
        X = np.empty((m * 8, 3), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1] = np.repeat(u, 8)
        X[:, 2] = load_s[:, :8].reshape(-1)
        Y = std_s.reshape(m * 8, 16)
        S = noi_s.reshape(m * 8, 16)
        valid = S > 0.0
        inv_s = np.where(valid, 1.0 / np.where(valid, S, 1.0), 0.0)
        base_w = inv_s * inv_s
        scales = np.r_[np.ones(3), np.full(13, 3.5)]
        p_sd = np.array([0.78, 0.095, 0.57], dtype=np.float64)[:, None] * scales[None, :]
        P0 = 1.0 / (p_sd * p_sd)
        # Initialize with median-centered / Huber IRLS
        w = base_w.copy()
        delta = 1.5
        for it in range(6):
            Xw = X[:, :, None] * w[:, None, :]
            A = np.einsum("ki,kjc->cij", X, Xw)
            A[:, 0, 0] += P0[0]
            A[:, 1, 1] += P0[1]
            A[:, 2, 2] += P0[2]
            rhs = np.einsum("kic,kc->ci", Xw, Y)
            beta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            res = (Y - X @ beta.T) * inv_s  # standardized residuals
            ares = np.abs(res)
            # Tukey/Huber hybrid for strong outlier rejection
            hw = np.where(ares <= delta, 1.0, delta / np.maximum(ares, 1e-12))
            hw = np.where(ares > 4.5, 1.0 / 144.0, hw)
            w = base_w * hw
        # Penalized robust loss across all 16 channels
        res = (Y - X @ beta.T) * inv_s
        ares = np.abs(res)
        huber_loss = np.where(ares <= delta, 0.5 * ares * ares, delta * (ares - 0.5 * delta))
        huber_loss = np.minimum(huber_loss, 8.0)
        loss = float(np.sum(np.where(valid, huber_loss, 0.0)))
        # Prior penalty
        loss += 0.5 * float(np.sum(P0.T * (beta * beta)))
        X_pred = np.column_stack([np.ones(m), u, load_s[:, 8]])
        pred = X_pred @ beta.T
        return pred, loss

    def _fit_segment_mix12(self, load_s, std_s, noi_s):
        # Exact 12x contamination EM (both individual + whole-standard) + Laplace log marginal likelihood!
        m = load_s.shape[0]
        K = m * 8
        u = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
        X = np.empty((K, 3), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1] = np.repeat(u, 8)
        X[:, 2] = load_s[:, :8].reshape(-1)
        Y = std_s.reshape(K, 16)
        S = noi_s.reshape(K, 16)
        valid = S > 0.0
        inv_s = np.where(valid, 1.0 / np.where(valid, S, 1.0), 0.0)
        base_w = inv_s * inv_s
        scales = np.r_[np.ones(3), np.full(13, 3.5)]
        p_sd = np.array([0.78, 0.095, 0.57], dtype=np.float64)[:, None] * scales[None, :]
        P0 = 1.0 / (p_sd * p_sd)
        log_det_P0 = float(np.sum(np.log(P0)))

        p_whole = 0.036
        p_ind = 0.048
        log_12 = np.log(12.0)
        inv144 = 1.0 / 144.0

        # Start with Huber weights for robust init
        w = base_w.copy()
        for it in range(8):
            Xw = X[:, :, None] * w[:, None, :]
            A = np.einsum("ki,kjc->cij", X, Xw)
            A[:, 0, 0] += P0[0]
            A[:, 1, 1] += P0[1]
            A[:, 2, 2] += P0[2]
            rhs = np.einsum("kic,kc->ci", Xw, Y)
            beta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            r2 = ((Y - X @ beta.T) * inv_s) ** 2
            # Clean log-lik vs 12x log-lik per (k, c)
            ll_clean = -0.5 * r2
            ll_bad = -0.5 * r2 * inv144 - log_12
            # If whole standard is clean: each valid channel is independent mixture of (1-p_ind)*clean + p_ind*bad
            m_max = np.maximum(ll_clean + np.log(1.0 - p_ind), ll_bad + np.log(p_ind))
            ll_entry_mix = m_max + np.log(
                np.exp(ll_clean + np.log(1.0 - p_ind) - m_max)
                + np.exp(ll_bad + np.log(p_ind) - m_max)
            )
            ll_std_clean = np.log(1.0 - p_whole) + np.sum(np.where(valid, ll_entry_mix, 0.0), axis=1)
            ll_std_bad = np.log(p_whole) + np.sum(np.where(valid, ll_bad, 0.0), axis=1)
            s_max = np.maximum(ll_std_clean, ll_std_bad)
            log_p_std = s_max + np.log(np.exp(ll_std_clean - s_max) + np.exp(ll_std_bad - s_max))
            post_whole_bad = np.exp(ll_std_bad - log_p_std)  # (K,)
            post_ind_bad_given_clean = np.exp(ll_bad + np.log(p_ind) - ll_entry_mix)  # (K, 16)
            post_bad = post_whole_bad[:, None] + (1.0 - post_whole_bad[:, None]) * post_ind_bad_given_clean
            w = base_w * ((1.0 - post_bad) + post_bad * inv144)

        # Laplace approximation to log marginal likelihood
        Xw = X[:, :, None] * w[:, None, :]
        A = np.einsum("ki,kjc->cij", X, Xw)
        A[:, 0, 0] += P0[0]
        A[:, 1, 1] += P0[1]
        A[:, 2, 2] += P0[2]
        sign, logdetA = np.linalg.slogdet(A)
        prior_quad = 0.5 * float(np.sum(P0.T * (beta * beta)))
        log_ev = float(np.sum(log_p_std)) - prior_quad + 0.5 * (log_det_P0 - float(np.sum(logdetA)))
        X_pred = np.column_stack([np.ones(m), u, load_s[:, 8]])
        pred = X_pred @ beta.T
        return pred, log_ev

    def _estimate_drift(self, load, standard, noise):
        N = load.shape[0]
        if CTRL_MODE == "ols_global":
            pred, _ = self._fit_segment_ols(load, standard, noise)
            return pred
        if CTRL_MODE == "huber_single":
            pred, _ = self._fit_segment_huber(load, standard, noise)
            return pred
        # Enumerate valid segmentations: 1, 2, or 3 intervals of length >= 3
        segs = [(0, N)]
        parts = [[(0, N)]]
        for c1 in range(3, N - 2):
            parts.append([(0, c1), (c1, N)])
            segs.append((0, c1))
            segs.append((c1, N))
            for c2 in range(c1 + 3, N - 2):
                parts.append([(0, c1), (c1, c2), (c2, N)])
                segs.append((c1, c2))
                segs.append((c2, N))
        uniq_segs = sorted(set(segs))
        cache = {}
        for a, b in uniq_segs:
            if CTRL_MODE == "shared_bp_huber":
                cache[(a, b)] = self._fit_segment_huber(load[a:b], standard[a:b], noise[a:b])
            else:
                cache[(a, b)] = self._fit_segment_mix12(load[a:b], standard[a:b], noise[a:b])

        if CTRL_MODE == "shared_bp_huber":
            best_score = float("inf")
            best_part = None
            for pt in parts:
                # BIC penalty for extra segment: 3*16=48 params per extra segment
                sc = sum(cache[s][1] for s in pt) + (len(pt) - 1) * 48.0 * 0.5 * np.log(max(N * 8, 2))
                if sc < best_score:
                    best_score = sc
                    best_part = pt
            out = np.empty((N, 16), dtype=np.float64)
            for a, b in best_part:
                out[a:b] = cache[(a, b)][0]
            return out
        else:
            # BMA over segmentations using exact Laplace evidence
            # Uniform prior over K in {1, 2, 3} (or equal over available K)
            by_k = {}
            for pt in parts:
                by_k.setdefault(len(pt), []).append(pt)
            n_k = len(by_k)
            log_ws = []
            for pt in parts:
                lp = -np.log(n_k) - np.log(len(by_k[len(pt)]))
                log_ws.append(lp + sum(cache[s][1] for s in pt))
            log_ws = np.array(log_ws, dtype=np.float64)
            ws = np.exp(log_ws - np.max(log_ws))
            ws /= np.sum(ws)
            out = np.zeros((N, 16), dtype=np.float64)
            for w_p, pt in zip(ws, parts):
                if w_p < 1e-9:
                    continue
                for a, b in pt:
                    out[a:b] += w_p * cache[(a, b)][0]
            return out

    def sample(self, case, contacts, mass, bonds):
        import math
        from scipy.special import gammaln, digamma
        cands, J_free = self._last_cache
        keys = [k for k, _ in cands]
        H, N, _ = mass.shape
        M = len(keys)
        if M == 1:
            return np.full(8, keys[0][0], dtype=np.int64), np.tile(np.array(keys[0][1], dtype=np.int64), (8, 1))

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
        var_X = max(0.04 * N, float(np.sum(np.einsum("hia,had->id", mass, x3 ** 2) - mu_X ** 2)))
        mu_Y = np.einsum("hia,ak->ik", mass, Y_tbl)
        eye13 = np.eye(13, dtype=np.float64)
        var_Y = max(0.1 * N, sum(float(np.sum(mu_Y[:, k] * dkl_rows(np.broadcast_to(eye13[k], (N, 13)), mu_Y))) for k in range(13)))
        mu_B = bonds
        var_B = max(0.025 * N, float(np.sum(mu_B * (1.0 - mu_B))))
        mu_R = np.einsum("hia,hap->ip", mass, R_tbl)
        var_R = max(0.015 * N, float(np.sum(np.einsum("hia,hap->ip", mass, R_tbl ** 2) - mu_R ** 2)))
        mu_F = np.einsum("hia,ak,heap->ikep", mass, Y_tbl, J_free)
        var_joint = float(np.sum(mass * (1.0 - mass)))
        var_F = max(0.003 * N, float(np.sum(np.einsum("hia,ak,heap->ikep", mass, Y_tbl, J_free ** 2) - mu_F ** 2)) + 0.05 * var_joint)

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
            Fm = np.zeros_like(mu_F)
            for i in range(N):
                Fm[i, kinds[A[i]]] = J_free[h, :, A[i], :]
            CF[m] = (Fm - mu_F).ravel() / math.sqrt(var_F)

        V = np.hstack([CX, CB, CR, CF])
        V_n2 = np.sum(V ** 2, axis=1)
        a2 = 0.64 * mu_Y + 0.36 / 13.0
        lg_a2 = gammaln(a2)
        dg1 = digamma(1.0)

        sel = []
        sV = np.zeros(V.shape[1], dtype=np.float64)
        sY = np.zeros((N, 13), dtype=np.float64)
        for k in range(1, 9):
            lc = (np.sum(sV ** 2) + 2.0 * (V @ sV) + V_n2) / (k * k)
            a1 = 0.64 * ((sY[None, :, :] + CY) / k) + 0.36 / 13.0
            yc = np.sum(np.sum(lg_a2[None, :, :] - gammaln(a1) + (a1 - a2[None, :, :]) * (digamma(a1) - dg1), axis=2), axis=1) / var_Y
            bm = int(np.argmin(lc + yc))
            sel.append(bm)
            sV += V[bm]
            sY += CY[bm]

        for _ in range(12):
            imp = False
            for s in range(8):
                om = sel[s]
                rV = sV - V[om]
                rY = sY - CY[om]
                lc = (np.sum(rV ** 2) + 2.0 * (V @ rV) + V_n2) / 64.0
                a1 = 0.64 * ((rY[None, :, :] + CY) / 8.0) + 0.36 / 13.0
                yc = np.sum(np.sum(lg_a2[None, :, :] - gammaln(a1) + (a1 - a2[None, :, :]) * (digamma(a1) - dg1), axis=2), axis=1) / var_Y
                tot = lc + yc
                bm = int(np.argmin(tot))
                if bm != om and tot[bm] + 1e-12 < tot[om]:
                    sel[s] = bm
                    sV = rV + V[bm]
                    sY = rY + CY[bm]
                    imp = True
            if not imp:
                break

        return np.array([keys[i][0] for i in sel], dtype=np.int64), np.array([keys[i][1] for i in sel], dtype=np.int64)
'''

BYPASS_MODEL = MODEL_PREFIX + r'''self, case):
        H = case["xyz"].shape[0]
        N = case["obs"].shape[0]
        mass = np.full((H, N, N), 1.0 / (H * N), dtype=np.float64)
        bonds = np.zeros((N, N), dtype=np.float64)
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        N = case["obs"].shape[0]
        return np.zeros(8, dtype=np.int64), np.tile(np.arange(N, dtype=np.int64), (8, 1))


class _FakeSmearing:
    def double(self):
        return self
    def __call__(self, dist):
        import torch
        out = torch.zeros((dist.numel(), 20), dtype=torch.float64)
        out[:, 10] = torch.exp(-0.5 * (dist.reshape(-1) - 3.5) ** 2)
        return out

GaussianSmearing = _FakeSmearing
'''


def run_one(name: str, model_src: str = None):
    log_dir = R2_CTRL_DIR / f"logs_{name}"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)

    binds = [
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    if model_src is not None:
        mp = R2_CTRL_DIR / f"model_{name}.py"
        mp.write_text(model_src, encoding="utf-8")
        binds.extend(["-v", f"{mp}:/workspace/core/models/model.py:ro"])
        so = R1_CTRL_DIR / "libctrl_dp.so"
        if so.exists():
            binds.extend(["-v", f"{so}:/workspace/core/models/libctrl_dp.so:ro"])

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        *binds,
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    dt = time.perf_counter() - t0
    rew = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").exists() else "MISSING"
    res = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
    print(f"=== {name}: reward={rew} ({dt:.1f}s) counts={res.get('counts')} ===")
    if "pooled" in res.get("metrics", {}):
        pm = res["metrics"]["pooled"]
        print("  POOLED:", " ".join(f"{k}={pm[k]:.5f}" for k in "XYBRF"))
    if res.get("families"):
        failed_fams = [f for f, v in res["families"].items() if not v["passed"]]
        print(f"  Failed families ({len(failed_fams)}): {failed_fams}")
    return {"name": name, "reward": rew, "wall_sec": dt, "counts": res.get("counts"), "metrics": res.get("metrics"), "families": res.get("families")}


def main():
    R2_CTRL_DIR.mkdir(parents=True, exist_ok=True)
    # Ensure libctrl_dp.so is compiled for this container
    so_path = R1_CTRL_DIR / "libctrl_dp.so"
    if not so_path.exists():
        subprocess.run([
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{R1_CTRL_DIR}:/work",
            IMAGE,
            "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "/work/ctrl_dp.cpp", "-o", "/work/libctrl_dp.so"
        ], check=True)

    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "ctrl1_nop",
        "ctrl2_bypass_shadow_gs",
        "ctrl3_r1_winner_no_drift",
        "ctrl4_strong_ols_global",
        "ctrl5_strong_huber_single",
        "ctrl6_strong_shared_bp_huber",
        "ctrl7_strong_shared_bp_mix12_bma",
    ]
    modes = {
        "ctrl1_nop": None,
        "ctrl2_bypass_shadow_gs": BYPASS_MODEL,
        "ctrl3_r1_winner_no_drift": f"CTRL_MODE = 'no_drift'\n" + MODEL_PREFIX + COMMON_BODY,
        "ctrl4_strong_ols_global": f"CTRL_MODE = 'ols_global'\n" + MODEL_PREFIX + COMMON_BODY,
        "ctrl5_strong_huber_single": f"CTRL_MODE = 'huber_single'\n" + MODEL_PREFIX + COMMON_BODY,
        "ctrl6_strong_shared_bp_huber": f"CTRL_MODE = 'shared_bp_huber'\n" + MODEL_PREFIX + COMMON_BODY,
        "ctrl7_strong_shared_bp_mix12_bma": f"CTRL_MODE = 'shared_bp_mix12_bma'\n" + MODEL_PREFIX + COMMON_BODY,
    }
    # IMPORTANT: CTRL_MODE must go AFTER the digest-checked prefix!
    for k in list(modes.keys()):
        if k.startswith("ctrl3") or k.startswith("ctrl4") or k.startswith("ctrl5") or k.startswith("ctrl6") or k.startswith("ctrl7"):
            mname = {
                "ctrl3_r1_winner_no_drift": "no_drift",
                "ctrl4_strong_ols_global": "ols_global",
                "ctrl5_strong_huber_single": "huber_single",
                "ctrl6_strong_shared_bp_huber": "shared_bp_huber",
                "ctrl7_strong_shared_bp_mix12_bma": "shared_bp_mix12_bma",
            }[k]
            modes[k] = MODEL_PREFIX + COMMON_BODY + f"\nCTRL_MODE = {mname!r}\n"

    summary = {}
    summary_path = R2_CTRL_DIR / "r2_controls_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    for name in targets:
        summary[name] = run_one(name, modes[name])
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
