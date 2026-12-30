#!/usr/bin/env python3
"""Generate 5 independent wrong-control workspace patches for Role B discrimination testing.

Stored privately in authoring/.../b-controls/, NEVER inside tasks/.
"""
import pathlib

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-174-medicalimage-harnessing-12-lead-ec/environment")
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-174-medicalimage-harnessing-12-lead-ec/b-controls")

EP_PREFIX = (ENV_DIR / "electrophysiology_functions.py").read_bytes()[:1556].decode("utf-8")
ECG_PREFIX = (ENV_DIR / "ecg_functions.py").read_bytes()[:2199].decode("utf-8")

# Exact valid upstream predict() body (used by controls 3, 4, 5 so they fail ONLY on inverse-modeling quality!)
EXACT_PREDICT_BODY = '''    def predict(self, case, baseline, response):
        """Return calibrated clean signals of shape (B,8,T)."""
        table = case["table"]
        lat = case["lat"]
        level = case["level"]
        t_grid = case["time"]
        scale = float(case["scale"].item())
        N = len(baseline)
        tet = self.tetra
        lead_mat = np.zeros((8, 10), dtype=np.float64)
        lead_mat[0, 0] = 1.0; lead_mat[0, 1] = -1.0
        lead_mat[1, 2] = 1.0; lead_mat[1, 1] = -1.0
        for k in range(6):
            lead_mat[2 + k, 4 + k] = 1.0
            lead_mat[2 + k, 0:3] = -1.0 / 3.0
        w = np.einsum("kec,eca->kea", self.dr, self.dxyz)
        wl = np.einsum("lk,kea->lea", lead_mat, w) * scale
        L = np.zeros((8, N), dtype=np.float64)
        for a in range(3):
            np.add.at(L, (slice(None), tet[:, a]), wl[:, :, a])
        np.add.at(L, (slice(None), tet[:, 3]), -wl.sum(axis=2))

        smooth_times = np.arange(100, 441, 20, dtype=np.int64)
        counts = np.array([int(np.sum(smooth_times <= t)) for t in t_grid], dtype=np.int64)
        uniq_k = np.unique(counts)
        max_k = int(uniq_k.max())
        ST = self.geometry.S.T.tocsr()
        H_by_k = {}
        cur = L.T.copy()
        for k in range(max_k + 1):
            if k in uniq_k:
                H_by_k[k] = cur.T.copy()
            if k < max_k:
                cur = ST @ cur
        H_stack = np.stack([H_by_k[int(k)] for k in counts], axis=0)

        B = len(level)
        T = len(t_grid)
        Y = np.zeros((B, 8, T), dtype=np.float64)
        for b in range(B):
            apd = baseline + level[b] * response
            x = (apd - 150.0) / 3.0
            j0 = np.minimum(np.floor(x).astype(np.int64), 99)
            wf = x - j0
            ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
            V = (1.0 - wf[:, None]) * table[j0[:, None], ages] + wf[:, None] * table[j0[:, None] + 1, ages]
            Y[b] = np.einsum("tln,nt->lt", H_stack, V)
        return Y.astype(np.float64)
'''

# Control 2: Standalone bypass — ignores self.dr, self.dxyz, self.geometry.S completely and recomputes raw dipole from xyz/tet!
BYPASS_PREDICT_BODY = '''    def predict(self, case, baseline, response):
        """Bypass upstream self.dr/self.dxyz/self.geometry.S by recomputing raw from case dict."""
        xyz = case["xyz"]
        tet = case["tet"]
        elec = case["electrode"]
        table = case["table"]
        lat = case["lat"]
        level = case["level"]
        t_grid = case["time"]
        scale = float(case["scale"].item())
        # Recompute gradients and solid angles directly from raw case, ignoring self.dxyz, self.dr, self.geometry.S!
        D3 = xyz[tet[:, 3]]
        A = xyz[tet[:, 0]] - D3
        B_ = xyz[tet[:, 1]] - D3
        C = xyz[tet[:, 2]] - D3
        vols = np.abs(np.einsum("ij,ij->i", A, np.cross(B_, C)))
        vols /= vols.sum()
        Mg = np.stack((A, B_, C), axis=-1)
        dxyz = np.transpose(np.linalg.inv(Mg), (0, 2, 1))
        tc = xyz[tet].mean(axis=1)
        r = tc[:, None, :] - elec[None, :, :]
        dr = (r * (np.sum(r ** 2, axis=2, keepdims=True) ** (-1.5)) * vols[:, None, None]).transpose(1, 0, 2)
        Y = np.zeros((len(level), 8, len(t_grid)), dtype=np.float64)
        for b in range(len(level)):
            apd = baseline + level[b] * response
            x = (apd - 150.0) / 3.0
            j0 = np.minimum(np.floor(x).astype(np.int64), 99)
            wf = x - j0
            ages = np.clip(t_grid[None, :] - lat[b, :, None], 0, 599)
            V = (1.0 - wf[:, None]) * table[j0[:, None], ages] + wf[:, None] * table[j0[:, None] + 1, ages]
            for ti in range(len(t_grid)):
                v = V[:, ti]  # deliberately skips self.geometry.S smoothing too!
                dV = v[tet[:, :3]] - v[tet[:, 3:4]]
                g = np.einsum("eij,ej->ei", dxyz, dV)
                p = np.einsum("kec,ec->k", dr, g)
                wct = (p[0] + p[1] + p[2]) / 3.0
                Y[b, 0, ti] = (p[0] - p[1]) * scale
                Y[b, 1, ti] = (p[2] - p[1]) * scale
                Y[b, 2:, ti] = (p[4:10] - wct) * scale
        return Y
'''

BYPASS_FIT_BODY = '''    def fit(self, case, nominal, ecg):
        D = np.clip(np.asarray(nominal, dtype=np.float64), 150.0, 400.0)
        R = np.clip(np.asarray(case["reserve"], dtype=np.float64), 0.0, np.minimum(100.0, 450.0 - D))
        return D.astype(np.float64), R.astype(np.float64)
'''

# Helper forward+Jac block shared by controls 3, 4, 5
SHARED_FIT_HELPERS = '''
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
'''

# Control 3: Decoupled naive — ignores mix^{-1}, ignores rho AR(1), uses lead-space Huber IRLS + ridge
NAIVE_FIT_BODY = '''    def fit(self, case, nominal, ecg):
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
''' + SHARED_FIT_HELPERS

# Control 4: Strong competent dense baseline — exact physics, exact mix^{-1}, exact AR(1), exact offset profiling,
# Cauchy IRLS, Levenberg-Marquardt on all 37 basis columns (no 4-of-32 shared support selection, no 3-sample HMM).
STRONG_DENSE_FIT_BODY = '''    def fit(self, case, nominal, ecg):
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
''' + SHARED_FIT_HELPERS

# Control 5: Strong competent 2-step linearized sparse baseline — exact physics, mix^{-1}, AR(1) differencing,
# Huber IRLS, shared 4-of-32 support selection from linearized single-point residual + 2 GN refits (no nonlinear
# warm-start, no 3-sample HMM, mean-subtraction offset removal instead of exact offset profiling).
STRONG_2STEP_SPARSE_FIT_BODY = '''    def fit(self, case, nominal, ecg):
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
''' + SHARED_FIT_HELPERS

CONTROLS = {
    "c1_nop": None,  # untouched starter workspace
    "c2_standalone_bypass": (EP_PREFIX + BYPASS_FIT_BODY, ECG_PREFIX + BYPASS_PREDICT_BODY),
    "c3_decoupled_naive": (EP_PREFIX + NAIVE_FIT_BODY, ECG_PREFIX + EXACT_PREDICT_BODY),
    "c4_strong_competent_dense": (EP_PREFIX + STRONG_DENSE_FIT_BODY, ECG_PREFIX + EXACT_PREDICT_BODY),
    "c5_strong_competent_2step_sparse": (EP_PREFIX + STRONG_2STEP_SPARSE_FIT_BODY, ECG_PREFIX + EXACT_PREDICT_BODY),
}

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pair in CONTROLS.items():
        d = OUT_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        if pair is None:
            continue
        ep_src, ecg_src = pair
        (d / "electrophysiology_functions.py").write_text(ep_src, encoding="utf-8")
        (d / "ecg_functions.py").write_text(ecg_src, encoding="utf-8")
    print("Wrote controls to", OUT_DIR)

if __name__ == "__main__":
    main()
