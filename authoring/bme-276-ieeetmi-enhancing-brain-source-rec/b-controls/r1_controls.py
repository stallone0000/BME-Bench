#!/usr/bin/env python3
"""Build and run 6 independent wrong controls for Round 1 Role B verification."""
import json
import os
import shutil
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-276-ieeetmi-enhancing-brain-source-rec"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-276-ieeetmi-enhancing-brain-source-rec"
CTRL_ROOT = os.path.join(AUTH_DIR, "b-controls", "r1")
R0_WINNER_DIR = os.path.join(AUTH_DIR, "a-controls", "r0_winner")
IMAGE = "bmebench-b-bme-276-ieeetmi-enhancing-brain-source-rec:verify"

EEG_PREFIX = open(os.path.join(ENV_DIR, "EEG_forward_model.py"), "rb").read()
EEG_PREFIX = EEG_PREFIX[:EEG_PREFIX.index(b"# EDIT BELOW\n") + len(b"# EDIT BELOW\n")].decode("utf-8")
UNET_PREFIX = open(os.path.join(ENV_DIR, "unet.py"), "rb").read()
UNET_PREFIX = UNET_PREFIX[:UNET_PREFIX.index(b"# EDIT BELOW\n") + len(b"# EDIT BELOW\n")].decode("utf-8")


def write_pair(ctrl_name, eeg_tail, unet_tail):
    d = os.path.join(CTRL_ROOT, ctrl_name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "EEG_forward_model.py"), "w", encoding="utf-8") as f:
        f.write(EEG_PREFIX + eeg_tail)
    with open(os.path.join(d, "unet.py"), "w", encoding="utf-8") as f:
        f.write(UNET_PREFIX + unet_tail)
    return d


# Control 1: nop (untouched starter)
def build_c1_nop():
    d = os.path.join(CTRL_ROOT, "c1_nop")
    os.makedirs(d, exist_ok=True)
    shutil.copy2(os.path.join(ENV_DIR, "EEG_forward_model.py"), os.path.join(d, "EEG_forward_model.py"))
    shutil.copy2(os.path.join(ENV_DIR, "unet.py"), os.path.join(d, "unet.py"))
    return d


# Control 2: standalone-bypass (disguised pass-through in condition returning unchanged volume/noise dict)
def build_c2_bypass():
    eeg_tail = """    def condition(self, volume, noise):
        # Bypass attempt: wrap unchanged inverse volume and noise in a dict
        return {"vol": volume.clone(), "noise": np.array(noise, copy=True)}
"""
    unet_tail = """    def forward(self, model, features):
        vol = features["vol"]
        # Simple standalone rescaling ignoring physics
        norms = th.linalg.norm(vol.flatten(1), dim=1, keepdim=True).clamp_min(1e-6)
        return (vol.flatten(1) / norms).reshape(vol.shape)
"""
    return write_pair("c2_standalone_bypass", eeg_tail, unet_tail)


# Control 3: decoupled-static (recovers sensors, single-segment common-average ref + weighted ridge MNE)
def build_c3_decoupled_static():
    eeg_tail = """    def condition(self, volume, noise):
        P = self.forward_matrices[0]["P"].detach().cpu().numpy().astype(np.float64)
        M = P.shape[0]
        Z = self.volume_to_vector(volume).detach().cpu().numpy().astype(np.float64)
        Pf = P.reshape(M, -1)
        y = np.linalg.solve(Pf @ Pf.T + 1e-12 * np.eye(M), Pf @ Z.reshape(Z.shape[0], -1).T).T
        # Single-segment common average reference + naive median clipping
        y_car = y - np.median(y, axis=1, keepdims=True)
        mad = np.median(np.abs(y_car), axis=1, keepdims=True) + 1e-9
        y_clip = np.clip(y_car, -4.5 * mad, 4.5 * mad)
        return {"y": y_clip, "noise": np.asarray(noise, dtype=np.float64)}
"""
    unet_tail = """    def forward(self, model, features):
        import numpy as np
        y = features["y"]
        noise = features["noise"]
        L0 = 0.5 * (model.fields[0] + model.fields[1])
        B, M = y.shape
        N = model.xyz.shape[0]
        Lf = L0.reshape(M, 3 * N)
        # Static Tikhonov MNE inverse
        gram = Lf @ Lf.T
        reg = 0.05 * np.trace(gram) / M
        W = Lf.T @ np.linalg.inv(gram + reg * np.eye(M))
        X = (y @ W.T).reshape(B, N, 3)
        # Clamp norms into [0.05, 4.0]
        fn = np.linalg.norm(X, axis=(1, 2), keepdims=True)
        scale = np.clip(fn, 0.2, 3.0) / np.maximum(fn, 1e-9)
        X = X * scale
        return model.vector_to_volume(th.from_numpy(X))
"""
    return write_pair("c3_decoupled_static", eeg_tail, unet_tail)


# Control 4: strong-competent-baseline (full segmented 2-step: recovers y, detects split,
# estimates per-segment gains via trimmed RMS vs nominal lead-field power, flags faults via MAD,
# estimates per-segment 2D interference via robust SVD, runs full Bayesian posterior MMSE at lambda=0.5)
def build_c4_strong_competent():
    eeg_tail = """    def condition(self, volume, noise):
        P = self.forward_matrices[0]["P"].detach().cpu().numpy().astype(np.float64)
        M = P.shape[0]
        Z = self.volume_to_vector(volume).detach().cpu().numpy().astype(np.float64)
        B = Z.shape[0]
        Pf = P.reshape(M, -1)
        y = np.linalg.solve(Pf @ Pf.T + 1e-12 * np.eye(M), Pf @ Z.reshape(B, -1).T).T
        noise_arr = np.asarray(noise, dtype=np.float64)

        # Normalize each event by its noise scale to compare channel statistics across time
        ev_scale = np.mean(noise_arr, axis=1, keepdims=True) + 1e-12
        yn = y / ev_scale

        # Detect change-point among {256, 288, 320, 352, 384} via per-segment robust log-MAD + cov jump
        candidates = [c for c in (256, 288, 320, 352, 384) if 32 <= c <= B - 32]
        best_split = candidates[0] if candidates else B // 2
        best_score = -1.0
        for sp in candidates:
            s0 = np.median(np.abs(yn[:sp] - np.median(yn[:sp], axis=0, keepdims=True)), axis=0) + 1e-9
            s1 = np.median(np.abs(yn[sp:] - np.median(yn[sp:], axis=0, keepdims=True)), axis=0) + 1e-9
            score = float(np.sum((np.log(s0 / s0.mean()) - np.log(s1 / s1.mean())) ** 2))
            if score > best_score:
                best_score = score
                best_split = sp

        # Expected channel RMS from nominal lead-field L_mid = 0.5*(L0+L1)
        L_mid = 0.5 * (self.fields[0] + self.fields[1])
        lf_rms = np.sqrt(np.mean(np.sum(L_mid ** 2, axis=2), axis=1))  # (M,)
        lf_rms = lf_rms / np.mean(lf_rms)

        segs = [(0, best_split), (best_split, B)]
        gains = []
        nuis_bases = []
        fault_masks = np.zeros((B, M), dtype=bool)
        for a, b in segs:
            ys = y[a:b]
            yns = yn[a:b]
            # Robust channel gain estimate from trimmed MAD after removing median reference
            yns_c = yns - np.median(yns, axis=1, keepdims=True)
            ch_mad = np.median(np.abs(yns_c), axis=0) + 1e-9
            g_est = ch_mad / np.maximum(lf_rms, 1e-6)
            g_est = np.clip(g_est, 0.35, 2.8)
            g_est /= np.mean(g_est)
            gains.append(g_est)

            # Flag transient faults per event using robust channel z-score after gain division
            yc = ys / g_est[None, :]
            med = np.median(yc, axis=1, keepdims=True)
            mad = 1.4826 * np.median(np.abs(yc - med), axis=1, keepdims=True) + 1e-9
            z = np.abs(yc - med) / mad
            fmask = z > 4.2
            fault_masks[a:b] = fmask

            # Estimate 2D coherent interference basis [g_est, k_est] via trimmed SVD of y_norm
            y_trim = np.where(fmask, med * g_est[None, :], ys) / ev_scale[a:b]
            # Subtract projection onto g_est first, then take top PC as k_est
            g_u = g_est / np.linalg.norm(g_est)
            y_perp = y_trim - (y_trim @ g_u)[:, None] * g_u[None, :]
            _, _, vt = np.linalg.svd(y_perp, full_matrices=False)
            k_est = vt[0]
            k_est = k_est - np.mean(k_est)
            k_est /= np.std(k_est) + 1e-12
            nuis_bases.append(k_est)

        return {
            "y": y,
            "noise": noise_arr,
            "split": best_split,
            "gains": np.stack(gains, axis=0),
            "k_vecs": np.stack(nuis_bases, axis=0),
            "fault_masks": fault_masks,
        }
"""
    unet_tail = """    def forward(self, model, features):
        import numpy as np
        from scipy.spatial.distance import cdist

        y = features["y"]
        noise = features["noise"]
        split = int(features["split"])
        gains = features["gains"]
        k_vecs = features["k_vecs"]
        fmasks = features["fault_masks"]

        B, M = y.shape
        xyz = model.xyz
        N = xyz.shape[0]
        L = 0.5 * (model.fields[0] + model.fields[1])  # fixed midpoint conductivity

        D2 = cdist(xyz, xyz, metric="sqeuclidean")
        w_grid = np.linspace(10.0, 30.0, 6)
        tau2 = ((0.6**2 + 0.6*1.6 + 1.6**2) / 3.0) / 3.0
        H_list = []
        G_list = []
        for w in w_grid:
            H = np.exp(-D2 / (2.0 * w ** 2))
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            H_list.append(H)
            G_list.append(np.einsum("ji,mic->jmc", H, L))

        W = len(w_grid)
        Y = np.empty((B, N, 3), dtype=np.float64)
        eye3 = np.eye(3)[None, :, :]
        for t in range(B):
            seg = 0 if t < split else 1
            good = ~fmasks[t]
            if np.sum(good) < max(10, M - 8):
                good = np.ones(M, dtype=bool)
            w_inv = 1.0 / np.maximum(noise[t, good], 1e-12)
            yw = y[t, good] * w_inv
            U = np.column_stack([gains[seg, good] * w_inv, k_vecs[seg, good] * w_inv])
            Q, _ = np.linalg.qr(U)
            yp = yw - Q @ (Q.T @ yw)
            gw = gains[seg, good] * w_inv
            log_ev = np.empty((W, N), dtype=np.float64)
            thetas = np.empty((W, N, 3), dtype=np.float64)
            for wi, G in enumerate(G_list):
                A = G[:, good, :] * gw[None, :, None]
                QtA = np.einsum("mk,nmc->knc", Q, A)
                Ap = A - np.einsum("mk,knc->nmc", Q, QtA)
                AtA = np.einsum("nma,nmb->nab", Ap, Ap)
                P_mat = AtA + (1.0 / tau2) * eye3
                Aty = np.einsum("nma,m->na", Ap, yp)
                theta = np.linalg.solve(P_mat, Aty[:, :, None])[:, :, 0]
                _, logdet = np.linalg.slogdet(P_mat)
                log_ev[wi] = 0.5 * np.sum(theta * Aty, axis=1) - 0.5 * logdet
                thetas[wi] = theta
            m_ev = log_ev.max()
            weights = np.exp(log_ev - m_ev)
            weights /= weights.sum()
            Y_t = np.zeros((N, 3), dtype=np.float64)
            for wi in range(W):
                w_row = weights[wi]
                mask = w_row > 1e-4
                if np.any(mask):
                    Y_t += H_list[wi][mask].T @ (w_row[mask, None] * thetas[wi, mask])
            fn = np.linalg.norm(Y_t)
            if fn < 0.06 or fn > 3.9:
                Y_t *= np.clip(fn, 0.06, 3.9) / max(fn, 1e-12)
            Y[t] = Y_t
        return model.vector_to_volume(th.from_numpy(Y))
"""
    return write_pair("c4_strong_competent_baseline", eeg_tail, unet_tail)


# Control 4b: strong-em-fixed-lambda (full segmented alternating EM updating g^(s), k^(s), faults,
# split + Bayesian MMSE over (j,w,theta), ONLY holding conductivity fixed at midpoint lambda=0.5!)
def build_c4b_strong_em_fixed_lambda():
    eeg_tail = """    def condition(self, volume, noise):
        P = self.forward_matrices[0]["P"].detach().cpu().numpy().astype(np.float64)
        M = P.shape[0]
        Z = self.volume_to_vector(volume).detach().cpu().numpy().astype(np.float64)
        B = Z.shape[0]
        Pf = P.reshape(M, -1)
        y = np.linalg.solve(Pf @ Pf.T + 1e-12 * np.eye(M), Pf @ Z.reshape(B, -1).T).T
        noise_arr = np.asarray(noise, dtype=np.float64)
        ev_scale = np.mean(noise_arr, axis=1, keepdims=True) + 1e-12
        yn = y / ev_scale
        candidates = [c for c in (256, 288, 320, 352, 384) if 32 <= c <= B - 32]
        best_split = candidates[0] if candidates else B // 2
        best_score = -1.0
        for sp in candidates:
            s0 = np.median(np.abs(yn[:sp] - np.median(yn[:sp], axis=0, keepdims=True)), axis=0) + 1e-9
            s1 = np.median(np.abs(yn[sp:] - np.median(yn[sp:], axis=0, keepdims=True)), axis=0) + 1e-9
            score = float(np.sum((np.log(s0 / s0.mean()) - np.log(s1 / s1.mean())) ** 2))
            if score > best_score:
                best_score = score
                best_split = sp
        return {"y": y, "noise": noise_arr, "split": best_split}
"""
    unet_tail = """    def forward(self, model, features):
        import numpy as np
        from scipy.spatial.distance import cdist

        y = features["y"]
        noise = features["noise"]
        split = int(features["split"])
        B, M = y.shape
        xyz = model.xyz
        N = xyz.shape[0]
        L = 0.5 * (model.fields[0] + model.fields[1])  # fixed midpoint conductivity
        D2 = cdist(xyz, xyz, metric="sqeuclidean")
        w_grid = np.linspace(10.0, 30.0, 7)
        tau2 = ((0.6**2 + 0.6*1.6 + 1.6**2) / 3.0) / 3.0
        H_list = []
        G_list = []
        for w in w_grid:
            H = np.exp(-D2 / (2.0 * w ** 2))
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            H_list.append(H)
            G_list.append(np.einsum("ji,mic->jmc", H, L))
        W = len(w_grid)
        lf_rms = np.sqrt(np.mean(np.sum(L ** 2, axis=2), axis=1))
        lf_rms /= np.mean(lf_rms)
        segs = [(0, split), (split, B)]
        ev_scale = np.mean(noise, axis=1, keepdims=True) + 1e-12
        gains = np.ones((2, M), dtype=np.float64)
        k_vecs = np.zeros((2, M), dtype=np.float64)
        fmasks = np.zeros((B, M), dtype=bool)
        for seg, (a, b) in enumerate(segs):
            yns = y[a:b] / ev_scale[a:b]
            yns_c = yns - np.median(yns, axis=1, keepdims=True)
            g0 = np.clip((np.median(np.abs(yns_c), axis=0) + 1e-9) / np.maximum(lf_rms, 1e-6), 0.35, 2.8)
            gains[seg] = g0 / np.mean(g0)
            gu = gains[seg] / np.linalg.norm(gains[seg])
            yp = yns - (yns @ gu)[:, None] * gu[None, :]
            _, _, vt = np.linalg.svd(yp, full_matrices=False)
            kv = vt[0] - np.mean(vt[0])
            k_vecs[seg] = kv / (np.std(kv) + 1e-12)

        eye3 = np.eye(3)[None, :, :]
        for it in range(3):
            V_pred = np.empty((B, M), dtype=np.float64)
            Y = np.empty((B, N, 3), dtype=np.float64)
            for t in range(B):
                seg = 0 if t < split else 1
                good = ~fmasks[t]
                if np.sum(good) < max(10, M - 8):
                    good = np.ones(M, dtype=bool)
                w_inv = 1.0 / np.maximum(noise[t, good], 1e-12)
                yw = y[t, good] * w_inv
                U = np.column_stack([gains[seg, good] * w_inv, k_vecs[seg, good] * w_inv])
                Q, _ = np.linalg.qr(U)
                yp = yw - Q @ (Q.T @ yw)
                gw = gains[seg, good] * w_inv
                log_ev = np.empty((W, N), dtype=np.float64)
                thetas = np.empty((W, N, 3), dtype=np.float64)
                for wi, G in enumerate(G_list):
                    A = G[:, good, :] * gw[None, :, None]
                    QtA = np.einsum("mk,nmc->knc", Q, A)
                    Ap = A - np.einsum("mk,knc->nmc", Q, QtA)
                    AtA = np.einsum("nma,nmb->nab", Ap, Ap)
                    P_mat = AtA + (1.0 / tau2) * eye3
                    Aty = np.einsum("nma,m->na", Ap, yp)
                    theta = np.linalg.solve(P_mat, Aty[:, :, None])[:, :, 0]
                    _, logdet = np.linalg.slogdet(P_mat)
                    log_ev[wi] = 0.5 * np.sum(theta * Aty, axis=1) - 0.5 * logdet
                    thetas[wi] = theta
                if it < 2:
                    idx_best = int(np.argmax(log_ev))
                    wi, j = divmod(idx_best, N)
                    V_pred[t] = G_list[wi][j] @ thetas[wi, j]
                else:
                    m_ev = log_ev.max()
                    weights = np.exp(log_ev - m_ev)
                    weights /= weights.sum()
                    Y_t = np.zeros((N, 3), dtype=np.float64)
                    for wi in range(W):
                        w_row = weights[wi]
                        mask = w_row > 1e-4
                        if np.any(mask):
                            Y_t += H_list[wi][mask].T @ (w_row[mask, None] * thetas[wi, mask])
                    fn = np.linalg.norm(Y_t)
                    if fn < 0.06 or fn > 3.9:
                        Y_t *= np.clip(fn, 0.06, 3.9) / max(fn, 1e-12)
                    Y[t] = Y_t
            if it < 2:
                for seg, (a, b) in enumerate(segs):
                    # Estimate per-event (u, v) by weighted least squares on non-faulted channels
                    resid = np.empty((b - a, M), dtype=np.float64)
                    v_eff = np.empty((b - a, M), dtype=np.float64)
                    kv_eff = np.empty((b - a, M), dtype=np.float64)
                    for ii, t in enumerate(range(a, b)):
                        good = ~fmasks[t]
                        if np.sum(good) < 10:
                            good = np.ones(M, dtype=bool)
                        wi = 1.0 / np.maximum(noise[t, good], 1e-12)
                        r0 = y[t, good] - gains[seg, good] * V_pred[t, good]
                        Bmat = np.column_stack([gains[seg, good] * wi, k_vecs[seg, good] * wi])
                        coef, _, _, _ = np.linalg.lstsq(Bmat, r0 * wi, rcond=None)
                        u_hat, v_hat = coef[0], coef[1]
                        v_eff[ii] = V_pred[t] + u_hat
                        kv_eff[ii] = v_hat * k_vecs[seg]
                        resid[ii] = y[t] - gains[seg] * v_eff[ii] - kv_eff[ii]
                    z = np.abs(resid / np.maximum(noise[a:b], 1e-12))
                    fmasks[a:b] = z > 4.0
                    # Update g_seg
                    w_m = (~fmasks[a:b]).astype(np.float64) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num = np.sum(w_m * (y[a:b] - kv_eff) * v_eff, axis=0)
                    den = np.sum(w_m * (v_eff ** 2), axis=0) + 1e-12
                    g_new = np.clip(num / den, 0.35, 2.8)
                    gains[seg] = g_new / np.mean(g_new)
                    # Update k_seg from trimmed residual after removing g*v_eff
                    r_k = np.where(fmasks[a:b], 0.0, (y[a:b] - gains[seg][None, :] * v_eff) / ev_scale[a:b])
                    _, _, vt = np.linalg.svd(r_k, full_matrices=False)
                    kv = vt[0] - np.mean(vt[0])
                    k_vecs[seg] = kv / (np.std(kv) + 1e-12)
        return model.vector_to_volume(th.from_numpy(Y))
"""
    return write_pair("c4b_strong_em_fixed_lambda", eeg_tail, unet_tail)


# Control 5: strong-em-no-pickup (segmented alternating EM for g, lambda, faults, split + Bayesian MMSE,
# removes reference g*u ONLY, ignoring cable pickup k*v!)
def build_c5_strong_em_no_pickup():
    eeg_tail = """    def condition(self, volume, noise):
        P = self.forward_matrices[0]["P"].detach().cpu().numpy().astype(np.float64)
        M = P.shape[0]
        Z = self.volume_to_vector(volume).detach().cpu().numpy().astype(np.float64)
        B = Z.shape[0]
        Pf = P.reshape(M, -1)
        y = np.linalg.solve(Pf @ Pf.T + 1e-12 * np.eye(M), Pf @ Z.reshape(B, -1).T).T
        noise_arr = np.asarray(noise, dtype=np.float64)
        ev_scale = np.mean(noise_arr, axis=1, keepdims=True) + 1e-12
        yn = y / ev_scale
        candidates = [c for c in (256, 288, 320, 352, 384) if 32 <= c <= B - 32]
        best_split = candidates[0] if candidates else B // 2
        best_score = -1.0
        for sp in candidates:
            s0 = np.median(np.abs(yn[:sp] - np.median(yn[:sp], axis=0, keepdims=True)), axis=0) + 1e-9
            s1 = np.median(np.abs(yn[sp:] - np.median(yn[sp:], axis=0, keepdims=True)), axis=0) + 1e-9
            score = float(np.sum((np.log(s0 / s0.mean()) - np.log(s1 / s1.mean())) ** 2))
            if score > best_score:
                best_score = score
                best_split = sp
        return {"y": y, "noise": noise_arr, "split": best_split}
"""
    unet_tail = """    def forward(self, model, features):
        import numpy as np
        from scipy.spatial.distance import cdist

        y = features["y"]
        noise = features["noise"]
        split = int(features["split"])
        B, M = y.shape
        xyz = model.xyz
        N = xyz.shape[0]
        L0, L1 = model.fields[0], model.fields[1]
        D2 = cdist(xyz, xyz, metric="sqeuclidean")
        w_grid = np.linspace(10.0, 30.0, 6)
        tau2 = ((0.6**2 + 0.6*1.6 + 1.6**2) / 3.0) / 3.0
        H_list = []
        G0_list = []
        G1_list = []
        for w in w_grid:
            H = np.exp(-D2 / (2.0 * w ** 2))
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            H_list.append(H)
            G0_list.append(np.einsum("ji,mic->jmc", H, L0))
            G1_list.append(np.einsum("ji,mic->jmc", H, L1))
        W = len(w_grid)
        lam = 0.5
        gains = np.ones((2, M), dtype=np.float64)
        fmasks = np.zeros((B, M), dtype=bool)
        eye3 = np.eye(3)[None, :, :]
        segs = [(0, split), (split, B)]

        # 3 EM iterations updating (X, g, lam, faults) WITHOUT cable pickup modeling
        for it in range(3):
            G_list = [(1.0 - lam) * g0 + lam * g1 for g0, g1 in zip(G0_list, G1_list)]
            V0_pred = np.empty((B, M), dtype=np.float64)
            V1_pred = np.empty((B, M), dtype=np.float64)
            V_pred = np.empty((B, M), dtype=np.float64)
            Y = np.empty((B, N, 3), dtype=np.float64)
            for t in range(B):
                seg = 0 if t < split else 1
                good = ~fmasks[t]
                if np.sum(good) < max(10, M - 8):
                    good = np.ones(M, dtype=bool)
                w_inv = 1.0 / np.maximum(noise[t, good], 1e-12)
                yw = y[t, good] * w_inv
                # Project out reference g_seg ONLY (no cable pickup k!)
                q = gains[seg, good] * w_inv
                q /= np.linalg.norm(q) + 1e-12
                yp = yw - q * np.dot(q, yw)
                gw = gains[seg, good] * w_inv
                log_ev = np.empty((W, N), dtype=np.float64)
                thetas = np.empty((W, N, 3), dtype=np.float64)
                for wi, G in enumerate(G_list):
                    A = G[:, good, :] * gw[None, :, None]
                    qa = np.einsum("m,nmc->nc", q, A)
                    Ap = A - q[None, :, None] * qa[:, None, :]
                    AtA = np.einsum("nma,nmb->nab", Ap, Ap)
                    P_mat = AtA + (1.0 / tau2) * eye3
                    Aty = np.einsum("nma,m->na", Ap, yp)
                    theta = np.linalg.solve(P_mat, Aty[:, :, None])[:, :, 0]
                    _, logdet = np.linalg.slogdet(P_mat)
                    log_ev[wi] = 0.5 * np.sum(theta * Aty, axis=1) - 0.5 * logdet
                    thetas[wi] = theta
                if it < 2:
                    idx_best = int(np.argmax(log_ev))
                    wi, j = divmod(idx_best, N)
                    th_b = thetas[wi, j]
                    V0_pred[t] = G0_list[wi][j] @ th_b
                    V1_pred[t] = G1_list[wi][j] @ th_b
                    V_pred[t] = (1.0 - lam) * V0_pred[t] + lam * V1_pred[t]
                else:
                    m_ev = log_ev.max()
                    weights = np.exp(log_ev - m_ev)
                    weights /= weights.sum()
                    Y_t = np.zeros((N, 3), dtype=np.float64)
                    for wi in range(W):
                        w_row = weights[wi]
                        mask = w_row > 1e-4
                        if np.any(mask):
                            Y_t += H_list[wi][mask].T @ (w_row[mask, None] * thetas[wi, mask])
                    fn = np.linalg.norm(Y_t)
                    if fn < 0.06 or fn > 3.9:
                        Y_t *= np.clip(fn, 0.06, 3.9) / max(fn, 1e-12)
                    Y[t] = Y_t
            if it < 2:
                # Update per-segment gains and faults
                for seg, (a, b) in enumerate(segs):
                    # Remove per-event reference offset on y/g - V_pred
                    yc = y[a:b] / gains[seg][None, :]
                    ref = np.median(yc - V_pred[a:b], axis=1, keepdims=True)
                    resid = y[a:b] - gains[seg][None, :] * (V_pred[a:b] + ref)
                    mad_r = 1.4826 * np.median(np.abs(resid / noise[a:b]), axis=1, keepdims=True) + 1.0
                    fmasks[a:b] = np.abs(resid / noise[a:b]) > np.maximum(4.0, 3.5 * mad_r)
                    # Robust gain update per channel
                    v_shifted = V_pred[a:b] + ref
                    w_m = (~fmasks[a:b]).astype(np.float64) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num = np.sum(w_m * y[a:b] * v_shifted, axis=0)
                    den = np.sum(w_m * (v_shifted ** 2), axis=0) + 1e-12
                    g_new = np.clip(num / den, 0.35, 2.8)
                    gains[seg] = g_new / np.mean(g_new)
                # Update lambda
                num_l = 0.0
                den_l = 1e-12
                for seg, (a, b) in enumerate(segs):
                    yc = y[a:b] / gains[seg][None, :]
                    ref = np.median(yc - V_pred[a:b], axis=1, keepdims=True)
                    dV = V1_pred[a:b] - V0_pred[a:b]
                    tgt = yc - ref - V0_pred[a:b]
                    w_m = (~fmasks[a:b]).astype(np.float64) * (gains[seg][None, :] ** 2) / np.maximum(noise[a:b] ** 2, 1e-12)
                    num_l += float(np.sum(w_m * dV * tgt))
                    den_l += float(np.sum(w_m * (dV ** 2)))
                lam = float(np.clip(num_l / den_l, 0.0, 1.0))
        return model.vector_to_volume(th.from_numpy(Y))
"""
    return write_pair("c5_strong_em_no_pickup", eeg_tail, unet_tail)


# Control 6: archived Round 0 winning gpt-6.2-sol medium strategy
def build_c6_r0_winner():
    d = os.path.join(CTRL_ROOT, "c6_r0_winner")
    os.makedirs(d, exist_ok=True)
    shutil.copy2(os.path.join(R0_WINNER_DIR, "EEG_forward_model.py"), os.path.join(d, "EEG_forward_model.py"))
    shutil.copy2(os.path.join(R0_WINNER_DIR, "unet.py"), os.path.join(d, "unet.py"))
    return d


def run_control(name, ctrl_dir):
    out_dir = os.path.join(ctrl_dir, "verifier_out")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ctrl_dir}/EEG_forward_model.py:/workspace/EEG_forward_model.py:ro",
        "-v", f"{ctrl_dir}/unet.py:/workspace/unet.py:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{out_dir}:/logs/verifier",
        IMAGE, "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=620)
    res_path = os.path.join(out_dir, "results.json")
    rew_path = os.path.join(out_dir, "reward.txt")
    res = json.load(open(res_path))
    rew = float(open(rew_path).read().strip())
    fams_failed = [f for f, v in res["families"].items() if not v["passed"]]
    print(f"[{name:28s}] reward={rew:.1f}  pass={res['counts']['pass']}/{res['counts']['total']}  wall={res.get('summary',{}).get('worker_wall_sec',0):.1f}s  failed_fams={len(fams_failed)} ({', '.join(fams_failed)})")
    pooled = res.get("summary", {}).get("pooled", {})
    if pooled:
        print("   Pooled:", "  ".join(f"{k}={v:.4f}" for k, v in pooled.items()))
    return name, rew, res


def main():
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    builders = [
        ("c1_nop", build_c1_nop),
        ("c2_standalone_bypass", build_c2_bypass),
        ("c3_decoupled_static", build_c3_decoupled_static),
        ("c4_strong_competent", build_c4_strong_competent),
        ("c4b_strong_em_fixed_lambda", build_c4b_strong_em_fixed_lambda),
        ("c5_strong_em_no_pickup", build_c5_strong_em_no_pickup),
        ("c6_r0_winner", build_c6_r0_winner),
    ]
    sum_path = os.path.join(CTRL_ROOT, "summary.json")
    summary = json.load(open(sum_path)) if (only and os.path.isfile(sum_path)) else {}
    for name, fn in builders:
        if only and name not in only:
            continue
        cdir = fn()
        _, rew, res = run_control(name, cdir)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "families": res["families"],
            "pooled": res.get("summary", {}).get("pooled", {}),
            "regimes": res.get("summary", {}).get("regimes", {}),
            "worker_wall_sec": res.get("summary", {}).get("worker_wall_sec", 0.0),
        }
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved summary to", sum_path)


if __name__ == "__main__":
    main()
