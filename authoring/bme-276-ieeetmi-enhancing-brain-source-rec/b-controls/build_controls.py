"""Build the 4 independent Role B wrong-control workspaces from starter prefixes."""
import pathlib

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-276-ieeetmi-enhancing-brain-source-rec/environment")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-276-ieeetmi-enhancing-brain-source-rec/b-controls")

MARKER = "# EDIT BELOW\n"


def load_prefix(fname):
    txt = (ENV_DIR / fname).read_text(encoding="utf-8")
    idx = txt.index(MARKER) + len(MARKER)
    return txt[:idx], txt[idx:]


efm_pre, efm_suf = load_prefix("EEG_forward_model.py")
unet_pre, unet_suf = load_prefix("unet.py")


def write_ctrl(name, cond_suf, spatial_suf):
    d = CTRL_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "EEG_forward_model.py").write_text(efm_pre + cond_suf, encoding="utf-8")
    (d / "unet.py").write_text(unet_pre + spatial_suf, encoding="utf-8")


# Control 1: nop (untouched starter)
write_ctrl("nop", efm_suf, unet_suf)

# Control 2: standalone-bypass (condition passes raw (volume, noise) untouched; SpatialBlock runs standalone Tikhonov)
write_ctrl(
    "standalone-bypass",
    """    def condition(self, volume, noise):
        # Bypass stage 1: pack raw inputs untouched
        return (volume, noise)
""",
    """    def forward(self, model, features):
        volume, noise = features
        # Standalone bypass ignoring conditioning
        vec = model.volume_to_vector(volume).to(th.float64)
        norms = th.linalg.norm(vec.reshape(vec.shape[0], -1), dim=1).clamp(min=1e-12)
        target = norms.clamp(min=0.5, max=2.0) / norms
        vec = vec * target[:, None, None]
        return model.vector_to_volume(vec)
""",
)

# Control 3: decoupled-static (sensor recovery + simple per-event MAD clipping + static L0 whitened MNE + soft sharpen)
write_ctrl(
    "decoupled-static",
    """    def condition(self, volume, noise):
        # Stage 1: recover raw sensors from volume via P and clip extreme spikes per event
        vec = self.volume_to_vector(volume).detach().to(torch.float64).numpy()
        P = self.forward_matrices[0]["P"].detach().to(torch.float64).numpy()
        B, N, _ = vec.shape
        M = P.shape[0]
        P2 = P.reshape(M, 3 * N)
        V2 = vec.reshape(B, 3 * N)
        # Recover sensors: V2 = Y @ P2 -> Y = V2 @ pinv(P2)
        Y = (V2 @ np.linalg.pinv(P2))
        med = np.median(Y, axis=1, keepdims=True)
        mad = np.median(np.abs(Y - med), axis=1, keepdims=True) * 1.4826 + 1e-9
        Y_clip = np.clip(Y, med - 3.5 * mad, med + 3.5 * mad)
        return {"sensors": Y_clip, "noise": np.asarray(noise, dtype=np.float64)}
""",
    """    def forward(self, model, features):
        import numpy as np
        Y = features["sensors"]
        noise = features["noise"]
        L0 = model.fields[0].astype(np.float64)
        M, N, _ = L0.shape
        B = Y.shape[0]
        L2 = L0.reshape(M, 3 * N)
        # Static L0 regularized weighted minimum norm + power sharpening (ignores g and lambda)
        out = np.zeros((B, N, 3), dtype=np.float64)
        for b in range(B):
            w = 1.0 / np.maximum(noise[b], 1e-9)
            Lw = L2 * w[:, None]
            yw = Y[b] * w
            G = Lw @ Lw.T
            reg = 0.05 * np.trace(G) / M
            x = Lw.T @ np.linalg.solve(G + reg * np.eye(M), yw)
            x = x.reshape(N, 3)
            mag = np.linalg.norm(x, axis=1)
            wt = (mag / (mag.max() + 1e-12)) ** 2.0
            x = x * wt[:, None]
            fn = np.linalg.norm(x)
            if fn < 0.05:
                x *= 0.05 / max(fn, 1e-12)
            elif fn > 4.0:
                x *= 4.0 / fn
            out[b] = x
        return model.vector_to_volume(th.from_numpy(out))
""",
)

# Control 4: strong-competent-baseline
# Genuinely competent, bug-free 2-step classical calibration + Huber IRLS + parametric Gaussian MAP search:
# - Recovers exact sensors via P
# - Estimates session-wide gains g via 2-step robust median ratio using fixed midpoint L = 0.5*(L0+L1)
# - Runs per-event Huber IRLS outlier downweighting + dense parametric Gaussian MAP search over (center, sigma in [10,30], 3D u)
write_ctrl(
    "strong-competent-baseline",
    """    def condition(self, volume, noise):
        # Stage 1: Exact sensor recovery + robust 2-step gain estimation (fixed midpoint L_mid) + IRLS weights
        vec = self.volume_to_vector(volume).detach().to(torch.float64).numpy()
        P = self.forward_matrices[0]["P"].detach().to(torch.float64).numpy()
        B, N, _ = vec.shape
        M = P.shape[0]
        P2 = P.reshape(M, 3 * N)
        V2 = vec.reshape(B, 3 * N)
        Y = V2 @ np.linalg.pinv(P2)  # (B, M)
        sig = np.maximum(np.asarray(noise, dtype=np.float64), 1e-9)

        # Fixed midpoint lead field (does NOT jointly optimize conductivity lambda)
        L_mid = 0.5 * (self.fields[0].astype(np.float64) + self.fields[1].astype(np.float64))
        xyz = self.xyz.astype(np.float64)
        diff = xyz[:, None, :] - xyz[None, :, :]
        D2 = np.sum(diff * diff, axis=2)

        # Coarse 1-width (20 mm) dictionary for fast 2-step gain & outlier estimation
        W20 = np.exp(-D2 / (2.0 * 20.0 * 20.0))
        W20 /= np.linalg.norm(W20, axis=1, keepdims=True)
        G20 = np.einsum("ci,mik->cmk", W20, L_mid)  # (N, M, 3)

        # Initial gain estimate from robust per-channel RMS vs expected leadfield sensitivity
        ch_rms = np.sqrt(np.maximum(np.median(Y * Y, axis=0) - np.median(sig * sig, axis=0), 1e-6))
        lf_rms = np.linalg.norm(G20.reshape(N * 3, M), axis=0)
        g = ch_rms / np.maximum(lf_rms, 1e-9)
        g = np.clip(g / np.mean(g), np.exp(-0.5), np.exp(0.5))
        g /= np.mean(g)

        weights = np.ones((B, M), dtype=np.float64)
        tau2 = 0.43
        for _it in range(2):
            # Fit coarse dipole per event with current g and weights
            Gg = G20 * g[None, :, None]
            V_pred = np.zeros_like(Y)
            for b in range(B):
                inv_v = weights[b] / (sig[b] ** 2)
                Gw = Gg * inv_v[None, :, None]
                A = np.einsum("cmk,cml->ckl", Gw, Gg) + (1.0 / tau2) * np.eye(3)[None, :, :]
                rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                score = np.sum(rhs * u, axis=1)
                c_best = int(np.argmax(score))
                V_pred[b] = G20[c_best] @ u[c_best]
            # Robust Huber weights on residuals
            res = (Y - V_pred * g[None, :]) / sig
            abs_r = np.abs(res)
            weights = np.where(abs_r <= 2.5, 1.0, 2.5 / np.maximum(abs_r, 1e-9))
            # Update session gain g via robust weighted LS per channel
            num = np.sum(weights * V_pred * Y / (sig ** 2), axis=0)
            den = np.sum(weights * V_pred * V_pred / (sig ** 2), axis=0)
            g_new = np.where(den > 1e-12, num / den, g)
            g_new = np.clip(g_new, 0.4, 2.2)
            g = g_new / np.mean(g_new)

        return {
            "Y": Y,
            "sig": sig,
            "g": g,
            "weights": weights,
            "L_mid": L_mid,
            "D2": D2,
        }
""",
    """    def forward(self, model, features):
        import numpy as np
        Y = features["Y"]
        sig = features["sig"]
        g = features["g"]
        weights = features["weights"]
        L_mid = features["L_mid"]
        D2 = features["D2"]

        B, M = Y.shape
        N = D2.shape[0]
        sigmas = np.linspace(10.0, 30.0, 15)
        W_list = []
        G_list = []
        Lg = L_mid * g[:, None, None]
        for s in sigmas:
            W = np.exp(-D2 / (2.0 * s * s))
            W /= np.linalg.norm(W, axis=1, keepdims=True)
            W_list.append(W)
            G_list.append(np.einsum("ci,mik->cmk", W, Lg))

        tau2 = 0.43
        S = len(sigmas)
        out = np.zeros((B, N, 3), dtype=np.float64)

        for b in range(B):
            wb = weights[b].copy()
            # Two-pass per-event IRLS + dense MAP search over (sigma, center, u)
            for _pass in range(2):
                inv_v = wb / (sig[b] ** 2)
                best_ll = -np.inf
                best_si = 0
                best_c = 0
                best_u = np.zeros(3)
                for si in range(S):
                    Gm = G_list[si]
                    Gw = Gm * inv_v[None, :, None]
                    A = np.einsum("cmk,cml->ckl", Gw, Gm) + (1.0 / tau2) * np.eye(3)[None, :, :]
                    rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                    _, logdet = np.linalg.slogdet(A * tau2)
                    u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                    ll = -0.5 * logdet + 0.5 * np.sum(rhs * u, axis=1)
                    c_idx = int(np.argmax(ll))
                    if ll[c_idx] > best_ll:
                        best_ll = float(ll[c_idx])
                        best_si = si
                        best_c = c_idx
                        best_u = u[c_idx]
                pred = G_list[best_si][best_c] @ best_u
                r = np.abs(Y[b] - pred) / sig[b]
                wb = np.where(r <= 2.5, 1.0, (2.5 / np.maximum(r, 1e-9)) ** 2)

            X_hat = W_list[best_si][best_c][:, None] * best_u[None, :]
            fn = np.linalg.norm(X_hat)
            if fn < 0.05:
                X_hat *= 0.05 / max(fn, 1e-12)
            elif fn > 4.0:
                X_hat *= 4.0 / fn
            out[b] = X_hat

        return model.vector_to_volume(th.from_numpy(out))
""",
)

print("Generated 4 wrong controls successfully.")

# Control 5: strong-mmse-fixed-lambda
# Even stronger baseline: full Bayesian MMSE posterior mean over (center, sigma, u) +
# 2-step gain calibration + Huber IRLS, but ignores tissue conductivity mix (fixes lambda=0.5)
write_ctrl(
    "strong-mmse-fixed-lambda",
    """    def condition(self, volume, noise):
        vec = self.volume_to_vector(volume).detach().to(torch.float64).numpy()
        P = self.forward_matrices[0]["P"].detach().to(torch.float64).numpy()
        B, N, _ = vec.shape
        M = P.shape[0]
        P2 = P.reshape(M, 3 * N)
        V2 = vec.reshape(B, 3 * N)
        Y = V2 @ np.linalg.pinv(P2)
        sig = np.maximum(np.asarray(noise, dtype=np.float64), 1e-9)

        L_mid = 0.5 * (self.fields[0].astype(np.float64) + self.fields[1].astype(np.float64))
        xyz = self.xyz.astype(np.float64)
        diff = xyz[:, None, :] - xyz[None, :, :]
        D2 = np.sum(diff * diff, axis=2)

        W20 = np.exp(-D2 / (2.0 * 20.0 * 20.0))
        W20 /= np.linalg.norm(W20, axis=1, keepdims=True)
        G20 = np.einsum("ci,mik->cmk", W20, L_mid)

        ch_rms = np.sqrt(np.maximum(np.median(Y * Y, axis=0) - np.median(sig * sig, axis=0), 1e-6))
        lf_rms = np.linalg.norm(G20.reshape(N * 3, M), axis=0)
        g = ch_rms / np.maximum(lf_rms, 1e-9)
        g = np.clip(g / np.mean(g), np.exp(-0.5), np.exp(0.5))
        g /= np.mean(g)

        weights = np.ones((B, M), dtype=np.float64)
        tau2 = 0.43
        for _it in range(3):
            Gg = G20 * g[None, :, None]
            V_pred = np.zeros_like(Y)
            for b in range(B):
                inv_v = weights[b] / (sig[b] ** 2)
                Gw = Gg * inv_v[None, :, None]
                A = np.einsum("cmk,cml->ckl", Gw, Gg) + (1.0 / tau2) * np.eye(3)[None, :, :]
                rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                c_best = int(np.argmax(np.sum(rhs * u, axis=1)))
                V_pred[b] = G20[c_best] @ u[c_best]
            res = (Y - V_pred * g[None, :]) / sig
            abs_r = np.abs(res)
            weights = np.where(abs_r <= 2.5, 1.0, (2.5 / np.maximum(abs_r, 1e-9)) ** 2)
            num = np.sum(weights * V_pred * Y / (sig ** 2), axis=0)
            den = np.sum(weights * V_pred * V_pred / (sig ** 2), axis=0)
            g_new = np.where(den > 1e-12, num / den, g)
            g_new = np.clip(g_new, 0.4, 2.2)
            g = g_new / np.mean(g_new)

        return {"Y": Y, "sig": sig, "g": g, "weights": weights, "L_mid": L_mid, "D2": D2}
""",
    """    def forward(self, model, features):
        import numpy as np
        Y = features["Y"]
        sig = features["sig"]
        g = features["g"]
        weights = features["weights"]
        L_mid = features["L_mid"]
        D2 = features["D2"]

        B, M = Y.shape
        N = D2.shape[0]
        sigmas = np.linspace(10.0, 30.0, 11)
        W_list, G_list = [], []
        Lg = L_mid * g[:, None, None]
        for s in sigmas:
            W = np.exp(-D2 / (2.0 * s * s))
            W /= np.linalg.norm(W, axis=1, keepdims=True)
            W_list.append(W)
            G_list.append(np.einsum("ci,mik->cmk", W, Lg))

        tau2 = 0.43
        S = len(sigmas)
        out = np.zeros((B, N, 3), dtype=np.float64)

        for b in range(B):
            wb = weights[b].copy()
            for _pass in range(2):
                inv_v = wb / (sig[b] ** 2)
                logw = np.empty((S, N), dtype=np.float64)
                u_post = np.empty((S, N, 3), dtype=np.float64)
                for si in range(S):
                    Gm = G_list[si]
                    Gw = Gm * inv_v[None, :, None]
                    A = np.einsum("cmk,cml->ckl", Gw, Gm) + (1.0 / tau2) * np.eye(3)[None, :, :]
                    rhs = np.einsum("cmk,m->ck", Gw, Y[b])
                    _, logdet = np.linalg.slogdet(A * tau2)
                    u = np.linalg.solve(A, rhs[:, :, None])[..., 0]
                    logw[si] = -0.5 * logdet + 0.5 * np.sum(rhs * u, axis=1)
                    u_post[si] = u
                lw = logw - logw.max()
                pw = np.exp(lw)
                pw /= pw.sum()
                if _pass == 0:
                    si_m, c_m = np.unravel_index(int(np.argmax(logw)), (S, N))
                    pred = G_list[si_m][c_m] @ u_post[si_m, c_m]
                    r = np.abs(Y[b] - pred) / sig[b]
                    wb = np.where(r <= 2.5, 1.0, (2.5 / np.maximum(r, 1e-9)) ** 2)
                else:
                    acc = np.zeros((N, 3), dtype=np.float64)
                    for si in range(S):
                        acc += W_list[si].T @ (pw[si, :, None] * u_post[si])
                    fn = np.linalg.norm(acc)
                    if fn < 0.05:
                        acc *= 0.05 / max(fn, 1e-12)
                    elif fn > 4.0:
                        acc *= 4.0 / fn
                    out[b] = acc

        return model.vector_to_volume(th.from_numpy(out))
""",
)
print("Generated 5 wrong controls successfully.")
