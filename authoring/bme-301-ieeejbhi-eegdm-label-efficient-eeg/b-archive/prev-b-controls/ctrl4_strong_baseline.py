"""Control 4: strong-competent-baseline.
A genuinely strong, bug-free classical + learned-inverse baseline:
1. Self-supervised cached multi-layer ridge+nonlinear 200 Hz token-to-voltage inverter
   trained on rich synthetic EEG + spikes + slow waves + artifacts via the frozen Encoder.
2. Per-lead robust spatial unmixing via regularized LCMV beamformer using cross-epoch
   robust sensor covariance (downweighting high-amplitude outlier samples/jumps & bad leads).
3. Prototype-informed Wiener temporal filtering + localized event-envelope soft gating
   preserving spike slopes and slow rebounds while suppressing background & inactive epochs.
"""

CLASSIFIER_EXT = '''    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        cache = getattr(LatentActivityReducer, "_strong_ctrl_cache", None)
        if cache is None:
            from encoder import Encoder
            enc = Encoder()
            rng = np.random.default_rng(20260401)
            n_tr = 48
            t = np.arange(1000, dtype=np.float64) / 200.0
            freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
            pink = np.zeros_like(freqs)
            pink[freqs >= 0.4] = 1.0 / (freqs[freqs >= 0.4] ** 0.55)
            pink[freqs > 40.0] *= np.exp(-0.5 * ((freqs[freqs > 40.0] - 40.0) / 14.0) ** 2)
            X = np.zeros((n_tr, 8, 1000), dtype=np.float32)
            for b in range(n_tr):
                for c in range(8):
                    z = rng.normal(size=len(freqs)) + 1j * rng.normal(size=len(freqs))
                    z[0] = 0.0
                    bg = np.fft.irfft(z * pink, n=1000)
                    bg = bg / (np.std(bg) + 1e-8) * rng.uniform(5.0, 18.0)
                    # Add realistic spikes + slow rebounds + occasional steps/blinks/EMG
                    for _ in range(int(rng.integers(1, 5))):
                        tc = rng.uniform(0.15, 4.85)
                        ws = rng.uniform(0.010, 0.024)
                        ds = rng.uniform(0.075, 0.16)
                        wl = rng.uniform(0.045, 0.10)
                        rs = rng.uniform(0.20, 0.65)
                        amp = rng.uniform(-110.0, 110.0)
                        dt = t - tc
                        bg += amp * (-np.exp(-0.5 * (dt / ws) ** 2) + rs * np.exp(-0.5 * ((dt - ds) / wl) ** 2))
                    if rng.random() < 0.25:
                        tc = rng.uniform(0.2, 4.8)
                        bg += rng.uniform(-130, 130) * np.exp(-0.5 * ((t - tc) / rng.uniform(0.08, 0.16)) ** 2)
                    if rng.random() < 0.20:
                        tj = rng.uniform(0.2, 4.8)
                        dt = t - tj
                        bg += rng.uniform(-120, 120) * (dt > 0) * np.exp(-np.maximum(dt, 0) / rng.uniform(0.2, 0.7))
                    X[b, c] = np.clip(bg, -240.0, 240.0)
            tok_tr = enc(X)  # (n_tr, 3, 250, 2, 8, 8)

            def _featurize(tok_arr):
                # (B, 3, 250, 2, 8, 8) -> per lead (B, 8, 250, 48)
                base = tok_arr.transpose(0, 4, 2, 1, 3, 5).reshape(tok_arr.shape[0], 8, 250, 48).astype(np.float64)
                # Add logit of mean gates to linearize sigmoid saturation
                means = np.clip(tok_arr[:, :, :, 0, :, :].transpose(0, 3, 2, 1, 4).reshape(tok_arr.shape[0], 8, 250, 24), 1e-4, 1.0 - 1e-4)
                logits = np.log(means / (1.0 - means))
                f0 = np.concatenate([base, logits], axis=-1)  # 72 dims per pool
                K = 4
                fp = np.pad(f0, ((0, 0), (0, 0), (K, K), (0, 0)), mode="edge")
                ctx = [fp[:, :, i:i + 250, :] for i in range(2 * K + 1)]
                return np.concatenate(ctx, axis=-1)

            Ftr = _featurize(tok_tr)  # (n_tr, 8, 250, 72*9)
            D = Ftr.shape[-1]
            # Fit per-lead weights (capturing lead-specific cond bias)
            Ws = np.zeros((8, D + 1, 4), dtype=np.float64)
            reg = 5.0 * np.eye(D + 1)
            reg[-1, -1] = 1e-4
            for c in range(8):
                Fc = Ftr[:, c].reshape(-1, D)
                Fc = np.concatenate([Fc, np.ones((Fc.shape[0], 1))], axis=1)
                Yc = X[:, c].reshape(-1, 4).astype(np.float64)
                Ws[c] = np.linalg.solve(Fc.T @ Fc + reg, Fc.T @ Yc)
            cache = (Ws, _featurize)
            LatentActivityReducer._strong_ctrl_cache = cache

        Ws, featurize = cache
        B = tokens.shape[0]
        Fte = featurize(tokens)  # (B, 8, 250, D)
        D = Fte.shape[-1]
        v_hat = np.zeros((B, 8, 1000), dtype=np.float64)
        for c in range(8):
            Fc = Fte[:, c].reshape(-1, D)
            Fc = np.concatenate([Fc, np.ones((Fc.shape[0], 1))], axis=1)
            v_hat[:, c] = (Fc @ Ws[c]).reshape(B, 1000)

        # Bandpass sensor estimate mildly (0.5 - 38 Hz) to reject DC/EMG before spatial unmixing
        freqs = np.fft.rfftfreq(1000, d=1.0 / 200.0)
        bp = np.ones_like(freqs)
        bp[freqs < 0.5] = 0.0
        hp = (freqs >= 0.5) & (freqs < 1.2)
        bp[hp] = 0.5 * (1.0 - np.cos(np.pi * (freqs[hp] - 0.5) / 0.7))
        lp = freqs > 32.0
        bp[lp] = np.exp(-0.5 * ((freqs[lp] - 32.0) / 10.0) ** 2)
        v_filt = np.fft.irfft(np.fft.rfft(v_hat, axis=-1) * bp[None, None, :], n=1000, axis=-1)

        # Robust cross-epoch noise covariance + LCMV spatial filter (with outlier trimming)
        X_flat = v_filt.transpose(1, 0, 2).reshape(8, -1)  # (8, B*1000)
        # Keep samples with moderate energy (background + recurring artifacts, excluding extreme spikes)
        norms = np.linalg.norm(X_flat, axis=0)
        med_n = np.median(norms)
        keep = norms <= 2.2 * med_n + 1e-6
        X_bg = X_flat[:, keep] if np.sum(keep) > 200 else X_flat
        cov = (X_bg @ X_bg.T) / max(1, X_bg.shape[1])
        cov = cov + (0.08 * np.trace(cov) / 8.0 + 1.0) * np.eye(8)
        cov_inv = np.linalg.inv(cov)

        # LCMV weights: W_lcmv = (M^T Sigma^-1 M)^-1 M^T Sigma^-1
        MtCi = maps.T @ cov_inv
        W_lcmv = np.linalg.solve(MtCi @ maps + 1e-3 * np.eye(2), MtCi)  # (2, 8)
        s_est = np.einsum("sc,bct->bst", W_lcmv, v_filt)
        return {"s_est": s_est, "v_filt": v_filt}
'''

DECODER_SRC = '''import numpy as np

def reconstruct(features, maps, prototype):
    """Return two source time series per epoch in microvolts."""
    s_est = np.asarray(features["s_est"], dtype=np.float64)
    B, _, T = s_est.shape
    out = np.zeros((B, 2, T), dtype=np.float64)

    # Prototype-matched envelope detection + Wiener-weighted local gating
    for s in range(2):
        proto = np.asarray(prototype[s], dtype=np.float64)
        p_norm2 = float(np.sum(proto * proto)) + 1e-8
        # Build matched filter kernel aligned at center=32
        # Cross-correlation at lag t0: sum_i proto[i] * x[t0 + i - 32]
        # Equivalent to convolving x with proto[::-1] shifted appropriately
        p_rev = proto[::-1]
        # Estimate robust noise sigma across all epochs of this subject
        mad = float(np.median(np.abs(s_est[:, s] - np.median(s_est[:, s])))) * 1.4826
        sigma = max(mad, 3.0)

        for b in range(B):
            x = s_est[b, s]
            # Correlate with prototype centered at idx 32
            xp = np.pad(x, (32, 68), mode="constant")
            corr = np.correlate(xp, proto, mode="valid") / p_norm2  # length 1000, amplitude estimate
            # Also compute residual check: positive correlation only (since spike is negative in proto)
            corr_pos = np.maximum(corr, 0.0)
            # Detect local activity mask using smooth envelope around detected peaks
            thr = max(18.0, 2.4 * sigma)
            # Soft gate per sample based on max correlation in a [-35, +75] sample window
            # (covering spike rise through slow rebound)
            win_score = np.zeros(T, dtype=np.float64)
            # Dilate corr_pos across prototype support [-32..+68]
            # Fast vectorized dilation via shifted slices every 4 samples
            for shift in range(-28, 69, 4):
                if shift >= 0:
                    sl = np.pad(corr_pos[:T - shift], (shift, 0))
                else:
                    sl = np.pad(corr_pos[-shift:], (0, -shift))
                # Weight by prototype envelope at this offset
                w_env = float(np.max(np.abs(proto[max(0, 32 + shift - 4):min(101, 32 + shift + 5)])))
                win_score = np.maximum(win_score, sl * (0.45 + 0.55 * w_env))

            # Smooth sigmoid gate around threshold
            gate = 1.0 / (1.0 + np.exp(-(win_score - thr) / max(4.0, 0.35 * sigma)))
            # Suppress weak leakage below 0.15
            gate = np.where(win_score < 0.65 * thr, 0.0, gate)
            # Wiener-like shrinkage on gated waveform
            snr2 = (win_score / (sigma + 1e-6)) ** 2
            shrink = snr2 / (snr2 + 1.5)
            y_hat = x * gate * shrink
            out[b, s] = y_hat

    # Enforce output amplitude and slope bounds cleanly
    out = np.clip(out, -129.0, 129.0)
    # Smooth any tiny adjacent-sample excess > 64 uV
    for b in range(B):
        for s in range(2):
            d = np.diff(out[b, s])
            if np.max(np.abs(d)) > 64.0:
                out[b, s] *= 64.0 / np.max(np.abs(d))
    return out.astype(np.float32)
'''
