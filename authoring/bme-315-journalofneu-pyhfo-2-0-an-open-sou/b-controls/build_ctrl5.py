"""Control 5: Tuned very strong classical multi-channel HFO solver (non-parametric STFT/Hilbert).
Uses adaptive batch common-mode subtraction, FFT comb notching, Hilbert Gaussian fit,
multi-channel dipole + far-field rejection, abrupt-onset skewness check, raw impulse check,
and focal bandpass spike detection with carefully calibrated logistic weights.
Does NOT perform nonlinear chirped-Gaussian variable projection or backward damped-resonance fit.
"""
from pathlib import Path
from build_controls import build_patched

CTRL5_DET = '''    def resolve(self, raw, band):
        from scipy.signal import hilbert, butter, sosfiltfilt
        raw = np.asarray(raw, dtype=np.float64)
        band = np.asarray(band, dtype=np.float64)
        n = raw.shape[0]
        fs = 2000.0
        t = np.arange(512, dtype=np.float64)
        freqs = np.fft.rfftfreq(512, d=1.0 / fs)

        # Estimate batch-level common-mode regression from flanks [0:100] and [412:512]
        flank = np.concatenate([np.arange(0, 100), np.arange(412, 512)])
        b2_f = band[:, 2, flank].ravel()
        b1_f = band[:, 1, flank].ravel()
        b0_f = band[:, 0, flank].ravel()
        den = float(np.dot(b2_f, b2_f)) + 1e-8
        w0_est = float(np.clip(np.dot(b0_f, b2_f) / den, 0.3, 2.2))
        w1_est = float(np.clip(np.dot(b1_f, b2_f) / den, 0.3, 2.2))

        # Batch line-harmonic notch detection on flanks
        F_flank = np.mean(np.abs(np.fft.rfft(band[:, 0, :], axis=-1)) ** 2, axis=0)
        in_band = (freqs >= 85.0) & (freqs <= 470.0)
        med_f = float(np.median(F_flank[in_band])) + 1e-12
        notch_bins = np.zeros_like(freqs, dtype=bool)
        for base in (50.0, 60.0):
            for k in range(2, 9):
                fk = base * k
                if 85.0 <= fk <= 470.0:
                    idx_k = int(np.argmin(np.abs(freqs - fk)))
                    if F_flank[idx_k] > 5.0 * med_f:
                        notch_bins |= (np.abs(freqs - fk) <= 4.0)

        clean_b = band.copy()
        if np.any(notch_bins):
            FB = np.fft.rfft(clean_b, axis=-1)
            FB[:, :, notch_bins] *= 0.05
            clean_b = np.fft.irfft(FB, n=512, axis=-1)

        # Common-mode subtracted channels 0 and 1
        foc0 = clean_b[:, 0, :] - w0_est * clean_b[:, 2, :]
        foc1 = clean_b[:, 1, :] - w1_est * clean_b[:, 2, :]
        # Combine dipole-enhanced search trace
        combo = foc0 - 0.45 * foc1
        env = np.abs(hilbert(combo, axis=-1))
        gk = np.exp(-0.5 * (np.arange(-14, 15) / 5.0) ** 2)
        gk /= np.sum(gk)
        senv = np.apply_along_axis(lambda a: np.convolve(a, gk, mode="same"), 1, env)

        sos_spk = butter(3, [10.0, 75.0], btype="bandpass", fs=fs, output="sos")
        raw_bp = sosfiltfilt(sos_spk, raw, axis=-1)
        r2_f = raw_bp[:, 2, flank].ravel()
        den_r = float(np.dot(r2_f, r2_f)) + 1e-8
        wr0 = float(np.clip(np.dot(raw_bp[:, 0, flank].ravel(), r2_f) / den_r, 0.2, 2.2))
        wr1 = float(np.clip(np.dot(raw_bp[:, 1, flank].ravel(), r2_f) / den_r, 0.2, 2.2))
        rf0_all = raw_bp[:, 0, :] - wr0 * raw_bp[:, 2, :]
        rf1_all = raw_bp[:, 1, :] - wr1 * raw_bp[:, 2, :]

        l_arr = np.zeros(n, dtype=np.float64)
        r_arr = np.zeros(n, dtype=np.float64)
        v_arr = np.zeros((n, 512), dtype=np.float64)
        f_dip = np.zeros(n, dtype=np.float64)
        f_far = np.zeros(n, dtype=np.float64)
        f_spec = np.zeros(n, dtype=np.float64)
        f_skew = np.zeros(n, dtype=np.float64)
        f_imp = np.zeros(n, dtype=np.float64)
        f_amp = np.zeros(n, dtype=np.float64)
        f_spk_z = np.zeros(n, dtype=np.float64)
        f_spk_dip = np.zeros(n, dtype=np.float64)

        for i in range(n):
            ci = int(131 + np.argmax(senv[i, 131:382]))
            pk = float(senv[i, ci])
            bg_med = float(np.median(senv[i, flank]))
            half_thr = bg_med + 0.5 * max(pk - bg_med, 1e-6)
            li = ci
            while li > 0 and senv[i, li] >= half_thr:
                li -= 1
            ri = ci
            while ri < 511 and senv[i, ri] >= half_thr:
                ri += 1
            sig_s = float(np.clip((ri - li) / 2.3548, 15.0, 45.0))
            w0 = max(0, int(ci - 1.8 * sig_s))
            w1 = min(512, int(ci + 1.8 * sig_s) + 1)
            wt = np.maximum(senv[i, w0:w1] - bg_med, 0.0) ** 2
            c_ref = float(np.clip(np.rint(np.sum(np.arange(w0, w1) * wt) / (np.sum(wt) + 1e-12)), 131, 381))
            L_est = int(np.clip(np.rint(c_ref - 2.0 * sig_s), 0, 492))
            R_est = int(np.clip(np.rint(c_ref + 2.0 * sig_s), L_est + 20, min(512, L_est + 300)))
            l_arr[i], r_arr[i] = float(L_est), float(R_est)

            # Analytic projection on Gaussian window around c_ref
            gw = np.exp(-0.5 * ((t - c_ref) / sig_s) ** 2)
            s0 = foc0[i] * gw
            s1 = foc1[i] * gw
            b0 = clean_b[i, 0] * gw
            b2 = clean_b[i, 2] * gw
            e0 = float(np.dot(s0, s0)) + 1e-8
            f_dip[i] = float(-np.dot(s0, s1) / e0)
            f_far[i] = float(np.dot(b0, b2) / (float(np.dot(b0, b0)) + 1e-8))
            f_amp[i] = float(np.sqrt(2.0 * e0 / (float(np.sum(gw**2)) + 1e-8)))

            # Spectral concentration around peak freq
            spec = np.abs(np.fft.rfft(s0, n=512)) ** 2
            p_idx = int(np.argmax(spec))
            f_hat = float(freqs[p_idx])
            f_spec[i] = float(np.sum(spec[max(0, p_idx - 12):min(len(spec), p_idx + 13)]) / (np.sum(spec) + 1e-12))

            # Envelope skewness (abrupt onset + exponential decay -> right tail heavier than left)
            ci_r = int(c_ref)
            left_s = senv[i, max(0, ci_r - int(2.0 * sig_s)):ci_r]
            right_s = senv[i, ci_r:min(512, ci_r + int(2.0 * sig_s))]
            f_skew[i] = float((np.mean(right_s) - np.mean(left_s)) / (np.mean(right_s) + np.mean(left_s) + 1e-6))

            # Raw impulse check
            sa_i, sb_i = max(0, ci_r - 70), min(512, ci_r + 71)
            f_imp[i] = float(np.max(np.abs(np.diff(raw[i, 0, sa_i:sb_i]))))

            # Fixed-frequency Gaussian bandpass + Gaussian envelope waveform estimate (no chirp tracking)
            F0 = np.fft.rfft(foc0[i])
            taper = np.exp(-0.5 * ((freqs - f_hat) / 48.0) ** 2)
            taper[(freqs < 78.0) | (freqs > 505.0)] = 0.0
            v_nb = np.fft.irfft(F0 * taper, n=512)
            v_arr[i] = v_nb * np.exp(-0.5 * ((t - c_ref) / (1.35 * sig_s)) ** 2)

            # Focal spike score
            sa, sb = max(0, ci_r - 25), min(512, ci_r + 26)
            mad_r = float(np.median(np.abs(rf0_all[i, flank] - np.median(rf0_all[i, flank])))) * 1.4826 + 1e-6
            pk_idx = sa + int(np.argmax(np.abs(rf0_all[i, sa:sb])))
            f_spk_z[i] = float(np.abs(rf0_all[i, pk_idx]) / mad_r)
            w_s0 = rf0_all[i, max(0, pk_idx - 10):min(512, pk_idx + 11)]
            w_s1 = rf1_all[i, max(0, pk_idx - 10):min(512, pk_idx + 11)]
            f_spk_dip[i] = float(-np.dot(w_s0, w_s1) / ((np.linalg.norm(w_s0) + 1e-9) * (np.linalg.norm(w_s1) + 1e-9)))

        return dict(dip=f_dip, far=f_far, spec=f_spec, skew=f_skew, imp=f_imp, amp=f_amp,
                    spk_z=f_spk_z, spk_dip=f_spk_dip, l=l_arr, r=r_arr, v=v_arr)
'''

CTRL5_FEAT = '''def review(features):
    from scipy.special import expit
    dip = np.asarray(features["dip"], dtype=np.float64)
    far = np.asarray(features["far"], dtype=np.float64)
    spec = np.asarray(features["spec"], dtype=np.float64)
    skew = np.asarray(features["skew"], dtype=np.float64)
    imp = np.asarray(features["imp"], dtype=np.float64)
    amp = np.asarray(features["amp"], dtype=np.float64)
    spk_z = np.asarray(features["spk_z"], dtype=np.float64)
    spk_dip = np.asarray(features["spk_dip"], dtype=np.float64)
    l = np.asarray(features["l"], dtype=np.float64)
    r = np.asarray(features["r"], dtype=np.float64)
    v = np.asarray(features["v"], dtype=np.float64)

    ev = (
        10.0 * (dip - 0.14)
        - 7.0 * np.maximum(far - 0.15, 0.0)
        + 6.0 * (spec - 0.55)
        - 6.0 * np.maximum(skew - 0.16, 0.0)
        - 0.14 * np.maximum(imp - 36.0, 0.0)
        - 0.6 * np.maximum(6.0 - amp, 0.0)
    )
    p = expit(ev)
    q = expit(0.75 * (spk_z - 5.2) + 3.0 * (spk_dip - 0.25))
    out = np.zeros((len(dip), 516), dtype=np.float64)
    out[:, 0] = p
    out[:, 1] = q
    out[:, 2] = np.clip(np.rint(l), 0.0, 492.0)
    out[:, 3] = np.clip(np.rint(r), out[:, 2] + 20.0, np.minimum(512.0, out[:, 2] + 300.0))
    out[:, 4:] = np.clip(v, -250.0, 250.0)
    return out
'''

if __name__ == "__main__":
    base = Path("/data/shared/benchmarks/bme-bench/authoring/bme-315-journalofneu-pyhfo-2-0-an-open-sou/b-controls")
    build_patched(base / "ws_ctrl5_tuned_baseline", CTRL5_DET, CTRL5_FEAT)
    print("Built ctrl5_tuned_baseline.")
