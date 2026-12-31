"""Helper to patch utils_detector.py and utils_feature.py suffixes cleanly for Controls 3 & 4."""
import sys
from pathlib import Path

ENV_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-315-journalofneu-pyhfo-2-0-an-open-sou/environment")

def build_patched(out_dir: Path, det_suffix: str, feat_suffix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ["utils_filter.py", "frontend.py", "pipeline.py", "smoke.py"]:
        (out_dir / f).write_bytes((ENV_DIR / f).read_bytes())
    det_orig = (ENV_DIR / "utils_detector.py").read_bytes()
    det_prefix = det_orig[:det_orig.index(b"    def resolve(")]
    (out_dir / "utils_detector.py").write_bytes(det_prefix + det_suffix.encode("utf-8"))

    feat_orig = (ENV_DIR / "utils_feature.py").read_bytes()
    feat_prefix = feat_orig[:feat_orig.index(b"def review(")]
    (out_dir / "utils_feature.py").write_bytes(feat_prefix + feat_suffix.encode("utf-8"))

CTRL3_DET = '''    def resolve(self, raw, band):
        """Control 3: Decoupled single-channel (contact 0 only) classical Hilbert detector."""
        from scipy.signal import hilbert, butter, sosfiltfilt
        raw = np.asarray(raw, dtype=np.float64)
        band = np.asarray(band, dtype=np.float64)
        n = raw.shape[0]
        x0 = band[:, 0, :]
        r0 = raw[:, 0, :]
        env = np.abs(hilbert(x0, axis=-1))
        # Smooth envelope with 15-sample boxcar
        ker = np.ones(15, dtype=np.float64) / 15.0
        senv = np.apply_along_axis(lambda a: np.convolve(a, ker, mode="same"), 1, env)
        # Peak in [131, 381]
        c = 131 + np.argmax(senv[:, 131:382], axis=1)
        peak = senv[np.arange(n), c]
        bg = np.median(senv, axis=1) + 1e-6
        snr = peak / bg
        # Width around peak where senv >= peak * exp(-2)
        l = np.zeros(n, dtype=np.float64)
        r = np.zeros(n, dtype=np.float64)
        v = np.zeros((n, 512), dtype=np.float64)
        spec_conc = np.zeros(n, dtype=np.float64)
        t = np.arange(512, dtype=np.float64)
        for i in range(n):
            ci = int(c[i])
            thr = max(peak[i] * np.exp(-2.0), bg[i] * 1.5)
            li = ci
            while li > 0 and senv[i, li] >= thr:
                li -= 1
            ri = ci
            while ri < 511 and senv[i, ri] >= thr:
                ri += 1
            dur = np.clip(ri - li, 40, 200)
            li = int(np.clip(ci - dur // 2, 0, 512 - dur))
            ri = int(li + dur)
            l[i], r[i] = float(li), float(ri)
            sig_s = max(dur / 4.0, 12.0)
            win = np.exp(-0.5 * ((t - ci) / sig_s) ** 2)
            v[i] = x0[i] * win
            seg = x0[i, li:ri]
            psd = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
            spec_conc[i] = float(np.max(psd) / (np.sum(psd) + 1e-12))

        # Single-channel spike score from 10-70 Hz raw contact 0
        sos_spk = butter(3, [10.0, 70.0], btype="bandpass", fs=2000.0, output="sos")
        r_spk = sosfiltfilt(sos_spk, r0, axis=-1)
        spk_z = np.zeros(n, dtype=np.float64)
        for i in range(n):
            ci = int(c[i])
            a, b = max(0, ci - 30), min(512, ci + 31)
            mad = np.median(np.abs(r_spk[i] - np.median(r_spk[i]))) * 1.4826 + 1e-6
            spk_z[i] = float(np.max(np.abs(r_spk[i, a:b])) / mad)

        return {"snr": snr, "spec_conc": spec_conc, "spk_z": spk_z, "l": l, "r": r, "v": v}
'''

CTRL3_FEAT = '''def review(features):
    """Control 3 review: single-channel logistic mapping."""
    snr = np.asarray(features["snr"], dtype=np.float64)
    sc = np.asarray(features["spec_conc"], dtype=np.float64)
    spk_z = np.asarray(features["spk_z"], dtype=np.float64)
    l = np.asarray(features["l"], dtype=np.float64)
    r = np.asarray(features["r"], dtype=np.float64)
    v = np.asarray(features["v"], dtype=np.float64)
    n = len(snr)
    out = np.zeros((n, 516), dtype=np.float64)
    logit_p = 0.6 * (snr - 3.5) + 4.0 * (sc - 0.12)
    out[:, 0] = 1.0 / (1.0 + np.exp(-np.clip(logit_p, -20.0, 20.0)))
    logit_q = 0.55 * (spk_z - 5.5)
    out[:, 1] = 1.0 / (1.0 + np.exp(-np.clip(logit_q, -20.0, 20.0)))
    out[:, 2] = np.clip(np.rint(l), 0.0, 492.0)
    out[:, 3] = np.clip(np.rint(r), out[:, 2] + 20.0, np.minimum(512.0, out[:, 2] + 300.0))
    out[:, 4:] = np.clip(v, -250.0, 250.0)
    return out
'''

CTRL4_DET = '''    def resolve(self, raw, band):
        """Control 4: Strong competent classical multi-channel HFO solver.
        Uses per-clip adaptive reference subtraction (ch2), narrow line-harmonic notching,
        Hilbert envelope Gaussian fitting, narrowband/STFT spectral masking, multi-channel
        dipole correlation, envelope symmetry, broadband/transient rejection, and focal
        bandpass spike detection. (No joint batch subspace unmixing, no spike-ringing
        deconvolution, no parametric chirped-carrier nonlinear fit.)
        """
        from scipy.signal import hilbert, butter, sosfiltfilt, stft, istft
        raw = np.asarray(raw, dtype=np.float64)
        band = np.asarray(band, dtype=np.float64)
        n = raw.shape[0]
        fs = 2000.0
        t = np.arange(512, dtype=np.float64)

        # 1) Remove stationary line harmonics (50/60 Hz multiples in 80-500 Hz) via FFT edge estimation
        freqs = np.fft.rfftfreq(512, d=1.0 / fs)
        line_mask = np.zeros_like(freqs, dtype=bool)
        for base in (50.0, 60.0):
            for k in range(2, 9):
                fk = base * k
                if 80.0 <= fk <= 480.0:
                    line_mask |= (np.abs(freqs - fk) <= 3.0)

        # Clean common-mode per clip using OLS of ch0 and ch1 against ch2 on outer regions
        edge_idx = np.concatenate([np.arange(0, 100), np.arange(412, 512)])
        foc0 = np.zeros((n, 512), dtype=np.float64)
        foc1 = np.zeros((n, 512), dtype=np.float64)
        cm_est = np.zeros((n, 512), dtype=np.float64)

        for i in range(n):
            b0, b1, b2 = band[i, 0], band[i, 1], band[i, 2]
            denom = float(np.dot(b2[edge_idx], b2[edge_idx])) + 1e-8
            a0 = float(np.clip(np.dot(b0[edge_idx], b2[edge_idx]) / denom, 0.2, 2.5))
            a1 = float(np.clip(np.dot(b1[edge_idx], b2[edge_idx]) / denom, 0.2, 2.5))
            # Check if harmonic lines dominate edges and notch if strong
            f0_s = b0 - a0 * b2
            f1_s = b1 - a1 * b2
            F0 = np.fft.rfft(f0_s)
            F1 = np.fft.rfft(f1_s)
            med_pow = float(np.median(np.abs(F0[(freqs >= 90) & (freqs <= 460)]) ** 2)) + 1e-12
            strong_lines = line_mask & ((np.abs(F0) ** 2) > 12.0 * med_pow)
            if np.any(strong_lines):
                F0[strong_lines] *= 0.15
                F1[strong_lines] *= 0.15
                f0_s = np.fft.irfft(F0, n=512)
                f1_s = np.fft.irfft(F1, n=512)
            foc0[i] = f0_s
            foc1[i] = f1_s
            cm_est[i] = a0 * b2

        # 2) Hilbert envelope & Gaussian support estimation on foc0
        env = np.abs(hilbert(foc0, axis=-1))
        gk = np.exp(-0.5 * (np.arange(-12, 13) / 4.5) ** 2)
        gk /= np.sum(gk)
        senv = np.apply_along_axis(lambda a: np.convolve(a, gk, mode="same"), 1, env)

        # Low-freq focal spike signal (8-65 Hz on raw0 - a0_raw * raw2)
        sos_spk = butter(3, [8.0, 65.0], btype="bandpass", fs=fs, output="sos")
        raw_bp = sosfiltfilt(sos_spk, raw, axis=-1)
        sos_hp = butter(3, 5.0, btype="highpass", fs=fs, output="sos")
        raw_hp = sosfiltfilt(sos_hp, raw, axis=-1)

        l_arr = np.zeros(n, dtype=np.float64)
        r_arr = np.zeros(n, dtype=np.float64)
        v_arr = np.zeros((n, 512), dtype=np.float64)

        f_snr = np.zeros(n, dtype=np.float64)
        f_dip = np.zeros(n, dtype=np.float64)
        f_widesp = np.zeros(n, dtype=np.float64)
        f_sym = np.zeros(n, dtype=np.float64)
        f_spec = np.zeros(n, dtype=np.float64)
        f_imp = np.zeros(n, dtype=np.float64)
        f_spk_z = np.zeros(n, dtype=np.float64)
        f_spk_dip = np.zeros(n, dtype=np.float64)

        for i in range(n):
            ci = int(131 + np.argmax(senv[i, 131:382]))
            pk = float(senv[i, ci])
            bg_med = float(np.median(senv[i]))
            bg_mad = float(np.median(np.abs(senv[i] - bg_med))) * 1.4826 + 1e-6
            f_snr[i] = (pk - bg_med) / bg_mad

            # Estimate Gaussian sigma from half-max region around peak
            half_thr = bg_med + 0.5 * max(pk - bg_med, 1e-6)
            li = ci
            while li > 0 and senv[i, li] >= half_thr:
                li -= 1
            ri = ci
            while ri < 511 and senv[i, ri] >= half_thr:
                ri += 1
            fwhm = max(float(ri - li), 16.0)
            sig_s = float(np.clip(fwhm / 2.3548, 14.0, 46.0))
            # Refine center as energy-weighted centroid within +/- 1.5 sigma
            w0 = max(0, int(ci - 1.5 * sig_s))
            w1 = min(512, int(ci + 1.5 * sig_s) + 1)
            wt = np.maximum(senv[i, w0:w1] - bg_med, 0.0) ** 2
            if float(np.sum(wt)) > 1e-9:
                c_ref = float(np.sum(np.arange(w0, w1) * wt) / np.sum(wt))
                c_ref = float(np.clip(np.rint(c_ref), 131, 381))
            else:
                c_ref = float(ci)

            L_est = int(np.rint(c_ref - 2.0 * sig_s))
            R_est = int(np.rint(c_ref + 2.0 * sig_s))
            L_est = int(np.clip(L_est, 0, 492))
            R_est = int(np.clip(R_est, L_est + 20, min(512, L_est + 300)))
            l_arr[i] = float(L_est)
            r_arr[i] = float(R_est)

            # Spatial dipole correlation on [L_est, R_est)
            seg0 = foc0[i, L_est:R_est]
            seg1 = foc1[i, L_est:R_est]
            n0 = float(np.linalg.norm(seg0)) + 1e-9
            n1 = float(np.linalg.norm(seg1)) + 1e-9
            # Polarity-reversed correlation: positive if ch1 is anti-correlated with ch0
            f_dip[i] = float(-np.dot(seg0, seg1) / (n0 * n1))
            # Ratio of focal energy to common-mode energy on raw band
            b0_seg = band[i, 0, L_est:R_est]
            b2_seg = band[i, 2, L_est:R_est]
            f_widesp[i] = float(np.dot(b0_seg, b2_seg) / ((np.linalg.norm(b0_seg) + 1e-9) * (np.linalg.norm(b2_seg) + 1e-9)))

            # Envelope symmetry around c_ref (abrupt onset + exponential decay is asymmetric)
            ci_r = int(c_ref)
            left_sl = senv[i, max(0, ci_r - int(2 * sig_s)) : ci_r]
            right_sl = senv[i, ci_r : min(512, ci_r + int(2 * sig_s))]
            le = float(np.mean(left_sl)) if len(left_sl) > 3 else 0.0
            re = float(np.mean(right_sl)) if len(right_sl) > 3 else 0.0
            # Also measure rise sharpness vs decay
            f_sym[i] = float((le - re) / (le + re + 1e-6))

            # Spectral peakiness in [L_est, R_est)
            win_h = np.hanning(len(seg0))
            spec = np.abs(np.fft.rfft(seg0 * win_h, n=512)) ** 2
            s_sum = float(np.sum(spec)) + 1e-12
            p_idx = int(np.argmax(spec))
            lo_b = max(0, p_idx - 10)
            hi_b = min(len(spec), p_idx + 11)
            f_spec[i] = float(np.sum(spec[lo_b:hi_b]) / s_sum)

            # Raw sharp transient / spike ringing ratio: max |diff(raw_hp)| vs band peak
            d_raw = np.abs(np.diff(raw_hp[i, 0, L_est:R_est] - raw_hp[i, 2, L_est:R_est]))
            f_imp[i] = float((np.max(d_raw) if len(d_raw) else 0.0) / (pk + 1e-6))

            # Waveform recovery: STFT Wiener-masked focal band signal weighted by Gaussian envelope
            # Narrowband filter around estimated center frequency f_hat +/- 65 Hz
            f_hat = float(freqs[p_idx])
            f_lo = max(80.0, f_hat - 65.0)
            f_hi = min(500.0, f_hat + 65.0)
            F_sig = np.fft.rfft(foc0[i])
            taper = np.exp(-0.5 * ((freqs - f_hat) / 55.0) ** 2)
            taper[(freqs < 75.0) | (freqs > 510.0)] = 0.0
            v_nb = np.fft.irfft(F_sig * taper, n=512)
            g_win = np.exp(-0.5 * ((t - c_ref) / (1.35 * sig_s)) ** 2)
            v_arr[i] = v_nb * g_win

            # Focal spike detection around c_ref +/- 24 samples (12 ms)
            r0_b, r1_b, r2_b = raw_bp[i, 0], raw_bp[i, 1], raw_bp[i, 2]
            den_r = float(np.dot(r2_b[edge_idx], r2_b[edge_idx])) + 1e-8
            ar0 = float(np.clip(np.dot(r0_b[edge_idx], r2_b[edge_idx]) / den_r, 0.2, 2.5))
            ar1 = float(np.clip(np.dot(r1_b[edge_idx], r2_b[edge_idx]) / den_r, 0.2, 2.5))
            rf0 = r0_b - ar0 * r2_b
            rf1 = r1_b - ar1 * r2_b
            sa, sb = max(0, ci_r - 26), min(512, ci_r + 27)
            mad_r = float(np.median(np.abs(rf0 - np.median(rf0)))) * 1.4826 + 1e-6
            pk_idx = sa + int(np.argmax(np.abs(rf0[sa:sb])))
            f_spk_z[i] = float(np.abs(rf0[pk_idx]) / mad_r)
            s0_w = rf0[max(0, pk_idx - 10) : min(512, pk_idx + 11)]
            s1_w = rf1[max(0, pk_idx - 10) : min(512, pk_idx + 11)]
            f_spk_dip[i] = float(-np.dot(s0_w, s1_w) / ((np.linalg.norm(s0_w) + 1e-9) * (np.linalg.norm(s1_w) + 1e-9)))

        return {
            "f_snr": f_snr,
            "f_dip": f_dip,
            "f_widesp": f_widesp,
            "f_sym": f_sym,
            "f_spec": f_spec,
            "f_imp": f_imp,
            "f_spk_z": f_spk_z,
            "f_spk_dip": f_spk_dip,
            "l": l_arr,
            "r": r_arr,
            "v": v_arr,
        }
'''

CTRL4_FEAT = '''def review(features):
    """Control 4 review: calibrated classical multi-feature classifier + source/support."""
    snr = np.asarray(features["f_snr"], dtype=np.float64)
    dip = np.asarray(features["f_dip"], dtype=np.float64)
    widesp = np.asarray(features["f_widesp"], dtype=np.float64)
    sym = np.asarray(features["f_sym"], dtype=np.float64)
    spec = np.asarray(features["f_spec"], dtype=np.float64)
    imp = np.asarray(features["f_imp"], dtype=np.float64)
    spk_z = np.asarray(features["f_spk_z"], dtype=np.float64)
    spk_dip = np.asarray(features["f_spk_dip"], dtype=np.float64)
    l = np.asarray(features["l"], dtype=np.float64)
    r = np.asarray(features["r"], dtype=np.float64)
    v = np.asarray(features["v"], dtype=np.float64)

    n = len(snr)
    out = np.zeros((n, 516), dtype=np.float64)

    # Combine multi-channel physical cues
    logit_p = (
        5.2 * (dip - 0.35)
        - 3.5 * np.maximum(widesp - 0.25, 0.0)
        + 4.5 * (spec - 0.42)
        - 4.5 * np.maximum(-sym - 0.14, 0.0)
        - 0.45 * np.maximum(imp - 3.2, 0.0)
        + 0.25 * np.minimum(snr - 3.0, 8.0)
    )
    out[:, 0] = 1.0 / (1.0 + np.exp(-np.clip(logit_p, -20.0, 20.0)))

    logit_q = 0.70 * (spk_z - 5.0) + 2.8 * (spk_dip - 0.25)
    out[:, 1] = 1.0 / (1.0 + np.exp(-np.clip(logit_q, -20.0, 20.0)))

    out[:, 2] = np.clip(np.rint(l), 0.0, 492.0)
    out[:, 3] = np.clip(np.rint(r), out[:, 2] + 20.0, np.minimum(512.0, out[:, 2] + 300.0))
    out[:, 4:] = np.clip(v, -250.0, 250.0)
    return out
'''

if __name__ == "__main__":
    base = Path("/data/shared/benchmarks/bme-bench/authoring/bme-315-journalofneu-pyhfo-2-0-an-open-sou/b-controls")
    # Control 2 workspace
    c2 = base / "ws_ctrl2_bypass"
    c2.mkdir(parents=True, exist_ok=True)
    for f in ["utils_filter.py", "frontend.py", "utils_detector.py", "utils_feature.py", "smoke.py"]:
        (c2 / f).write_bytes((ENV_DIR / f).read_bytes())
    (c2 / "pipeline.py").write_bytes((base / "ctrl2_pipeline_bypass.py").read_bytes())

    build_patched(base / "ws_ctrl3_decoupled", CTRL3_DET, CTRL3_FEAT)
    build_patched(base / "ws_ctrl4_strong_baseline", CTRL4_DET, CTRL4_FEAT)
    print("Built all wrong-control workspaces.")
