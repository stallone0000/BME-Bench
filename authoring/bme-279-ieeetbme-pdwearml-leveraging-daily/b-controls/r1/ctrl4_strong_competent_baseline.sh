#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong competent classical multi-activity baseline (STFT + 2nd-harmonic overtone nulling + cross-activity axis/freq fusion + Wiener gating)
cat > /workspace/utils_watch.py <<'PY'
import numpy as np
from scipy.signal import stft, istft

def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = int(frequency)
    xyz = np.column_stack((x, y, z)).astype(np.float64, copy=True)
    n = xyz.shape[0]
    nperseg = int(round(0.96 * fs))
    noverlap = int(round(0.75 * nperseg))
    nfft = 256 if fs == 100 else 512

    freqs, times, Z = stft(xyz, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=nfft, axis=0)
    # Z shape: (n_freq, 3, n_time)
    Z = np.transpose(Z, (0, 2, 1))  # (F, T, 3)

    # Identify tremor band and 2nd-harmonic band
    tr_mask = (freqs >= 3.8) & (freqs <= 7.0)
    h2_mask = (freqs >= 7.8) & (freqs <= 14.5)
    f_tr = freqs[tr_mask]
    Z_tr = Z[tr_mask]  # (F_tr, T, 3)
    Z_h2 = Z[h2_mask]  # (F_h2, T, 3)

    # Framewise 2nd-harmonic power and dominant vibration direction from overtone
    T = Z.shape[1]
    h2_pow = np.sum(np.abs(Z_h2) ** 2, axis=(0, 2))  # (T,)
    tr_pow = np.sum(np.abs(Z_tr) ** 2, axis=(0, 2))  # (T,)

    # Estimate per-frame vibration direction from strongest 2nd-harmonic bin
    v_frame = np.zeros((T, 3), dtype=np.float64)
    v_conf = np.zeros(T, dtype=np.float64)
    h2_bin_pow = np.sum(np.abs(Z_h2) ** 2, axis=2)  # (F_h2, T)
    best_h2_idx = np.argmax(h2_bin_pow, axis=0)
    for t_i in range(T):
        cvec = Z_h2[best_h2_idx[t_i], t_i, :]
        # Real-part dominant axis of complex 3-vector
        re = np.real(cvec)
        im = np.imag(cvec)
        M = np.outer(re, re) + np.outer(im, im)
        w, vecs = np.linalg.eigh(M)
        v_frame[t_i] = vecs[:, -1]
        v_conf[t_i] = float(w[-1])

    # Per-frame tremor-band dominant axis and peak frequency
    tr_bin_pow = np.sum(np.abs(Z_tr) ** 2, axis=2)  # (F_tr, T)
    best_tr_idx = np.argmax(tr_bin_pow, axis=0)
    tr_peak_f = f_tr[best_tr_idx]
    tr_peak_p = tr_bin_pow[best_tr_idx, np.arange(T)]

    return {
        "Z": Z,
        "freqs": freqs,
        "n": n,
        "fs": fs,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "nfft": nfft,
        "tr_mask": tr_mask,
        "h2_pow": h2_pow,
        "tr_pow": tr_pow,
        "v_frame": v_frame,
        "v_conf": v_conf,
        "tr_peak_f": tr_peak_f,
        "tr_peak_p": tr_peak_p,
    }
PY

cat > /workspace/activity_combination_loader.py <<'PY'
import numpy as np
from scipy.signal import istft
from scipy.ndimage import gaussian_filter1d

class ActivityCombLoader:
    def __init__(self, records):
        self.records = records

    def merge_horizontal(self):
        # Jointly estimate person-specific tremor axis u0 and frequency f0 across all 3 activities
        # using frames where tremor-band power is high relative to 2nd-harmonic power.
        cov = np.zeros((3, 3), dtype=np.float64)
        f_num = 0.0
        f_den = 0.0
        for rec in self.records:
            Z = rec["Z"]
            freqs = rec["freqs"]
            mask = (freqs >= 4.4) & (freqs <= 6.2)
            Z_sub = Z[mask]  # (F_sub, T, 3)
            f_sub = freqs[mask]
            p_sub = np.sum(np.abs(Z_sub) ** 2, axis=2)  # (F_sub, T)
            bi = np.argmax(p_sub, axis=0)
            pk_p = p_sub[bi, np.arange(Z.shape[1])]
            pk_f = f_sub[bi]
            # Weight inversely by 2nd-harmonic presence (penalize vibration frames)
            h2_med = float(np.median(rec["h2_pow"])) + 1e-12
            w_frame = pk_p / (1.0 + 6.0 * rec["h2_pow"] / h2_med)
            for t_i in range(Z.shape[1]):
                cvec = Z_sub[bi[t_i], t_i, :]
                M = np.outer(np.real(cvec), np.real(cvec)) + np.outer(np.imag(cvec), np.imag(cvec))
                cov += w_frame[t_i] * M
                f_num += w_frame[t_i] * pk_f[t_i]
                f_den += w_frame[t_i]

        vals, vecs = np.linalg.eigh(cov)
        u0 = vecs[:, -1]
        u0 /= max(float(np.linalg.norm(u0)), 1e-12)
        f0 = float(np.clip(f_num / max(f_den, 1e-12), 4.65, 5.95))
        return {"u0": u0, "f0": f0, "records": self.records}

    def reconstruct(self, merged):
        u0 = merged["u0"]
        f0 = merged["f0"]
        recs = merged["records"]
        outs = []

        for rec in recs:
            Z = rec["Z"].copy()  # (F, T, 3)
            freqs = rec["freqs"]
            F, T, _ = Z.shape
            v_frame = rec["v_frame"]
            v_conf = rec["v_conf"]
            h2_med = float(np.median(v_conf)) + 1e-12

            # Estimate noise floor per bin in tremor band from lowest-power frames
            band_mask = (freqs >= max(3.6, f0 - 1.1)) & (freqs <= min(7.1, f0 + 1.1))
            Z_out = np.zeros_like(Z)

            for t_i in range(T):
                v = v_frame[t_i]
                # Ensure v is well separated from u0 before oblique projection
                dot_uv = float(np.dot(u0, v))
                use_oblique = (v_conf[t_i] > 0.35 * h2_med) and (abs(dot_uv) < 0.78)
                if use_oblique:
                    # Oblique projection onto u0 along v
                    p_vec = (u0 - dot_uv * v) / max(1.0 - dot_uv * dot_uv, 0.25)
                else:
                    p_vec = u0

                # Project tremor-band bins onto p_vec -> scalar along u0 + small orthogonal residual
                for fi in np.where(band_mask)[0]:
                    cvec = Z[fi, t_i, :]
                    amp_u = np.dot(cvec, p_vec)
                    # Smooth spectral taper around f0
                    df = abs(freqs[fi] - f0)
                    spec_w = np.exp(-0.5 * (df / 0.65) ** 2)
                    Z_out[fi, t_i, :] = (spec_w * amp_u) * u0

            # Smooth framewise Wiener gate based on projected band energy vs noise floor
            sig_e = np.sum(np.abs(Z_out[band_mask]) ** 2, axis=(0, 2))
            sig_e_sm = gaussian_filter1d(sig_e, sigma=1.2)
            noise_e = float(np.percentile(sig_e_sm, 25)) * 1.6 + 1e-9
            gain = np.maximum(0.0, (sig_e_sm - noise_e) / (sig_e_sm + 0.5 * noise_e))
            Z_out *= gain[None, :, None]

            _, x_rec = istft(
                np.transpose(Z_out, (0, 2, 1)),
                fs=rec["fs"],
                window="hann",
                nperseg=rec["nperseg"],
                noverlap=rec["noverlap"],
                nfft=rec["nfft"],
                time_axis=-1,
                freq_axis=0,
            )
            x_rec = x_rec.T[: rec["n"], :]
            if x_rec.shape[0] < rec["n"]:
                pad = np.zeros((rec["n"] - x_rec.shape[0], 3), dtype=np.float64)
                x_rec = np.vstack([x_rec, pad])
            norms = np.linalg.norm(x_rec, axis=-1, keepdims=True)
            x_rec = np.where(norms > 2.0, x_rec * (2.0 / np.maximum(norms, 1e-12)), x_rec)
            outs.append(x_rec)

        return np.stack(outs, axis=0).astype(np.float64)
PY
exec /tests/test.sh
