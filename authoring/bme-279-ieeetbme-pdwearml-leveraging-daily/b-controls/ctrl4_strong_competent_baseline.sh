#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# Full cross-activity consensus f_hat (geometric mean PSD) + cross-activity consensus u_hat (normalized cov SVD)
# + zero-phase narrowband filtering + high-freq despiking + soft directional shrinkage + RMS quiet gate.
# Bug-free, passes all structural/boundary/determinism/memory checks, but lacks explicit
# vibration+overtone oblique subspace separation and non-stationary frequency/direction tracking.
set -euo pipefail

cat <<'EOF' > /workspace/utils_watch.py
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from kernels import domains

_SOS_CACHE = {}

def _get_sos(kind, args):
    key = (kind, args)
    if key not in _SOS_CACHE:
        if kind == "bp":
            lo, hi, fs = args
            _SOS_CACHE[key] = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")
        elif kind == "hp":
            cut, fs = args
            _SOS_CACHE[key] = butter(4, cut / (0.5 * fs), btype="high", output="sos")
    return _SOS_CACHE[key]

def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = int(frequency)
    xyz = np.column_stack([x, y, z]).astype(np.float64, copy=True)
    N = len(xyz)

    # Mild high-frequency despiker for sharp impacts
    if N >= 64:
        sos_hi = _get_sos("hp", (9.5, fs))
        xh = sosfiltfilt(sos_hi, xyz, axis=0)
        h_env = np.linalg.norm(xh, axis=1)
        med = float(np.median(h_env)) + 1e-6
        bad = h_env > max(0.45, 9.0 * med)
        if bad.any() and bad.mean() < 0.20:
            idx = np.where(bad)[0]
            mask = np.zeros(N, dtype=bool)
            pad = max(2, int(round(0.03 * fs)))
            for i0 in idx:
                mask[max(0, i0 - pad):min(N, i0 + pad + 1)] = True
            good = ~mask
            if good.sum() > 20:
                for c in range(3):
                    xyz[mask, c] = np.interp(np.where(mask)[0], np.where(good)[0], xyz[good, c])

    sos_wide = _get_sos("bp", (3.2, 7.2, fs))
    bp = sosfiltfilt(sos_wide, xyz, axis=0) if N >= 30 else xyz.copy()
    f_w, p_w = welch(bp.T, fs=fs, nperseg=min(512, N))
    psd_tot = p_w.sum(axis=0)

    signal = np.c_[x, y, z, ACCW2]
    rms, hz, psd, ac = domains(signal, fs)
    return dict(
        xyz=xyz, bp=bp, f_w=f_w, psd_tot=psd_tot,
        rms=rms, hz=hz, psd=psd, ac=ac, fs=fs,
    )
EOF

cat <<'EOF' > /workspace/activity_combination_loader.py
import numpy as np
from scipy.signal import butter, sosfiltfilt

class ActivityCombLoader:
    def __init__(self, records):
        self.records = records
        self.activity_ids = (9, 10, 11)

    def merge_horizontal(self):
        fs = int(self.records[0]["fs"])
        f_w = self.records[0]["f_w"]
        psds = np.stack([r["psd_tot"] for r in self.records], axis=0)
        mask = (f_w >= 3.8) & (f_w <= 6.4)
        if mask.any():
            # Cross-activity geometric mean PSD to pick consensus tremor frequency
            gmean = np.exp(np.mean(np.log(psds[:, mask] + 1e-12), axis=0))
            f_hat = float(f_w[mask][int(np.argmax(gmean))])
        else:
            f_hat = 5.0
        return {
            "records": self.records,
            "fs": fs,
            "f_hat": f_hat,
        }

    def reconstruct(self, merged):
        recs = merged["records"]
        fs = merged["fs"]
        f_hat = merged["f_hat"]
        N = len(recs[0]["xyz"])

        lo = max(2.9, f_hat - 0.85)
        hi = min(7.7, f_hat + 0.85)
        sos_nb = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")

        nbs = []
        C_sum = np.zeros((3, 3), dtype=np.float64)
        for r in recs:
            nb = sosfiltfilt(sos_nb, r["xyz"], axis=0) if N >= 30 else r["xyz"].copy()
            nbs.append(nb)
            cov = (nb.T @ nb) / max(1, N)
            tr = float(np.trace(cov))
            if tr > 1e-10:
                C_sum += cov / tr

        eigvals, eigvecs = np.linalg.eigh(C_sum)
        u_hat = eigvecs[:, -1]
        u_norm = float(np.linalg.norm(u_hat))
        if u_norm < 1e-12:
            u_hat = np.array([1.0, 0.0, 0.0])
        else:
            u_hat = u_hat / u_norm

        out = np.zeros((3, N, 3), dtype=np.float64)
        win = max(5, int(round(0.55 * fs)))
        ker = np.ones(win, dtype=np.float64) / win

        for s in range(3):
            nb = nbs[s]
            # Soft directional projection: keep component along u_hat plus damped transverse
            par = (nb @ u_hat)[:, None] * u_hat[None, :]
            perp = nb - par
            est = par + 0.18 * perp

            # Smooth RMS gate to suppress quiet stretches
            pwr = np.convolve(np.sum(par ** 2, axis=1), ker, mode="same")
            rms = np.sqrt(np.maximum(pwr, 0.0))
            gate = np.clip((rms - 0.045) / 0.055, 0.0, 1.0) ** 1.5
            est = est * gate[:, None]

            # Instrument range cap <= 2.0 m/s^2
            nrm = np.linalg.norm(est, axis=1, keepdims=True)
            est = np.where(nrm > 1.999, est * (1.999 / np.maximum(nrm, 1e-12)), est)
            out[s] = est

        return out
EOF
