#!/usr/bin/env bash
# Control 5: Very strong competent baseline using overtone-based vibration direction estimation (7.5-15.5 Hz)
# + cross-activity consensus f_hat and u_hat + oblique projection nulling v_s + zero-phase narrowband + RMS quiet gate.
set -euo pipefail

cat <<'EOF' > /workspace/utils_watch.py
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from kernels import domains

_CACHE = {}

def _sos(kind, args):
    k = (kind, args)
    if k not in _CACHE:
        if kind == "bp":
            lo, hi, fs = args
            _CACHE[k] = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")
        elif kind == "hp":
            cut, fs = args
            _CACHE[k] = butter(4, cut / (0.5 * fs), btype="high", output="sos")
    return _CACHE[k]

def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    fs = int(frequency)
    xyz = np.column_stack([x, y, z]).astype(np.float64, copy=True)
    N = len(xyz)

    # Despike high-frequency impulsive contacts
    if N >= 64:
        xh = sosfiltfilt(_sos("hp", (10.0, fs)), xyz, axis=0)
        he = np.linalg.norm(xh, axis=1)
        med = float(np.median(he)) + 1e-6
        bad = he > max(0.40, 8.5 * med)
        if bad.any() and bad.mean() < 0.25:
            idx = np.where(bad)[0]
            mask = np.zeros(N, dtype=bool)
            pad = max(2, int(round(0.03 * fs)))
            for i0 in idx:
                mask[max(0, i0 - pad):min(N, i0 + pad + 1)] = True
            good = ~mask
            if good.sum() > 20:
                for c in range(3):
                    xyz[mask, c] = np.interp(np.where(mask)[0], np.where(good)[0], xyz[good, c])

    # Estimate task-specific vibration direction from overtone band (7.5 - 15.5 Hz)
    if N >= 64:
        ov = sosfiltfilt(_sos("bp", (7.5, 15.5, fs)), xyz, axis=0)
        cov_ov = (ov.T @ ov) / N
        evals, evecs = np.linalg.eigh(cov_ov)
        v_hat = evecs[:, -1]
        ov_ratio = float(evals[-1] / (evals.sum() + 1e-12))
    else:
        v_hat = np.array([1.0, 0.0, 0.0])
        ov_ratio = 0.0

    # Tremor-band signal projected orthogonal to v_hat for cleaner f_hat / u_hat estimation
    bp = sosfiltfilt(_sos("bp", (3.2, 7.2, fs)), xyz, axis=0) if N >= 30 else xyz.copy()
    bp_orth = bp - (bp @ v_hat)[:, None] * v_hat[None, :] if ov_ratio > 0.55 else bp
    f_w, p_w = welch(bp_orth.T, fs=fs, nperseg=min(512, N))
    psd_tot = p_w.sum(axis=0)

    signal = np.c_[x, y, z, ACCW2]
    rms, hz, psd, ac = domains(signal, fs)
    return dict(
        xyz=xyz, bp=bp, bp_orth=bp_orth, v_hat=v_hat, ov_ratio=ov_ratio,
        f_w=f_w, psd_tot=psd_tot, rms=rms, hz=hz, psd=psd, ac=ac, fs=fs,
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
            gmean = np.exp(np.mean(np.log(psds[:, mask] + 1e-12), axis=0))
            f_hat = float(f_w[mask][int(np.argmax(gmean))])
        else:
            f_hat = 5.0
        return {"records": self.records, "fs": fs, "f_hat": f_hat}

    def reconstruct(self, merged):
        recs = merged["records"]
        fs = merged["fs"]
        f_hat = merged["f_hat"]
        N = len(recs[0]["xyz"])

        lo = max(3.0, f_hat - 0.80)
        hi = min(7.6, f_hat + 0.80)
        sos_nb = butter(4, [lo / (0.5 * fs), hi / (0.5 * fs)], btype="band", output="sos")

        nbs = []
        C_sum = np.zeros((3, 3), dtype=np.float64)
        for r in recs:
            nb = sosfiltfilt(sos_nb, r["xyz"], axis=0) if N >= 30 else r["xyz"].copy()
            nbs.append(nb)
            v = r["v_hat"]
            nb_clean = nb - (nb @ v)[:, None] * v[None, :] if r["ov_ratio"] > 0.55 else nb
            cov = (nb_clean.T @ nb_clean) / max(1, N)
            tr = float(np.trace(cov))
            if tr > 1e-10:
                C_sum += cov / tr

        _, eigvecs = np.linalg.eigh(C_sum)
        u_hat = eigvecs[:, -1]
        u_hat /= max(1e-12, float(np.linalg.norm(u_hat)))

        out = np.zeros((3, N, 3), dtype=np.float64)
        win = max(5, int(round(0.45 * fs)))
        ker = np.ones(win, dtype=np.float64) / win

        for s, r in enumerate(recs):
            nb = nbs[s]
            v = r["v_hat"]
            w_perp = np.cross(u_hat, v)
            wn = float(np.linalg.norm(w_perp))
            if r["ov_ratio"] > 0.55 and wn > 0.25:
                w_perp /= wn
                d_u = u_hat - np.dot(u_hat, v) * v
                d_u /= max(1e-8, float(np.dot(d_u, u_hat)))
                c_u = nb @ d_u
                c_w = nb @ w_perp
                est = c_u[:, None] * u_hat[None, :] + 0.5 * c_w[:, None] * w_perp[None, :]
            else:
                par = (nb @ u_hat)[:, None] * u_hat[None, :]
                est = par + 0.2 * (nb - par)

            rms = np.sqrt(np.maximum(np.convolve(np.sum(est ** 2, axis=1), ker, mode="same"), 0.0))
            gate = np.clip((rms - 0.05) / 0.055, 0.0, 1.0) ** 1.5
            est = est * gate[:, None]

            nrm = np.linalg.norm(est, axis=1, keepdims=True)
            out[s] = np.where(nrm > 1.999, est * (1.999 / np.maximum(nrm, 1e-12)), est)

        return out
EOF
