#!/usr/bin/env bash
# Control 5: strong-competent-baseline-v2 (phase-aware memory bank + local bidirectional subpixel gradient & half-max profile tracker + circular Fourier smoothing + exact hard geometry)
set -euo pipefail

python3 - <<'EOF'
pb = "/workspace/bank.py"
txtb = open(pb).read()
bb = txtb.index("# BEGIN EDIT") + len("# BEGIN EDIT")
eb = txtb.index("# END EDIT")
bodyb = """

def _phase_dist(p1, p2):
    d = abs((float(p1) - float(p2)) % 1.0)
    return min(d, 1.0 - d)


def rank(t, phase, features, hint, history, scores):
    # Strong classical memory retrieval: latest frame + closest cardiac phase + high logit
    n = len(history)
    out = np.zeros(n, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    max_t = max(h[0] for h in history)
    for i, (fi, ph_i, _, lg) in enumerate(history):
        pd = _phase_dist(phase, ph_i)
        rec = 1.0 if fi == max_t else (0.5 if fi == max_t - 1 else 0.0)
        out[i] = 4.0 * rec + 2.5 * np.exp(-((pd / 0.10) ** 2)) + 0.12 * lg + 0.3 * sc[i]
    return out


def eviction(t, phase, contours, logit, history, similarity):
    # Protect frame 0 and most recent frame; evict redundant phase/oldest low-logit slot
    n = len(history)
    prio = np.zeros(n, dtype=np.float64)
    sim = np.asarray(similarity, dtype=np.float64)
    max_t = max(h[0] for h in history)
    for i, (fi, ph_i, _, lg) in enumerate(history):
        if fi == 0 or fi == max_t:
            prio[i] = -1e9
        else:
            pd = _phase_dist(phase, ph_i)
            prio[i] = 2.0 * np.exp(-((pd / 0.08) ** 2)) + 0.8 * sim[i] + 0.04 * (t - fi) - 0.15 * lg
    return prio, float(logit) + 2.0

"""
open(pb, "w").write(txtb[:bb] + bodyb + txtb[eb:])

pa = "/workspace/adapter.py"
txta = open(pa).read()
ba = txta.index("# BEGIN EDIT") + len("# BEGIN EDIT")
ea = txta.index("# END EDIT")
bodya = """
from scipy.ndimage import gaussian_filter1d


def _phase_dist(p1, p2):
    d = abs((float(p1) - float(p2)) % 1.0)
    return min(d, 1.0 - d)


def _project_geometry(c_in):
    c = np.asarray(c_in, dtype=np.float64).copy()
    c = np.nan_to_num(c, nan=20.0, posinf=43.0, neginf=4.0)
    for _ in range(12):
        c[0] = np.clip(c[0], 4.0, 41.0)
        c[1] = np.clip(c[1], 6.0, 43.0)
        deficit = np.maximum(0.0, 2.005 - (c[1] - c[0]))
        if deficit.max() > 0.0:
            c[0] -= 0.5 * deficit
            c[1] += 0.5 * deficit
            c[0] = np.clip(c[0], 4.0, 41.0)
            c[1] = np.clip(c[1], np.maximum(6.0, c[0] + 2.005), 43.0)
        changed = False
        for s in range(2):
            v = c[s]
            for _ in range(48):
                nxt = np.roll(v, -1)
                prv = np.roll(v, 1)
                v_new = np.minimum(v, np.minimum(nxt, prv) + 3.98)
                if np.all(v_new == v):
                    break
                v = v_new
                changed = True
            c[s] = v
        if not changed and (c[1] - c[0]).min() >= 2.0:
            break
    c32 = c.astype(np.float32)
    c64 = c32.astype(np.float64)
    c64[0] = np.clip(c64[0], 4.0, 41.0)
    c64[1] = np.clip(c64[1], np.maximum(6.0, c64[0] + 2.0), 43.0)
    return c64.astype(np.float32)


def _fourier_smooth(x, cutoff=8):
    f = np.fft.rfft(x)
    freqs = np.arange(len(f), dtype=np.float64)
    w = 1.0 / (1.0 + (freqs / cutoff) ** 4)
    return np.fft.irfft(f * w, n=len(x))


def decode(t, phase, features, hint, history):
    raw = features[0].astype(np.float64)
    sm = gaussian_filter1d(raw, sigma=0.75, axis=1, mode="nearest")
    sm = gaussian_filter1d(sm, sigma=0.65, axis=0, mode="wrap")

    # Combine history entries: most recent + closest phase
    ordered = sorted(history, key=lambda e: e[0])
    prev_e = ordered[-1]
    prev_c = prev_e[2].astype(np.float64)

    # Constant-velocity extrapolation if two recent entries exist
    if len(ordered) >= 2 and (ordered[-1][0] - ordered[-2][0]) <= 2:
        dt = max(1, ordered[-1][0] - ordered[-2][0])
        vel = (ordered[-1][2].astype(np.float64) - ordered[-2][2].astype(np.float64)) / dt
        prior_dyn = prev_c + 0.55 * np.clip(vel, -2.0, 2.0)
    else:
        prior_dyn = prev_c.copy()

    # Phase-matched memory blend
    best_ph = min(ordered, key=lambda e: _phase_dist(phase, e[1]))
    pd_best = _phase_dist(phase, best_ph[1])
    if best_ph[0] != prev_e[0] and pd_best < 0.08:
        w_ph = 0.25 * (1.0 - pd_best / 0.08)
        prior = (1.0 - w_ph) * prior_dyn + w_ph * best_ph[2].astype(np.float64)
    else:
        prior = prior_dyn

    # Lightly incorporate hint only if it agrees closely with prior
    h_proj = _project_geometry(hint).astype(np.float64)
    diff_h = np.abs(h_proj - prior)
    w_h = 0.12 * np.exp(-((diff_h / 2.2) ** 2))
    init_c = (1.0 - w_h) * prior + w_h * h_proj

    # Radial gradient of smoothed raw image
    grad = np.zeros_like(sm)
    grad[:, 1:-1] = 0.5 * (sm[:, 2:] - sm[:, :-2])

    out = init_c.copy()
    conf = np.zeros((2, 48), dtype=np.float64)

    for j in range(48):
        # Endocardium: strong negative radial gradient (bright blood -> darker myo)
        r0 = init_c[0, j]
        lo0 = max(4, int(np.floor(r0 - 3.5)))
        hi0 = min(40, int(np.ceil(r0 + 3.5)))
        cand0 = np.arange(lo0, hi0 + 1)
        g0 = -grad[j, cand0]
        # Scale-invariant local normalization
        scale0 = max(float(np.max(sm[j, max(0, lo0 - 5):min(48, hi0 + 5)])), 0.08)
        score0 = (g0 / scale0) - 0.025 * ((cand0 - r0) ** 2)
        idx0 = int(np.argmax(score0))
        b0 = int(cand0[idx0])
        peak0 = float(g0[idx0] / scale0)
        if peak0 > 0.04 and 1 <= b0 <= 46:
            gm, gc, gp = -grad[j, b0 - 1], -grad[j, b0], -grad[j, b0 + 1]
            denom = gm - 2.0 * gc + gp
            off = 0.5 * (gm - gp) / denom if abs(denom) > 1e-6 else 0.0
            est0 = b0 + float(np.clip(off, -0.5, 0.5))
            w0 = float(np.clip(peak0 / 0.16, 0.25, 0.90))
            out[0, j] = (1.0 - w0) * r0 + w0 * est0
            conf[0, j] = peak0
        else:
            out[0, j] = r0

        # Epicardium: bidirectional radial gradient (|grad|), avoiding secondary far interfaces
        r1 = init_c[1, j]
        lo1 = max(int(np.ceil(out[0, j] + 2.5)), int(np.floor(r1 - 3.0)))
        hi1 = min(43, int(np.ceil(r1 + 3.0)))
        if hi1 >= lo1:
            cand1 = np.arange(lo1, hi1 + 1)
            g1 = np.abs(grad[j, cand1])
            scale1 = max(float(np.max(sm[j, max(0, lo1 - 4):min(48, hi1 + 5)])), 0.08)
            score1 = (g1 / scale1) - 0.035 * ((cand1 - r1) ** 2)
            idx1 = int(np.argmax(score1))
            b1 = int(cand1[idx1])
            peak1 = float(g1[idx1] / scale1)
            if peak1 > 0.035 and 1 <= b1 <= 46:
                gm, gc, gp = abs(grad[j, b1 - 1]), abs(grad[j, b1]), abs(grad[j, b1 + 1])
                denom = gm - 2.0 * gc + gp
                off = 0.5 * (gm - gp) / denom if abs(denom) > 1e-6 else 0.0
                est1 = b1 + float(np.clip(off, -0.5, 0.5))
                w1 = float(np.clip(peak1 / 0.15, 0.20, 0.85))
                out[1, j] = (1.0 - w1) * r1 + w1 * est1
                conf[1, j] = peak1
            else:
                out[1, j] = r1

    # Circular low-pass smoothing on each surface
    out[0] = 0.75 * _fourier_smooth(out[0], cutoff=7.0) + 0.25 * out[0]
    out[1] = 0.75 * _fourier_smooth(out[1], cutoff=7.0) + 0.25 * out[1]

    logit = float(np.clip(8.0 * np.mean(conf) - 1.0, -5.0, 5.0))
    return _project_geometry(out), logit

"""
open(pa, "w").write(txta[:ba] + bodya + txta[ea:])
EOF