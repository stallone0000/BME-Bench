#!/usr/bin/env bash
# Control 4: strong-competent-baseline (bug-free classical subpixel gradient + EWMA + recency bank + hard geometry)
set -euo pipefail

python3 - <<'EOF'
# Update bank.py with a clean classical recency-weighted policy (always keeps recent frames)
pb = "/workspace/bank.py"
txtb = open(pb).read()
bb = txtb.index("# BEGIN EDIT") + len("# BEGIN EDIT")
eb = txtb.index("# END EDIT")
bodyb = """

def rank(t, phase, features, hint, history, scores):
    # Classical recency + affinity blend (prefers most recent frames + supplied score)
    out = np.asarray(scores, dtype=np.float64).copy()
    for i, (fi, ph_i, _, lg) in enumerate(history):
        out[i] = 0.5 * out[i] + 0.15 * fi
    return out


def eviction(t, phase, contours, logit, history, similarity):
    # Simple FIFO eviction protecting frame 0
    prio = np.zeros(len(history), dtype=np.float64)
    for i, (fi, _, _, _) in enumerate(history):
        prio[i] = -1e9 if fi == 0 else float(t - fi)
    return prio, 100.0

"""
open(pb, "w").write(txtb[:bb] + bodyb + txtb[eb:])

# Update adapter.py with a strong classical parabolic subpixel gradient + EWMA + hint fusion tracker
pa = "/workspace/adapter.py"
txta = open(pa).read()
ba = txta.index("# BEGIN EDIT") + len("# BEGIN EDIT")
ea = txta.index("# END EDIT")
bodya = """

def _project_geometry(c_in):
    c = np.asarray(c_in, dtype=np.float64).copy()
    c = np.nan_to_num(c, nan=20.0, posinf=43.0, neginf=4.0)
    for _ in range(8):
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


def decode(t, phase, features, hint, history):
    f1 = features[1].astype(np.float64)
    prev_entry = max(history, key=lambda e: e[0])
    prev_c = prev_entry[2].astype(np.float64)
    h_proj = _project_geometry(hint).astype(np.float64)

    # Classical EWMA prior combining previous contour and proposal
    init_c = 0.65 * prev_c + 0.35 * h_proj

    grad = np.zeros_like(f1)
    grad[:, 1:-1] = 0.5 * (f1[:, 2:] - f1[:, :-2])

    out = init_c.copy()
    for j in range(48):
        r0 = init_c[0, j]
        cand = np.arange(max(4, int(np.floor(r0 - 4.0))), min(41, int(np.ceil(r0 + 4.0)) + 1))
        if len(cand) > 0:
            score_e = -grad[j, cand] - 0.04 * (cand - r0) ** 2
            best = cand[int(np.argmax(score_e))]
            if 1 <= best <= 46:
                g_m, g_0, g_p = -grad[j, best - 1], -grad[j, best], -grad[j, best + 1]
                denom = g_m - 2.0 * g_0 + g_p
                off = 0.5 * (g_m - g_p) / denom if abs(denom) > 1e-6 else 0.0
                out[0, j] = best + np.clip(off, -0.5, 0.5)
            else:
                out[0, j] = float(best)

        r1 = init_c[1, j]
        lo = max(int(np.ceil(out[0, j] + 2.5)), int(np.floor(r1 - 4.0)))
        hi = min(43, int(np.ceil(r1 + 4.0)))
        if hi >= lo:
            cand = np.arange(lo, hi + 1)
            score_o = np.abs(grad[j, cand]) - 0.05 * (cand - r1) ** 2
            best = cand[int(np.argmax(score_o))]
            if 1 <= best <= 46:
                g_m, g_0, g_p = abs(grad[j, best - 1]), abs(grad[j, best]), abs(grad[j, best + 1])
                denom = g_m - 2.0 * g_0 + g_p
                off = 0.5 * (g_m - g_p) / denom if abs(denom) > 1e-6 else 0.0
                out[1, j] = best + np.clip(off, -0.5, 0.5)
            else:
                out[1, j] = float(best)

    for s in range(2):
        out[s] = 0.25 * np.roll(out[s], -1) + 0.50 * out[s] + 0.25 * np.roll(out[s], 1)

    return _project_geometry(out), 2.0

"""
open(pa, "w").write(txta[:ba] + bodya + txta[ea:])
EOF
