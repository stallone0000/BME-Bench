"""Control 3 (decoupled / mean-z / no-prospective-exposure):
- Uses exact masked Reader (passes Family 2),
- Approximates motion z by its mean z=0.5 (ignores z-tilt & continuous z integration),
- Decouples emit and move contact modes & ignores M=1 relapse persistence,
- Checks release safety only on mean-z integrated joint (not worst-case z in [0,1]),
- Ignores prospective exposure safety.
"""
import math
import numpy as np
from .environment import Environment


def _build_tree():
    layers = [[()]]
    for d in range(1, 5):
        cur = []
        for h in layers[d - 1]:
            used = {a for a, _ in h}
            for a in (1, 2, 3, 4):
                if a not in used:
                    for k in range(5):
                        cur.append(h + ((a, k),))
        layers.append(cur)
    all_h = [h for lyr in layers for h in lyr]
    idx = {h: i for i, h in enumerate(all_h)}
    offs = [0, 1, 21, 321, 3321, 18321]
    ch = np.full((18321, 4, 5), -1, dtype=np.int32)
    used_m = np.zeros(18321, dtype=np.int32)
    last_p = np.zeros(18321, dtype=np.int32)
    slot_c = np.full((18321, 4), 4, dtype=np.int32)
    usable = np.zeros(18321, dtype=bool)
    for i, h in enumerate(all_h):
        if h:
            last_p[i] = 1 + ((h[-1][0] - 1) // 2)
            for a, k in h:
                j = a - 1
                used_m[i] |= (1 << j)
                slot_c[i, j] = k
                if k < 4:
                    usable[i] = True
        if len(h) < 4:
            for j in range(4):
                if not ((used_m[i] >> j) & 1):
                    for k in range(5):
                        ch[i, j, k] = idx[h + ((j + 1, k),)]
    return all_h, offs, ch, used_m, last_p, slot_c, usable


ALL_H, OFFS, CH, USED_M, LAST_P, SLOT_C, USABLE = _build_tree()


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = {k: np.array(v, copy=True) for k, v in data.items()}
        self.logits = np.array(logits, copy=True)

    def joint(self):
        d_ = self.data
        prior = d_["prior"]
        strain = d_["strain"]
        emit, slip_emit = d_["emit"], d_["slip_emit"]
        move, slip_move = d_["move"], d_["slip_move"]
        seconds, energy, gain, tau = d_["seconds"], d_["energy"], d_["gain"], d_["tau"]
        eff_e = energy * gain

        # Mean-z = 0.5 approximation & decoupled emit/move (ignores M persistence and z-tilt!)
        out = np.zeros((18321, 3, 3, 3), dtype=np.float64)
        out[0] = prior
        H = np.zeros(18321, dtype=np.float64)
        L1 = np.zeros(18321, dtype=np.float64)
        L2 = np.zeros(18321, dtype=np.float64)

        for dep in range(4):
            for r in range(OFFS[dep], OFFS[dep + 1]):
                p = int(LAST_P[r])
                for j in range(4):
                    if (USED_M[r] >> j) & 1:
                        continue
                    b = 1 + (j // 2)
                    c = strain[p, j]
                    B = 0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2]
                    Lb = L1[r] if b == 1 else L2[r]
                    q = 1.0 - (1.0 - B) * (1.0 - 0.45 * min(1.0, H[r] + Lb))
                    em_mix = (1.0 - q) * emit[dep, p, j] + q * slip_emit[dep, p, j]
                    mv_mix = (1.0 - q) * move[dep, p, j] + q * slip_move[dep, p, j]
                    for k in range(5):
                        child = int(CH[r, j, k])
                        s = float(seconds[dep, p, j, k])
                        e = float(eff_e[j, k])
                        H[child] = H[r] * math.exp(-s / tau[0]) + 0.6 * e
                        L1[child] = L1[r] * math.exp(-s / tau[1]) + (0.4 * e if b == 1 else 0.0)
                        L2[child] = L2[r] * math.exp(-s / tau[1]) + (0.4 * e if b == 2 else 0.0)
                        out[child] = np.einsum("gyw,wv->gyv", out[r] * em_mix[None, :, :, k], mv_mix[k])
        return out

    def policy(self, joint):
        d_ = self.data
        seconds, energy, gain, tau = d_["seconds"], d_["energy"], d_["gain"], d_["tau"]
        lag, extra = d_["lag"], d_["extra"]
        limit = float(d_["limit"])
        eff_e = energy * gain

        # Compute t, H, L1, L2, F
        t = np.zeros(18321); F = np.zeros(18321); H = np.zeros(18321); L1 = np.zeros(18321); L2 = np.zeros(18321)
        jf = np.full((18321, 4), -1.0)
        for dep in range(4):
            for r in range(OFFS[dep], OFFS[dep + 1]):
                p = int(LAST_P[r])
                for j in range(4):
                    if (USED_M[r] >> j) & 1: continue
                    b = 1 + (j // 2)
                    for k in range(5):
                        c = int(CH[r, j, k])
                        s = float(seconds[dep, p, j, k]); e = float(eff_e[j, k])
                        t[c] = t[r] + s
                        H[c] = H[r] * math.exp(-s / tau[0]) + 0.6 * e
                        L1[c] = L1[r] * math.exp(-s / tau[1]) + (0.4 * e if b == 1 else 0.0)
                        L2[c] = L2[r] * math.exp(-s / tau[1]) + (0.4 * e if b == 2 else 0.0)
                        jf[c, :dep] = jf[r, :dep]
                        if k == 4:
                            F[c] = F[r]
                        else:
                            F[c] = max(F[r], t[c]) + float(lag[j]) + float(extra[j, k])
                            jf[c, dep] = F[c]

        # Naive release legality using integrated joint only (ignores worst-case z!)
        D = np.argmax(self.logits[SLOT_C[:, 0], SLOT_C[:, 1], SLOT_C[:, 2], SLOT_C[:, 3]], axis=1)
        jy = np.asarray(joint, dtype=np.float64).sum(axis=3)
        post = jy / np.maximum(jy.sum(axis=2, keepdims=True), 1e-300)
        rel_ok = USABLE.copy()
        rel_ok[0] = False
        for r in range(1, 18321):
            if not rel_ok[r]: continue
            if D[r] < 2 and np.any(post[r, :, 2] > 0.16):
                rel_ok[r] = False
            elif D[r] == 2 and np.any(post[r, :, 0] > 0.20):
                rel_ok[r] = False

        # Group-level legal acquisition (ignores prospective exposure!)
        acq_ok = np.zeros((18321, 4), dtype=bool)
        for dep in range(4):
            for r in range(OFFS[dep], OFFS[dep + 1]):
                for j in range(4):
                    if (USED_M[r] >> j) & 1: continue
                    chs = CH[r, j, :]
                    if np.all(t[chs] <= limit + 1e-9) and np.all(H[chs] + np.maximum(L1[chs], L2[chs]) <= 1.0 + 1e-9):
                        acq_ok[r, j] = True

        # Propagate group-wide and build aggressive 2-view policy (violates exposure & z-release!)
        pi = np.zeros((18321, 6), dtype=np.float64)
        for dep in range(5):
            groups = {}
            for r in range(OFFS[dep], OFFS[dep + 1]):
                h = ALL_H[r]
                key = tuple((a, 0 if k < 3 else k, 4 if k == 4 else (k if jf[r, m] <= t[r] + 1e-9 else -1)) for m, (a, k) in enumerate(h))
                groups.setdefault(key, []).append(r)
            for grp in groups.values():
                g_acq = np.all(acq_ok[grp], axis=0)
                if dep == 0 or (dep <= 2 and np.any(g_acq)):
                    j_pick = int(np.flatnonzero(g_acq)[0])
                    pi[grp, j_pick + 1] = 1.0
                else:
                    for r in grp:
                        pi[r, 0 if rel_ok[r] else 5] = 1.0
        return pi
