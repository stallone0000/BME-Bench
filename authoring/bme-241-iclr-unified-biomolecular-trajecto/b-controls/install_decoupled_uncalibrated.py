#!/usr/bin/env python3
"""Control 3: Decoupled / uncalibrated rigid-chain baseline.

Fits each chain rigidly per record without detector gain calibration, without
collective bank imputation (uses linear interpolation over chain gaps), and
without separating persistent axial faults from real screw excursions.
"""
import pathlib

BODY = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        return _decoupled_recover(self, ref, bank, y0, yt, t, sigma, mask)


def _fit_rigid_chain(ref_c, obs_c, w):
    w = np.asarray(w, dtype=np.float64)
    ws = w.sum()
    if ws < 1e-9:
        return None
    wn = w / ws
    mu_r = (ref_c * wn[:, None]).sum(axis=0)
    mu_o = (obs_c * wn[:, None]).sum(axis=0)
    rc = ref_c - mu_r
    oc = obs_c - mu_o
    C = (rc * wn[:, None]).T @ oc
    U, _, Vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(U @ Vt))
    if d == 0.0:
        d = 1.0
    U[:, 2] *= d
    R = U @ Vt
    return (ref_c - ref_c.mean(axis=0)) @ R + (mu_o - (mu_r - ref_c.mean(axis=0)) @ R)


def _kabsch_pose(src, dst, w=None):
    if w is None:
        w = np.ones(len(src), dtype=np.float64)
    wn = w / w.sum()
    ms = (src * wn[:, None]).sum(axis=0)
    md = (dst * wn[:, None]).sum(axis=0)
    C = ((src - ms) * wn[:, None]).T @ (dst - md)
    U, _, Vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(U @ Vt))
    if d == 0.0:
        d = 1.0
    U[:, 2] *= d
    R = U @ Vt
    return R, ms, md


def _decoupled_recover(matcher, ref, bank, y0, yt, t, sigma, mask):
    F, N, _ = y0.shape
    t1 = t[:, 0, 0]
    ref_chains = ref.reshape(4, 13, 3)

    # Naive uncalibrated endpoint estimate: (yt - (1-t)y0)/t, blended with y0 when t is small
    est_g = np.where(mask[:, :, None], (yt - (1.0 - t) * y0) / t, 0.0)
    # Per-frame global pose against ref (ignoring gain and faults)
    R_rec = np.zeros((F, 3, 3), dtype=np.float64)
    b_rec = np.zeros((F, 3), dtype=np.float64)
    ref_m = ref.mean(axis=0)

    chains_can = np.zeros((F, 4, 13, 3), dtype=np.float64)
    chain_valid = np.zeros((F, 4), dtype=bool)

    for k in range(F):
        obs_idx = mask[k]
        w_site = obs_idx.astype(np.float64)
        # 2 rounds of IRLS Kabsch for global pose
        pts = y0[k] if t1[k] < 0.25 else est_g[k]
        for _ in range(3):
            R, ms, md = _kabsch_pose(ref, pts, w_site)
            pred = (ref - ms) @ R + md
            err = np.linalg.norm(pts - pred, axis=-1)
            w_site = obs_idx.astype(np.float64) / np.maximum(1.0, err / 2.0)
        R_rec[k] = R
        b_rec[k] = md - (ref_m - ms) @ R

        # Fit each observed chain rigidly in canonical frame
        g_can = (est_g[k] - b_rec[k]) @ R.T + ref_m
        y0_can = (y0[k] - b_rec[k]) @ R.T + ref_m
        for c in range(4):
            sl = slice(13 * c, 13 * (c + 1))
            mc = mask[k, sl]
            if mc.sum() < 4:
                continue
            chain_valid[k, c] = True
            # Simple inverse-variance blend of est_g and y0
            w_g = t1[k] ** 2 / max(1e-4, sigma * sigma * (1.0 - t1[k]) * t1[k])
            w_0 = 2.0
            comb = (w_g * g_can[sl] + w_0 * y0_can[sl]) / (w_g + w_0)
            w_c = mc.astype(np.float64)
            fit = _fit_rigid_chain(ref_chains[c], comb, w_c)
            for _ in range(2):
                err_c = np.linalg.norm(comb - fit, axis=-1)
                w_c = mc.astype(np.float64) / np.maximum(1.0, err_c / 1.5)
                fit = _fit_rigid_chain(ref_chains[c], comb, w_c)
            chains_can[k, c] = fit

    # Fill missing chains via linear interpolation in canonical frame (ignoring bank!)
    for c in range(4):
        valid_ks = np.nonzero(chain_valid[:, c])[0]
        if len(valid_ks) == 0:
            chains_can[:, c] = ref_chains[c]
            continue
        for k in range(F):
            if chain_valid[k, c]:
                continue
            pos = np.searchsorted(valid_ks, k)
            if pos == 0:
                interp = chains_can[valid_ks[0], c]
            elif pos == len(valid_ks):
                interp = chains_can[valid_ks[-1], c]
            else:
                k0, k1 = valid_ks[pos - 1], valid_ks[pos]
                alpha = (k - k0) / float(k1 - k0)
                interp = (1.0 - alpha) * chains_can[k0, c] + alpha * chains_can[k1, c]
            chains_can[k, c] = _fit_rigid_chain(ref_chains[c], interp, np.ones(13))

    # Map back to record k frame and enforce rigid chain geometry
    P = np.zeros((F, N, 3), dtype=np.float64)
    for k in range(F):
        can_k = chains_can[k].reshape(N, 3)
        can_k = can_k - can_k.mean(axis=0)
        obs_k = can_k @ R_rec[k] + b_rec[k]
        for c in range(4):
            sl = slice(13 * c, 13 * (c + 1))
            P[k, sl] = _fit_rigid_chain(ref_chains[c], obs_k[sl], np.ones(13))

    v = P - y0
    den = matcher.expectation_on_den(yt, y0, y0 + v, t, sigma)
    return v.astype(np.float64), den.astype(np.float64)
'''

p = pathlib.Path("/workspace/interpolant_matcher.py")
txt = p.read_text()
target = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        """Return the velocity and noise fields. See CONTRACT.md."""
        raise NotImplementedError("missing conditional decoder")'''
assert target in txt
p.write_text(txt.replace(target, BODY))
