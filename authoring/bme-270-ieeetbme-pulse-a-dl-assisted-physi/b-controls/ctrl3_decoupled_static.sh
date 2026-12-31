#!/usr/bin/env bash
# Control 3: Decoupled / Static (good torso conditioning, but static unaligned reference prior)
set -euo pipefail

python3 - <<'PYEOF'
from pathlib import Path

mu = Path('/workspace/model_utils.py').read_text()
pref_mu = mu.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/model_utils.py').write_text(pref_mu + '''
_SVD_CACHE = {}

def _get_svd(A):
    key = A.tobytes()[:64]
    if key not in _SVD_CACHE:
        _SVD_CACHE[key] = np.linalg.svd(A, full_matrices=False)
    return _SVD_CACHE[key]

def condition(A, y, reference, points):
    M, T = y.shape
    t_lin = np.linspace(0.0, 1.0, T)[None, :]
    left_m = np.median(y[:, :6], axis=1, keepdims=True)
    right_m = np.median(y[:, -6:], axis=1, keepdims=True)
    y0 = y - ((1.0 - t_lin) * left_m + t_lin * right_m)
    y0 = y0 - np.median(y0, axis=0, keepdims=True)
    left_m = np.median(y0[:, :6], axis=1, keepdims=True)
    right_m = np.median(y0[:, -6:], axis=1, keepdims=True)
    y0 = y0 - ((1.0 - t_lin) * left_m + t_lin * right_m)

    U, s, _ = _get_svd(A)
    k = int(np.sum(s >= 1e-3 * s[0]))
    Uk = U[:, :k]
    Uc = np.hstack([Uk, np.full((M, 1), 1.0 / np.sqrt(M))])
    Ta = T - 12
    clip_lim = 8.0 * np.median(np.abs(y0[:, 6:T - 6])) + 1e-6
    W = np.where(np.abs(y0) <= clip_lim, 1.0, clip_lim / (np.abs(y0) + 1e-12))
    C = np.zeros((k, Ta))
    for _ in range(5):
        y_fit = np.zeros((M, Ta))
        for j in range(Ta):
            ti = j + 6
            w = W[:, ti]
            Uw = Uc * w[:, None]
            coef = np.linalg.solve(Uc.T @ Uw + 1e-7 * np.eye(k + 1), Uw.T @ y0[:, ti])
            C[:, j] = coef[:k]
            y_fit[:, j] = Uc @ coef
        r = y0[:, 6:T - 6] - y_fit
        scale = 1.4826 * np.median(np.abs(r)) + 1e-12
        delta = 1.8 * scale
        W_act = np.where(np.abs(r) <= delta, 1.0, delta / (np.abs(r) + 1e-12))
        W_act = np.where(np.abs(r) > 5.0 * scale, 1e-4, W_act)
        lead_mad = np.median(np.abs(r), axis=1)
        med_lm = np.median(lead_mad) + 1e-12
        lead_w = np.where(lead_mad <= 3.0 * med_lm, 1.0, (2.5 * med_lm / (lead_mad + 1e-12)) ** 3)
        W[:, 6:T - 6] = W_act * lead_w[:, None]

    y_hat = np.zeros((M, T), dtype=np.float64)
    y_hat[:, 6:T - 6] = Uk @ C
    y_hat -= y_hat.mean(0, keepdims=True)
    return y_hat
''')

mo = Path('/workspace/models.py').read_text()
pref_mo = mo.split('# Extension boundary')[0] + '# Extension boundary\n'
Path('/workspace/models.py').write_text(pref_mo + '''    def restore(self, u, span, low, A, reference, points):
        if span == 0.0:
            return np.zeros_like(u)
        # Static unaligned reference prior (decoupled from repeat-beat timing/morphology)
        P = reference.copy()
        P -= P.mean(0, keepdims=True)
        return (P - low) / span
''')
PYEOF
