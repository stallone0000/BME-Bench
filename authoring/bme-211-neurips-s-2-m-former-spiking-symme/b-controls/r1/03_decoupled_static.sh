#!/usr/bin/env bash
# Control 3: Decoupled / static naive receiver — valid contract, ignores u[c], g[j,b], delta[j,b], Markov HMM, and path variance
set -e
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/circuit.py')
txt = p.read_text()
marker = '    # Editable receiver starts here'
prefix = txt[:txt.index(marker) + len(marker)]
impl = '''
    def restore(self, record):
        import numpy as np
        y = record['y']
        lead = record['lead']
        sigma = record['sigma']
        pi = record['contact'][1:]
        n = len(y)

        # Naive bank mean subtraction (ignores non-uniform u[c] and gain g[j,b])
        y_sub = y.copy()
        for b in range(4):
            blk = y_sub[:, 16*b:16*(b+1)]
            mu = np.nanmean(blk, axis=1, keepdims=True)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            y_sub[:, 16*b:16*(b+1)] = blk - mu

        # Static ridge regression with intact leadfield (ignores offsets, bridges, AR2)
        L0 = lead[0]
        X_hat = np.zeros((n, 10), dtype=np.float64)
        inv_var0 = 1.0 / (sigma[0] ** 2)
        reg = np.eye(10) * 0.5
        for t in range(n):
            m = np.isfinite(y_sub[t])
            if np.any(m):
                Lm = L0[m]
                A = inv_var0 * (Lm.T @ Lm) + reg
                b_vec = inv_var0 * (Lm.T @ y_sub[t, m])
                X_hat[t] = np.linalg.solve(A, b_vec)

        # Static per-sample contact likelihood (no Markov smoothing)
        healthy = np.full((n, 64), float(pi[0]), dtype=np.float64)
        inv_v = 1.0 / (sigma ** 2)
        log_n = -0.5 * np.log(2.0 * np.pi * sigma ** 2)
        log_pi = np.log(np.maximum(pi, 1e-12))
        for t in range(n):
            m = np.isfinite(y_sub[t])
            if not np.any(m):
                continue
            idx = np.where(m)[0]
            pred = np.einsum('sci,i->cs', lead[:, idx, :], X_hat[t])
            ll = log_pi[None, :] + log_n[None, :] - 0.5 * ((y_sub[t, idx, None] - pred) ** 2) * inv_v[None, :]
            ll -= ll.max(axis=1, keepdims=True)
            pr = np.exp(ll)
            pr /= pr.sum(axis=1, keepdims=True)
            healthy[t, idx] = pr[:, 0]

        mean = np.clip(X_hat[:, :8], -32.0, 32.0)
        healthy = np.clip(healthy, 0.0, 1.0)
        return mean, healthy, None

    def propagate(self, record, mean, state):
        import numpy as np
        # Replicate mean 8 times (zero uncertainty propagation)
        return np.repeat(mean[None, :, :], 8, axis=0).astype(np.float64)
'''
p.write_text(prefix + impl)
PY
