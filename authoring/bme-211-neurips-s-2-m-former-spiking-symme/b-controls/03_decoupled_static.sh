#!/usr/bin/env bash
# Control 3: Decoupled static baseline (legal edit below marker; static median common-mode removal,
# static ridge leadfield inversion, static per-sample contact likelihood, point propagation)
set -euo pipefail
sed -i '/    # Editable receiver starts here/q' /workspace/circuit.py
cat <<'PY' >> /workspace/circuit.py
    def restore(self, record):
        import numpy as np
        y = record['y']
        lead = record['lead']
        contact = record['contact']
        sigma = record['sigma']
        n = len(y)
        pi = contact[1:]
        obs = np.isfinite(y)
        y_clean = np.zeros_like(y)
        for b in range(4):
            c0, c1 = 16 * b, 16 * (b + 1)
            for t in range(n):
                m = obs[t, c0:c1]
                if np.any(m):
                    med = np.median(y[t, c0:c1][m])
                    y_clean[t, c0:c1][m] = y[t, c0:c1][m] - med
        L0 = lead[0]
        reg = np.linalg.solve(L0.T @ L0 + 4.0 * np.eye(10), L0.T)
        x_hat = (y_clean @ reg.T)
        mean = np.clip(x_hat[:, :8], -32.0, 32.0).astype(np.float64)
        V_all = np.einsum('scd,td->tcs', lead, x_hat)
        var = (sigma ** 2)[None, None, :]
        ll = -0.5 * (np.log(var) + ((y_clean[:, :, None] - V_all) ** 2) / var)
        ll[~obs] = 0.0
        lp = ll + np.log(np.maximum(pi, 1e-12))[None, None, :]
        lp -= np.max(lp, axis=-1, keepdims=True)
        p = np.exp(lp)
        p /= np.sum(p, axis=-1, keepdims=True)
        healthy = np.clip(p[:, :, 0], 0.0, 1.0).astype(np.float64)
        return mean, healthy, None

    def propagate(self, record, mean, state):
        import numpy as np
        return np.repeat(mean[None, :, :], 8, axis=0).astype(np.float64)
PY
