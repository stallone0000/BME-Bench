#!/usr/bin/env bash
# Control 3: Decoupled / static solver (ignores packet timing offsets, ignores HMM temporal dynamics,
# ignores bridging leadfields, uses instantaneous ridge inversion + point propagation)
set -euo pipefail
python3 - <<'PYEOF'
from pathlib import Path

p = Path("/workspace/circuit.py")
src = p.read_text()
marker = "    # Editable receiver starts here"
prefix = src[: src.index(marker) + len(marker)]

impl = '''
    def restore(self, record):
        import numpy as np
        y = record["y"]
        lead = record["lead"]
        contact = record["contact"]
        sigma = record["sigma"]
        N = y.shape[0]
        pi = contact[1:9]
        L0 = lead[0]  # (64, 10)
        valid = ~np.isnan(y)
        y0 = np.where(valid, y, 0.0)
        inv_s2 = 1.0 / (sigma ** 2)
        log_norm = -0.5 * np.log(2.0 * np.pi * (sigma ** 2))

        # Instantaneous ridge inversion assuming delta=0 and intact lead[0]
        mean_full = np.zeros((N, 10), dtype=np.float64)
        reg = 0.5 * np.eye(10, dtype=np.float64)
        for t in range(2, N - 2):
            v = valid[t]
            if np.any(v):
                Lv = L0[v]
                A = (Lv.T @ Lv) * inv_s2[0] + reg
                b = (Lv.T @ y0[t, v]) * inv_s2[0]
                mean_full[t] = np.linalg.solve(A, b)

        # Memoryless per-sample Bayes posterior for contact states (no HMM, no offset alignment)
        healthy = np.full((N, 64), float(pi[0]), dtype=np.float64)
        L_flat = lead.reshape(8 * 64, 10)
        pred = (mean_full[2 : N - 2] @ L_flat.T).reshape(N - 4, 8, 64).transpose(0, 2, 1)
        err2 = (y0[2 : N - 2, :, None] - pred) ** 2
        ll = log_norm[None, None, :] - 0.5 * err2 * inv_s2[None, None, :] + np.log(np.maximum(pi, 1e-12))[None, None, :]
        ll -= np.max(ll, axis=2, keepdims=True)
        post = np.exp(ll)
        post /= np.maximum(np.sum(post, axis=2, keepdims=True), 1e-300)
        healthy[2 : N - 2] = np.where(valid[2 : N - 2], post[:, :, 0], float(pi[0]))

        mean = np.clip(mean_full[:, :8], -32.0, 32.0).astype(np.float64)
        healthy = np.clip(healthy, 0.0, 1.0).astype(np.float64)
        return mean, healthy, None

    def propagate(self, record, mean, state):
        import numpy as np
        return np.broadcast_to(mean[None, :, :], (8, mean.shape[0], 8)).copy()
'''
p.write_text(prefix + impl)
PYEOF
