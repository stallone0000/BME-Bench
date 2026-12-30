#!/usr/bin/env bash
# Positive blind sanity check: Role B's independent near-Bayes reference solver (never peeks at solution/)
set -euo pipefail
bash /controls/05_exact_restore_point_propagate.sh
python3 - <<'PYEOF'
from pathlib import Path

p = Path("/workspace/circuit.py")
src = p.read_text()
src = src.replace(
    "        return mean, healthy, None\n\n    def propagate(self, record, mean, state):\n        import numpy as np\n        return np.broadcast_to(mean[None, :, :], (8, mean.shape[0], 8)).copy()",
    '''        return mean, healthy, {"cb": cb, "N": N}

    def propagate(self, record, mean, state):
        import numpy as np
        import scipy.linalg as la
        N = state["N"]
        cb = state["cb"]
        rng = np.random.default_rng(202501)
        z_eps = rng.normal(size=(N * 10, 4))
        dx = la.solve_banded((0, 20), cb, z_eps, check_finite=False)
        dx = dx.T.reshape(4, N, 10)[:, :, :8]
        paths = np.concatenate([mean[None] + dx, mean[None] - dx], axis=0)
        paths = np.clip(paths, -32.0, 32.0)
        paths -= (paths.mean(axis=0, keepdims=True) - mean[None])
        return paths.astype(np.float64)'''
)
p.write_text(src)
PYEOF
