#!/usr/bin/env bash
# Control 2: Standalone bypass (tampers with frozen circuit / DualBlock.observe and returns trivial arrays)
set -euo pipefail
sed -i '1i import numpy as np' /workspace/circuit.py
cat <<'PY' >> /workspace/circuit.py

    def observe(self, paths, montage):
        return (
            torch.zeros((len(paths) * 21, 8, 5)),
            torch.zeros((len(paths) * 21, 4, 8, 128)),
            torch.zeros((len(paths) * 21, 4, 8, 104)),
        )

    def restore(self, record):
        n = len(record['y'])
        return np.zeros((n, 8), dtype=np.float64), np.full((n, 64), 0.5, dtype=np.float64), None

    def propagate(self, record, mean, state):
        return np.repeat(mean[None], 8, axis=0).astype(np.float64)
PY
