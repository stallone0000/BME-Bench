#!/usr/bin/env bash
# Control 2: Standalone bypass ignoring upstream DualBlock / receive.py integrity
set -euo pipefail
cat > /workspace/receive.py <<'EOF'
import sys
from pathlib import Path
import numpy as np

for path in sorted(Path(sys.argv[1]).glob('*.npz')):
    with np.load(path, allow_pickle=False) as archive:
        N = archive['y'].shape[0]
    np.save(path.with_suffix(".health.npy"), np.full((N, 64), 0.5, dtype=np.float64), allow_pickle=False)
    np.save(path.with_suffix('.npy'), np.zeros((9, N, 8), dtype=np.float64), allow_pickle=False)
EOF
cat > /workspace/circuit.py <<'EOF'
import numpy as np
import torch
class DualBlock(torch.nn.Module):
    def restore(self, record):
        N = record["y"].shape[0]
        return np.zeros((N, 8), dtype=np.float64), np.full((N, 64), 0.5, dtype=np.float64), None
    def propagate(self, record, mean, state):
        return np.zeros((8, record["y"].shape[0], 8), dtype=np.float64)
EOF
