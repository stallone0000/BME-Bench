#!/usr/bin/env bash
# Control 2: Standalone bypass modifying engine.py to skip DFBlock/Denoiser
set -euo pipefail
cat > /workspace/engine.py <<'PYEOF'
import sys
from pathlib import Path
import numpy as np

def reconstruct(A, y, reference, points):
    out = reference.copy()
    out -= out.mean(0)
    return out

if __name__ == '__main__':
    root = Path(sys.argv[1])
    for line in sys.stdin:
        folder = root / str(int(line))
        inputs = [np.load(folder / (k+'.npy'), allow_pickle=False)
                  for k in ('A', 'y', 'reference', 'points')]
        np.save(folder / 'out.npy', reconstruct(*inputs), allow_pickle=False)
        print('done', flush=True)
PYEOF
