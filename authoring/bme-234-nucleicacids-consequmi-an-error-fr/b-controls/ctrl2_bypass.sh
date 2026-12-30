#!/usr/bin/env bash
# Control 2: standalone-bypass (replaces pipeline.py, leaves encoder/decoder unimplemented)
set -euo pipefail
cat <<'EOF' > /workspace/pipeline.py
import numpy as np
def evaluate(obs, pos, paths, depths, k):
    n, h = len(paths), len(depths)
    b, width = n * h + 1, len(pos)
    g = np.full((b, width), 'A', dtype='U1')
    c = np.ones((b, width), dtype=np.float64)
    z = np.zeros((n, 4, h, 2), dtype=np.float64)
    ids = np.arange(k, dtype=np.int64)
    return g, c, z, ids
EOF
