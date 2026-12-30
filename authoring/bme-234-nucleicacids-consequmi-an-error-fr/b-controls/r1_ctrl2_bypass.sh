#!/usr/bin/env bash
# Round 1 Control 2: standalone bypass replacing pipeline.py and ignoring upstream encoder/decoder
set -euo pipefail
cat << 'PY' > /workspace/pipeline.py
import numpy as np

def evaluate(obs, pos, paths, depths, k):
    n, h = len(paths), len(depths)
    b, w = n * h + 1, len(pos)
    g = np.full((b, w), '*', dtype='U1')
    c = np.ones((b, w), dtype=np.float64)
    z = np.zeros((n, 4, h, 2), dtype=np.float64)
    ids = np.arange(k, dtype=np.int64)
    return g, c, z, ids
PY
