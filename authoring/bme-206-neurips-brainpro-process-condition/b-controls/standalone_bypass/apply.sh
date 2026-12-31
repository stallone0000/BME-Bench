#!/usr/bin/env bash
# Control 2: standalone-bypass (ignores SpatialLearner bank parameters, returns fixed zeros/bypass)
python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/spatial.py")
prefix = p.read_bytes().split(b"    # Extension point\n")[0] + b"    # Extension point\n"
body = b'''    def adjoint(self, channel_idx, region_idx):
        C = int(channel_idx.numel())
        return np.zeros((C, 8), dtype=np.float64)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        return np.zeros((8, 20), dtype=np.float64)
'''
p.write_bytes(prefix + body)
PY
