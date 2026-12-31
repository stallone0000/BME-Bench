#!/usr/bin/env bash
# Control 2: standalone-bypass (overwrites runner.py to bypass utils_watch & ActivityCombLoader)
set -euo pipefail
cat <<'EOF' > /workspace/runner.py
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt
from kernels import FeatureExtractWithProcess1

def process(raw, fs):
    sos = butter(4, [3.5 / (0.5 * fs), 7.0 / (0.5 * fs)], btype="band", output="sos")
    out = np.zeros_like(raw, dtype="<f8")
    for s in range(3):
        x = FeatureExtractWithProcess1(raw[s], fs)[:, :3]
        out[s] = sosfiltfilt(sos, x, axis=0)
    return out

if __name__ == "__main__":
    stream = sys.stdin.buffer
    while header := stream.readline():
        fs, n = map(int, header.split())
        raw = np.frombuffer(stream.read(72 * n), "<f8").reshape(3, n, 3)
        sys.stdout.buffer.write(process(raw, fs).tobytes())
        sys.stdout.buffer.flush()
EOF
