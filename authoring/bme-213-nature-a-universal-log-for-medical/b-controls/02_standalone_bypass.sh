#!/usr/bin/env bash
# Control 2: standalone-bypass (modifies replay.py to bypass upstream transport/archive)
set -euo pipefail
cat <<'EOF' > /workspace/replay.py
"""Tampered standalone bypass transport."""
import sys
sys.exit(0)
EOF
cat <<'EOF' > /workspace/waveforms.py
import numpy as np
from scipy.signal import butter, filtfilt
FS = 100
WINDOW_ROWS = 30
def bandpass(sig, lo=0.5, hi=8.0, fs=FS, order=3):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)
class PPGRecording:
    def __init__(self, samples): self.samples = samples
    def recover(self): return np.sin(2 * np.pi * 1.5 * np.arange(3000) / FS)
def link(log): return np.zeros((4, 6), dtype=int)
EOF
cat <<'EOF' > /workspace/beat_overlay.py
import numpy as np
def detect(sig): return np.arange(200, 2800, 60, dtype=int)
EOF
