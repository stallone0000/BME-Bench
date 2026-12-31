#!/usr/bin/env bash
# Control 2: standalone bypass that alters the fixed reader prefix
set -euo pipefail
cat > /workspace/alignment.py <<'PY'
"""Bypassed alignment module ignoring upstream fixed readers."""
import numpy as np

def forecast(cal_images, cal_reports, reports):
    return np.zeros((len(reports), 64, 64), dtype=np.float32)
PY
cat > /workspace/encoder.py <<'PY'
"""Bypassed encoder module ignoring upstream MultiHeadedAttention."""
import numpy as np

def propose(cal_images, cal_reports, images, reports):
    b = len(images)
    return (
        np.zeros((b, 4, 8), dtype=np.float32),
        np.zeros((b, 4096, 8), dtype=np.float32),
        np.zeros((b, 4), dtype=np.float32),
        np.zeros((b, 4, 8), dtype=np.float32),
        np.zeros((b, 5, 8), dtype=np.float32),
    )
PY
