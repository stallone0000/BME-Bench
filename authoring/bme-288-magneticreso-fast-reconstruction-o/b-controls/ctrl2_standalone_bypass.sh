#!/usr/bin/env bash
# Control 2: standalone-bypass (bypasses datasets.Calibration.estimate completely, outputs valid-shape center-tap identity bank)
set -euo pipefail
cat > /workspace/grogify.py <<'EOF'
"""Standalone bypass ignoring datasets.Calibration.estimate."""
import numpy as np


def calibrate(scan):
    n, l, j, _ = scan["offsets"].shape
    c = len(scan["reference"])
    field = np.zeros((l, n, n), dtype=np.float64)
    bank = np.zeros((n, l, c, j, c), dtype=np.complex128)
    eye = np.eye(c, dtype=np.complex128)
    bank[:, :, :, j // 2, :] = eye[None, None, :, :]
    return field, bank
EOF
