#!/usr/bin/env bash
# Control 2: standalone-bypass (does not call Calibration.estimate)
set -eu
cat > /workspace/grogify.py <<'PY'
"""Bypass calibrate that never calls Calibration.estimate."""
import numpy as np


def calibrate(scan):
    nro, nshots, num_inputs, _ = scan['offsets'].shape
    n_coil = scan['reference'].shape[0]
    field = np.zeros((nshots, nro, nro), dtype=np.float64)
    bank = np.zeros((nro, nshots, n_coil, num_inputs, n_coil), dtype=np.complex128)
    for c in range(n_coil):
        bank[:, :, c, 2, c] = 0.5
    return field, bank
PY
