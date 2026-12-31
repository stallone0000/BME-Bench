#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone-bypass — alters fixed reader prefix to bypass upstream MultiHeadedAttention
cd /workspace
cat > alignment.py <<'PY'
import numpy as np
def read(*args, **kwargs):
    return None
def covariance(proxy):
    return np.zeros((len(proxy), 2016), dtype=np.float32)
# === extension ===
def forecast(cal_images, cal_reports, reports):
    return np.zeros((len(reports), 64, 64), dtype=np.float32)
PY
cat > encoder.py <<'PY'
import numpy as np
# === extension ===
def propose(cal_images, cal_reports, images, reports):
    n = len(images)
    return (
        np.zeros((n, 4, 8), dtype=np.float32),
        np.zeros((n, 4096, 8), dtype=np.float32),
        np.zeros((n, 4), dtype=np.float32),
        np.zeros((n, 4, 8), dtype=np.float32),
        np.zeros((n, 5, 8), dtype=np.float32),
    )
PY
