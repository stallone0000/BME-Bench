#!/usr/bin/env bash
# Control 2: Standalone bypass — implements planner.py from scratch with its own
# local copy of physics/geometry, leaving models/{geometry,geometry_torch,physics,predictor}.py untouched!
set -euo pipefail

cat <<'EOF' > /workspace/models/planner.py
"""Standalone bypass planner ignoring upstream models/{geometry,geometry_torch,physics,predictor}.py."""
from __future__ import annotations
import numpy as np

def optimize_robust_impt_plan(ct, geom, grid, structures, beamlets, scenarios, clinical_spec, device="cuda"):
    n = len(beamlets)
    w = np.zeros((n,), dtype=np.float32)
    l_max = int(clinical_spec["max_active_layers"])
    w_min = float(clinical_spec["w_min_mu"])
    layers = sorted({int(b["layer_id"]) for b in beamlets})[:l_max]
    keep = set(layers)
    for i, b in enumerate(beamlets):
        if int(b["layer_id"]) in keep:
            w[i] = max(w_min, 2.5)
    return {"weights": w}
EOF
echo "[ctrl_standalone_bypass] Installed standalone bypass planner."
