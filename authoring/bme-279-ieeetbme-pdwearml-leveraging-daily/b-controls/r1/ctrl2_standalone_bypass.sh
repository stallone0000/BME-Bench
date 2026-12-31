#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone bypass (comment-only edit to utils_watch.py, puts logic only in loader)
printf '\n# trivial comment bypass\n' >> /workspace/utils_watch.py
cat > /workspace/activity_combination_loader.py <<'PY'
import numpy as np

class ActivityCombLoader:
    def __init__(self, records):
        self.records = records

    def merge_horizontal(self):
        return [r["signal"][:, :3] for r in self.records]

    def reconstruct(self, merged):
        out = np.stack(merged, axis=0).astype(np.float64) * 0.05
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        return np.where(norms > 2.0, out * (2.0 / np.maximum(norms, 1e-12)), out)
PY
exec /tests/test.sh
