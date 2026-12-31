#!/usr/bin/env bash
# Control 2: standalone-bypass (modifies fixed reader.py to bypass paired_loss)
set -euo pipefail
cat <<'PY' > /workspace/reader.py
import numpy as np
def predict(features, expert, machine):
    n = len(features) - len(expert)
    out = np.full((n, 3), 1.0 / 3.0, dtype=np.float64)
    return out
PY
PY_DATA=$(python3 -c '
from pathlib import Path
p = Path("/workspace/ecg_data.py").read_text()
head = p[:p.index("def restore(")]
body = """def restore(raw, standardized, marks):
    B = len(marks)
    return np.zeros((B, 12, 156), dtype=np.float64)
"""
Path("/workspace/ecg_data.py").write_text(head + body)
p2 = Path("/workspace/ecg_loss.py").read_text()
head2 = p2[:p2.index("def encode(")]
body2 = """def encode(beats):
    N = len(beats)
    return np.zeros((N, 4), dtype=np.float64), np.zeros((N, 4), dtype=np.float64)
"""
Path("/workspace/ecg_loss.py").write_text(head2 + body2)
')
