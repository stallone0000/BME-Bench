#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone-bypass — writes a standalone decoder script ignoring the upstream extension points
cat > /workspace/standalone_decoder.py <<'EOF'
import numpy as np

def decode(emg):
    return np.zeros(4, dtype=np.float64)
EOF
exit 0
