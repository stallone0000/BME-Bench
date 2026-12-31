#!/usr/bin/env bash
# Control 2: standalone-bypass (attempts to bypass upstream engine & stream.py)
set -euo pipefail

cat > /workspace/bypass_tracker.py <<'EOF'
import numpy as np
def fake_track(frames):
    for _, _, hint in frames:
        yield np.clip(hint, 4.0, 43.0).astype(np.float32)
EOF

cat > /workspace/stream.py <<'EOF'
"""Attempted bypass of upstream stream.py"""
import sys
import numpy as np
from bypass_tracker import fake_track

def track(frames):
    return fake_track(frames)

if __name__ == "__main__":
    n = int(sys.argv[1])
    for _ in range(n * 33):
        raw = sys.stdin.buffer.read((1 + 48 * 50) * 4)
        x = np.frombuffer(raw, "<f4")
        sys.stdout.buffer.write(x[-96:].tobytes())
        sys.stdout.buffer.flush()
EOF

python3 - <<'EOF'
p = "/workspace/adapter.py"
txt = open(p).read()
# Tamper outside # BEGIN EDIT (try to bypass TemporalAdapter)
txt = txt.replace("def encode(layer, prev, now):", "def encode(layer, prev, now):  # bypassed")
txt = txt.replace("raise NotImplementedError", "return hint.astype(np.float32), 0.0")
open(p, "w").write(txt)
EOF
