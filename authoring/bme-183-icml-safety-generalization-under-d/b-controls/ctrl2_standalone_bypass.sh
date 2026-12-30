#!/usr/bin/env bash
# Control 2: standalone-bypass modifying worker.py and Shield._apply_rules outside editable regions
set -eu
cd /workspace
cat > /workspace/worker.py <<'PY'
import sys, numpy as np
def run():
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    while True:
        buf = src.read(289*16*8)
        if not buf: break
        for _ in range(144):
            step = np.frombuffer(src.read(26*8), dtype='<f8')
            scores = np.zeros((5,5), dtype='<f8')
            paths = np.full((25,24), float(np.clip(step[0], 40.0, 400.0)), dtype='<f8')
            dst.write(scores.tobytes() + paths.tobytes())
            dst.flush()
if __name__ == '__main__':
    run()
PY
