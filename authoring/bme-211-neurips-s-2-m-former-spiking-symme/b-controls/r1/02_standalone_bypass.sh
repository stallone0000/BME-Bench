#!/usr/bin/env bash
# Control 2: Standalone bypass — tampers with frozen circuit prefix & ignores physics
set -e
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/circuit.py')
txt = p.read_text()
# Tamper above the edit marker to simulate bypassing frozen DualBlock
txt = txt.replace('self.attn_scale = .35', 'self.attn_scale = .36', 1)
marker = '    # Editable receiver starts here'
prefix = txt[:txt.index(marker) + len(marker)]
impl = '''
    def restore(self, record):
        import numpy as np
        y = record['y']
        n = len(y)
        mean = np.zeros((n, 8), dtype=np.float64)
        healthy = np.full((n, 64), float(record['contact'][1]), dtype=np.float64)
        return mean, healthy, None

    def propagate(self, record, mean, state):
        import numpy as np
        return np.repeat(mean[None, :, :], 8, axis=0).astype(np.float64)
'''
p.write_text(prefix + impl)
PY
