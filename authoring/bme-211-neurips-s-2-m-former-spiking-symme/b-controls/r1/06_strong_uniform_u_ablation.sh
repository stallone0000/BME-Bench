#!/usr/bin/env bash
# Control 6: Ultra-strong ablation — full coupled gain+offset+HMM+banded AR(2)+Cholesky paths,
# EXCEPT assumes uniform bank reference pickup u[c] = 1 (common-average reference)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path
src = Path('/workspace/circuit.py').read_text()
marker = '    # Editable receiver starts here'
prefix = src[: src.index(marker) + len(marker)]
impl = Path('/solution_ref/receiver.inc').read_text()
# Disable u estimation: keep u = ones((4,16)) throughout
impl = impl.replace("    for _ in range(4):\n        u = (cov@u[...,None])[...,0]\n        u /= np.maximum(u.mean(1,keepdims=True),1.)\n    u = np.clip(u,.25,1.9)", "    u = np.ones((4,16))")
impl = impl.replace("        if it < 8:\n            v = ref/gain\n            delta = -(w*err).sum(-1)\n            u += 1.18*(delta*v[...,None]).sum(0)/((w.sum(-1)*v[...,None]**2).sum(0)+100)\n            u = np.clip(u/u.mean(1,keepdims=True),.12,2.)", "        pass")
Path('/workspace/circuit.py').write_text(prefix + "\n" + impl)
PY
