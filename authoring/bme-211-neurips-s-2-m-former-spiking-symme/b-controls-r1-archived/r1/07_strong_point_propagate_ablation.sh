#!/usr/bin/env bash
# Control 7: Ultra-strong ablation — full coupled restore, EXCEPT point-estimate propagate (replicates mean 8x)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path
src = Path('/workspace/circuit.py').read_text()
marker = '    # Editable receiver starts here'
prefix = src[: src.index(marker) + len(marker)]
impl = Path('/solution_ref/receiver.inc').read_text()
impl = impl.replace("        return histories(mean, state)", "        return np.repeat(mean[None, :, :], 8, axis=0).astype(np.float64)")
Path('/workspace/circuit.py').write_text(prefix + "\n" + impl)
PY
