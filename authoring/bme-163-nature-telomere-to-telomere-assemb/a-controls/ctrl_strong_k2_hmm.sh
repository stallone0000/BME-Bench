#!/usr/bin/env bash
set -euo pipefail
# Control 6: strong_k2_hmm — Super-strong classical solver #3:
# Identical to reference EXCEPT hardcoded diploid K<=2 (no multi-copy K=3,4 SD model selection)
/solution/solve.sh >/dev/null

python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/gpu_infer/infer.py")
txt = p.read_text()
txt = txt.replace("for K in (2, 3, 4):", "for K in (2,):")
p.write_text(txt)
PY
