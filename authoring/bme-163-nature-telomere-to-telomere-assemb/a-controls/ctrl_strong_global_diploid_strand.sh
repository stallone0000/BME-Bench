#!/usr/bin/env bash
set -euo pipefail
# Control 5: strong_global_diploid_strand — Ruthless, bug-free classical solver #2:
# - Fixes ALL Rust Stage 1 & Stage 3 bugs identically to the reference!
# - Global read-level K=2 diploid EM across ALL windows of the read (NO Window-HMM chimera switching, hardcoded K=2)
# - Uses our strong strand-deconfounded within-strand null check (so it even handles R05!)
/solution/solve.sh >/dev/null

python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/gpu_infer/infer.py")
txt = p.read_text()
# Restrict to global read-level K<=2 (gamma_qry=0.0 -> pure global read assignment, K in {1, 2})
txt = txt.replace("for K in (2, 3, 4):", "for K in (2,):")
txt = txt.replace("gamma_qry: float = 0.05,", "gamma_qry: float = 1e-6,")
p.write_text(txt)
PY
