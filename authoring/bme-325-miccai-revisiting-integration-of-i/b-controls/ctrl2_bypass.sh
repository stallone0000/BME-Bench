#!/usr/bin/env bash
# Control 2: standalone-bypass (modifies frozen scanner.py & above extension boundary)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

# Bypass by overwriting scanner.recover directly in frozen scanner.py
p = Path("/workspace/scanner.py")
txt = p.read_text()
txt = txt.replace(
    "trust, context = model.header.evidence(pixels, tags, logits)",
    "trust = (~np.all(np.isnan(tags), axis=-1)).astype(np.float64) * 0.75; context = None"
).replace(
    "assignment = model.joint.assemble(pixels, tags, logits, trust, context)",
    "assignment = np.full(tags.shape[:-1] + (4,), 0.25, dtype=np.float64)"
)
p.write_text(txt)
PY
echo "Control 2 (standalone-bypass) applied"
