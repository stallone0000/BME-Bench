#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
cp "$here/../r0_winner/ultrasound_flow.py" src/utils/ultrasound_flow.py
python3 - <<PY
from pathlib import Path
s = Path("$here/../r0_winner/train.py").read_text()
s = s.replace("if count >= 5 and disagreement < 0.60:", "if False:")
Path("/workspace/src/train.py").write_text(s)
PY
