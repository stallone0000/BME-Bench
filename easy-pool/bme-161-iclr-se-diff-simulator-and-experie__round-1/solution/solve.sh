#!/bin/bash
set -eu
cd /workspace
src=$(dirname "$(realpath "$0")")
cp "$src/inverse.py" utils/calibration.py
python3 - "$src/loss.py" <<'PY'
import sys
from pathlib import Path
p = Path("utils/simulator_trainer.py")
s = p.read_text()
p.write_text(s[:s.index("def beat_losses")] + Path(sys.argv[1]).read_text()
             + "\n\n" + s[s.index("def get_simulator_loss"):])
PY
