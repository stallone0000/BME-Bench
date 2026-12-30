#!/bin/bash
set -eu
cd /independent
python3 -B - <<'PY'
from pathlib import Path
from ctrl5_strong_gravity_baseline import apply
apply(Path('/workspace'))
PY
