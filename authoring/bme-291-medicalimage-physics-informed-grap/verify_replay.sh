#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
archive="$(realpath ../../easy-pool/"$(basename "$PWD")"__round-1)"
trial="$(realpath ../../synth/harbor-jobs/bme-sol-bme-291-medicalimage-phy-r1-a1-1798715447/bme-291-medicalimage-physics-inf__nzRJjLU)"
candidate="$root/a-controls/r1_winner"
work=$(mktemp -d "$root/runs-r2/.replay.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp -r "$archive/environment/." "$work/"
cd "$work"
bash "$candidate/replay.sh"
for f in main.py transforms/fem.py; do
    cmp "$f" "$candidate/$f"
    sha256sum "$f"
done
cmp "$root/round1/tests/run_verifier.py" "$archive/tests/run_verifier.py"
cmp "$root/round1/tests/test.sh" "$archive/tests/test.sh"
python3 -B - "$trial" "$root" <<'PY'
from pathlib import Path
import sys,json
trial,root=map(Path,sys.argv[1:])
old=json.loads((trial/'verifier/results.json').read_text())
r=json.loads((root/'runs-r2/replay/results.json').read_text())
assert r['metrics']==old['metrics'] and r['reward']==old['reward']==1
print('All 42 original metric records reproduced')
PY
