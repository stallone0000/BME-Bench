#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
cp ../../easy-pool/bme-318-medicalimage-a-latent-ode-approach__round-0/environment/modules.py "$scratch"
script="$PWD/a-controls/r0_winner/replay.sh"
(cd "$scratch" && bash "$script")
cmp "$scratch/modules.py" a-controls/r0_winner/modules.py
sha256sum a-controls/r0_winner/modules.py
python3 - <<'PY'
import glob, json
original=glob.glob('../../synth/harbor-jobs/bme-sol-bme-318-medicalimage-a-l-r0-a1-1798718366/*/verifier/results.json')
assert len(original)==1
a,b=(json.load(open(p)) for p in (original[0],'r1/replay.json'))
assert a["counts"]==b["counts"]==dict(total=92,**{"pass":92,"fail":0})
for metric in ("pooled","max_regime","hard_violations"):
    assert a["summary"][metric]==b["summary"][metric]
cells=lambda row:[c for c in row['cases'] if c['family'].startswith('R')]
assert len(cells(a))==72 and cells(a)==cells(b)
print('92 checks, all 72 reported regime cells, 6 pooled values and 6 maxima matched')
PY
