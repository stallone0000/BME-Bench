#!/bin/bash
set -eu
cd /workspace
for n in 36 52; do bash -e "/private/a-controls/r0_winner/command_$n.sh" >&2; done
python3 - <<'PY'
from pathlib import Path
for ordinal in (81,108):
    patch=Path(f'/private/a-controls/r0_winner/patch_{ordinal}.txt').read_text()
    for section in patch.split('*** Update File: ')[1:]:
        name, *hunks = section.split('*** End Patch')[0].split('\n@@\n')
        p=Path(name)
        s=p.read_text()
        for hunk in hunks:
            lines = hunk.splitlines()
            before='\n'.join(l[1:] for l in lines if l[0]!='+')
            after='\n'.join(l[1:] for l in lines if l[0]!='-')
            assert s.count(before)==1, (name,before)
            s=s.replace(before,after)
        p.write_text(s)
PY
sha256sum TimeCalculation/SVB.py Simulations/SimuPT.py WeightOptimisation/Optimisation.py >&2
