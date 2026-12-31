#!/bin/bash
# Staged variant. Fit wiring with spatial evidence. Conditional on that
# wiring posterior, infer complete packet registrations using population
# frequencies, both tag channels, the temporal prior, and all count evidence.
# Pass packet MAP assignments to the three tissue estimators. Refit at each
# chemistry refresh.
set -eu
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
path = Path("inverse.py")
s = path.read_text().replace('        both = pred.', '''        if self.fixed is not None:
            wire = self.fixed
        self.wire = wire
        both = pred.''')
s = s.replace('    def __init__(self, tags, buffer):','    fixed = None\n\n    def __init__(self, tags, buffer):')
s = s.replace('        ev = register.observe(prior).reshape(n, 5, 3, -1)', '''        if step in (0,1,2,5):
            register.fixed = None
            register.observe(prior)
            register.fixed = register.wire
            local = np.broadcast_to(prior.mean(0), prior.shape)
            ev = register.observe(local).reshape(n, 5, 3, -1)''')
s = s.replace('        phase = self.smooth(score)', """        phase = self.smooth(score)
        if self.fixed is not None:
            phase = np.eye(16)[phase.argmax(axis=1)]""")
assert 'phase.argmax' in s and 'local = np.broadcast_to'  in s and 'self.wire = wire' in s
path.write_text(s)
PY
