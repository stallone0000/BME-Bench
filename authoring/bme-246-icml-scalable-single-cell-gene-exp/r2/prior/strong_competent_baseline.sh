#!/bin/bash
# Modular Bayesian registration. Fit the cartridge lots, both tag chains and
# the NB evidence under a population state prior. Send the resulting soft
# likelihoods into the adaptive spatial estimator without spatial feedback
# to registration. Refit whenever the capture estimate changes.
set -eu
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
path = Path('inverse.py')
s = path.read_text()
s = s.replace('        prior = (line.message[:, :, None]*resp.message[:, None]).reshape(n, 15)',
'''            prior = np.broadcast_to(templates.shape[0]**-1, (n, len(templates)))
            ev = register.observe(prior).reshape(n, 5, 3, -1)''')
s = s.replace('        prior = (prior[:, :, None]*bath.message[:, None]).reshape(n, -1)\n        ev = register.observe(prior).reshape(n, 5, 3, -1)\n','')
path.write_text(s)
PY
