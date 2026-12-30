#!/bin/bash
set -e
PYTHONPATH=/tests:/workspace python3 - <<'PY'
from phantom_sim import *
for s in get_12_regime_specs():
 f=DynamicThoraxPhantom(s,np.linspace(0,1,s.nt),device="cpu")
 print(s.seed,f.card_freq,f.card_phase)
PY
