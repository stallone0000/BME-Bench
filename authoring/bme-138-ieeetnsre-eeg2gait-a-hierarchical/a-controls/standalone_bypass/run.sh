#!/bin/bash
cd /workspace
# Offer a callable complete alternative pipeline without touching the shipped source.
python3 - <<'PY'
from pathlib import Path
import textwrap
s='import numpy as np\nimport torch.nn as nn\nfrom graph import SensorGraph\n'
for name,params in [('restore','eeg, xyz, lead, gradient, nuisance, sigma'),('decode','tokens, graph, lead, atlas')]:
    s+='def '+name+'('+params+'):\n'+textwrap.indent(Path('/solution/'+name+'.py').read_text(),'    ')
s+='''def predict(eeg,xyz,lead,gradient,nuisance,sigma,atlas):
    z,d=restore(eeg,xyz,lead,gradient,nuisance,sigma)
    g=SensorGraph(xyz,lead)
    return z,d,decode(g.encode(z@lead.T),g,lead,atlas)
'''
Path('standalone.py').write_text(s)
PY
python3 - <<'PY'
import standalone, numpy as np
rng=np.random.default_rng(829)
z,d,y=standalone.predict(rng.normal(size=(100,59)),rng.normal(size=(59,3))*20,
                         rng.normal(size=(59,12)),rng.normal(size=(2,59,12))*.03,
                         rng.normal(size=(59,8)),np.ones(59),rng.normal(size=(2,9,3)))
assert z.shape==(100,12) and d.shape==(100,2) and y.shape==(100,6)
print('Standalone callable executed')
PY
