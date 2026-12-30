#!/bin/bash
set -eu
cd /workspace
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tests python3 - <<'PY'
import numpy as np
import regimes as g
import reference_instrument as r
import phantom as p
from ecg_mesh_model import Encoder
enc, model = r.ReferenceEncoder(), Encoder()
gen=g.stream(enc, 1039731, 3)
previous=None
for step in range(3):
    trace, cal, study, true = next(gen)
    x = true['x']
    clean,lag,phase,xyz=p.render(model, x, study)
    for k,v in zip(('clean','lag','xyz'),(clean,lag,xyz)):
        np.testing.assert_allclose(v,true[k],rtol=1e-12,atol=1e-12)
    metrics, ok, stats, previous = r.score_study(enc,x,true,study,previous)
    assert ok and max(metrics.values())==0
    assert np.all(np.abs(study['tags']) <= study['span'])
    assert study['tick']==step
v, t = np.arange(9600)[None]%192, np.arange(9600)[None]//192
off=np.zeros_like(phase)
tags=p.tracks(x,phase,study)
assert np.max(abs(tags-r.tracks(x,phase,study)))<1e-12
dx=xyz-p.positions(x,off,study['radii'],v,t).reshape(xyz.shape)
print('phase ablation position RMS mm',np.sqrt((dx**2).sum(-1).mean()))
print('phase ablation ideal track RMS mm',np.sqrt(((tags-p.tracks(x,off,study))**2).mean()))
print('reference equivalence, identity score, fold bounds and clock passed')
PY
