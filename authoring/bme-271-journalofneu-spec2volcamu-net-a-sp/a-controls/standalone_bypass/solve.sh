#!/bin/bash
set -eu
# A standalone dual ridge predictor connected directly to Reconstruction.
python3 - <<'PY'
from pathlib import Path
p = Path('model.py')
s = p.read_text()
s = s[:s.index('        activity, response = self.encoder')] + """        X = np.nan_to_num(power).astype(float)
        X -= X.mean(axis=2,keepdims=True)
        D = np.einsum('es,sf->sef',lead,spectra-spectra.mean(1,keepdims=True))
        a = np.einsum('net,er->nrt',X.reshape(len(X),-1,10),np.linalg.pinv(D.reshape(6,-1))).clip(-2,2)
        X = X.reshape(len(X),-1)
        X -= X.mean(0)
        K = X@X.T
        m = len(paired)
        Y = paired.reshape(m,-1).astype(float)
        alpha = np.linalg.solve(K[:m,:m]+np.eye(m)*np.trace(K[:m,:m])*.1/m,Y)
        V = (K[m:,:m]@alpha).reshape(-1,*mask.shape)
        coeff = V[:,mask]@np.linalg.pinv(atlas[:,mask])
        return a,coeff.clip(-4,4),V
"""
p.write_text(s)
PY
python3 smoke.py
