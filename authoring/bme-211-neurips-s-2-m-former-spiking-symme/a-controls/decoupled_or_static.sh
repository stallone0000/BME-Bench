#!/bin/bash
set -eu
sed -i '/# Editable receiver starts here/q' circuit.py
cat >> circuit.py <<'PY'
    def restore(self, record):
        import numpy as np
        a = record['lead']
        u,v,g,k = record['contact']
        y = record['y']
        w = np.isfinite(y).astype(float)
        gram = (a.T*w[:,None,:])@a + 2*np.eye(10)
        b = np.nan_to_num(y)@a * ((u+v)/(v+u*g))
        return np.linalg.solve(gram,b[...,None])[:,:8,0],None

    def propagate(self, record, mean, state):
        return mean[None].repeat(8,axis=0)
PY
