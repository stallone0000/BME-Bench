#!/bin/bash
set -eu
cat >>vn_g.py <<'PY'

def register(case):
    level = case["level"]
    group = np.where(level < 3, -1, np.where(level==3, np.arange(len(level)), case["parent"]))
    r = np.log(case["radius"])
    js = 4 + np.arange(32) + np.arange(-3,4)[:,None]
    loss = np.var(r[:,0,4:36][:,None] - r[:,1,js],axis=2)
    out = np.zeros(len(r),dtype=int)
    for g in np.unique(group):
        out[group==g] = loss[group==g].sum(0).argmin()-3
    return out
PY
cat /controls/field.inc >>scores.py
