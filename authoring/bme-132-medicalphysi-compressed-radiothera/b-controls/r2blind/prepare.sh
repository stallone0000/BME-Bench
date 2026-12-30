#!/bin/bash
set -eu
c=$(dirname "$(realpath "$0")")
t=$(realpath "$c/../../../../tasks/bme-132-medicalphysi-compressed-radiothera")
cd "$c"
for name in archived strong static standalone-bypass crash nan shape; do
 mkdir -p "$name/engine"
 cp "$t"/environment/engine/*.py "$name/engine/"
done
cat "$t/tests/factors.prefix" ../r1/weighted.inc > archived/engine/factors.py
cat "$t/tests/optimization.prefix" ../r1/optimization.inc > archived/engine/optimization.py
cat >standalone-bypass/engine/optimization.py <<'PY'
import numpy as np
class Optimization:
    def __init__(self,case):
        self.case = case
    def plan(self,S,H,W):
        return np.linalg.lstsq((S.toarray()+H@W)[self.case['region']==0],
            np.full((self.case['region']==0).sum(),self.case['rx']/self.case['fractions']),rcond=.01)[0].clip(0,self.case['cap'])
PY
python3 -c 'compile(open("standalone-bypass/engine/optimization.py").read(),"optimization.py","exec")'
sed -i 's/np.zeros(S.shape\[1\])/np.full(S.shape[1],.70*self.case["rx"]\/self.case["fractions"])/' static/engine/optimization.py
sed -i 's/return np.zeros(S.shape\[1\])/raise RuntimeError()/' crash/engine/optimization.py
sed -i 's/np.zeros(S.shape\[1\])/np.full(S.shape[1],np.nan)/' nan/engine/optimization.py
sed -i 's/np.zeros(S.shape\[1\])/np.ones((1,S.shape[1]))/' shape/engine/optimization.py
for module in factors optimization; do cat "$t/tests/$module.prefix" "$module.inc" >strong/engine/$module.py; done
