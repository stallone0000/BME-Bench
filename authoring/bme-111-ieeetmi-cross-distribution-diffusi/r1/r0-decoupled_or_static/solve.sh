#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$0")/detector.py" .
sed -i 's/return x, self.response.d, self.response.b, 0, 1./return static(self, x, stage)/' leapCT.py
cat >> leapCT.py <<'PY'


def static(self, x, stage):
    valid = self.data['valid']
    self.gamma = [1.,.8,.6,.5][stage]
    op = lambda z: self.AT(valid*self.A(z))+self.gamma*z
    rhs = self.AT(self.sino_img)+self.gamma*x
    v = self.CG(op,rhs,x.copy(),n_inner=70)
    return v.clip(0,2.5)*self.data['mask'],self.response.d,self.response.b,0,.7
PY
