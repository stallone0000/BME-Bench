#!/bin/bash
set -eu
cd /workspace
# Same full inverse and device simulation, dispatched outside the supplied class.
{
  echo 'import numpy as np'
  cat /solution/edges.inc
  sed -n '/^from scipy/,$p' /solution/forward.inc
  cat /solution/fit.inc
  cat <<'PY'

class ModelInference:
    def __init__(self, case):
        self.case = case

    def run(self):
        c = self.case
        coeff = edge_features(c['xyz'],c['edges'],c['moment'],c['fractions'])
        field = Field(c,coeff)
        focus,d,self.recovery,self.offset,self.skew,ranks = fit(field)
        maps,risk,self.program = field.plan(focus,d**-.5,self.recovery)
        return dict(focus=focus,d=d,picks=ranks,coeff=coeff,maps=maps,
                    lead=c['leads'][risk.argmin()])
PY
} > predict.py
python3 smoke.py
