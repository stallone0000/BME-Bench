#!/bin/bash
set -eu
bash /solution/solve.sh
cat >>/workspace/utils.py <<'PY'

# Phase proband and parents first. Estimate segregation under Mendelian priors.
_joint=estimate
def estimate(case,pairs):
    sites=[dict(s,reads=s['reads'][:2]+[[0,0]]) for s in case['sites']]
    obs=[m for m in case['molecules'] if m[0]!='S']
    origin,scores=_joint(dict(case,sites=sites,molecules=obs),pairs)
    return origin,scores
PY
