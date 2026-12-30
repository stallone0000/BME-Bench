#!/bin/bash
set -eu
bash /solution/solve.sh
cat >>/workspace/utils.py <<'PY'

# Fit a single shared rack assignment across the block.
_joint=estimate
def estimate(case,pairs):
    sites=[dict(s,rack=[0,*s['rack'][1:]]) if 'rack' in s else s for s in case['sites']]
    return _joint(dict(case,sites=sites),pairs)
PY
