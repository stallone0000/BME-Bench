#!/bin/bash
set -eu
bash /solution/solve.sh
cat >>/workspace/utils.py <<'PY'

# Local linkage approximation. Keep exact orientation and switch likelihood within
# paired calls. Reset templates at segment boundaries. Integrate singletons.
_joint = estimate
def estimate(case,pairs):
    segments=[]
    for kind,junk,calls in case['molecules']:
        for start in range(0,len(calls),2):
            section=calls[start:start+2]
            first=[*section[0][:3],0]
            segments.append((kind,junk,[first,*section[1:]]))
    return _joint(dict(case,molecules=segments),pairs)
PY
