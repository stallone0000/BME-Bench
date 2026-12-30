#!/bin/bash
set -eu
id=bme-132-medicalphysi-compressed-radiothera
base=$PWD/authoring/$id
b=$base/b-controls/r1
for role in "$@"; do
 docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/hidden:ro" -v "$b:/controls:ro" -v "$base/round0/weighted_completion:/old:ro" bmebench-b-$id:verify bash -ec '
 cp -r /hidden /tests
 case "$1" in
 standalone-bypass) echo "import numpy as np
class Optimization:
 def __init__(self,c): self.case=c
 def plan(self,S,H,W): return np.ones(W.shape[1])" >engine/optimization.py; python3 -m py_compile engine/optimization.py;;
 archived) bash /old/solve.sh;;
 static) sed -i "s/np.zeros(S.shape\[1\])/np.full(S.shape[1],.9*self.case[\"rx\"]\/self.case[\"fractions\"])/" engine/optimization.py;;
 weighted) cat /tests/factors.prefix /controls/weighted.inc >engine/factors.py; cat /tests/optimization.prefix /controls/optimization.inc >engine/optimization.py;;
 strong) for f in factors optimization; do cat /tests/$f.prefix /controls/$f.inc >engine/$f.py; done;;
 crash|nan|shape) sed -i "/return np.zeros/,$ d" engine/optimization.py
 case "$1" in
 crash) echo "        raise RuntimeError()" ;;
 nan) echo "        return np.full(S.shape[1],np.nan)" ;;
 shape) echo "        return np.ones((1,S.shape[1]))" ;;
 esac >>engine/optimization.py;;
 esac
 /tests/test.sh
 cat /logs/verifier/reward.txt >&2
 cat /logs/verifier/results.json' _ "$role" > "$b/$role.json" 2>"$b/$role.log"
done
