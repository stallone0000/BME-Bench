#!/bin/bash
set -eu
cd /workspace
cp -r /hidden /tests
case "$1" in
nop) ;;
standalone-bypass)
cat > panel.py <<'PY'
import numpy as np
def run(raw):
    x=np.where(raw.alt<0,.5,(raw.alt!=raw.phase[:,None]).astype(float))
    c=np.zeros_like(x)
    c[1:]=abs(np.diff(x,axis=0))
    y=np.zeros(raw.valid.shape+(13,))
    y[...,0]=1
    return x,c,y
PY
python3 -m py_compile panel.py ;;
static)
sed -i '/# EDIT BELOW/q' consistency.py
 sed -i '/# EDIT BELOW/q' inheritance.py
cat >> consistency.py <<'PY'
def measure(panel,means,distances,best):
    return best[:,:,:,:,1,0].min(2).argmin(2)
PY
cat >> inheritance.py <<'PY'
def infer(panel,evidence):
    o=np.where(panel.marker<0,.5,panel.marker)
    c=np.zeros_like(o)
    c[1:]=np.abs(np.diff(o,axis=0))
    return o,c,np.eye(13)[np.where(panel.valid,evidence,0)]
PY
;;
strong|joint)
sed -i '/# EDIT BELOW/q' consistency.py
sed -i '/# EDIT BELOW/q' inheritance.py
sed '/^def infer/,$d' /private/reference.py >> consistency.py
sed -n '/^def infer/,$p' /private/reference.py >> inheritance.py
if [ "$1" = strong ]; then sed -i 's/approx=False/approx=True/' inheritance.py; fi ;;
esac
bash /tests/test.sh
cat /logs/verifier/results.json
