#!/bin/bash
set -eu
cd /workspace
cp -r /hidden /tests
sed -i '/# EDIT BELOW/q' consistency.py
echo 'def measure(panel,means,distances,best): return means' >> consistency.py
for fault in crash nan mask shape; do
sed -i '/# EDIT BELOW/q' inheritance.py
cat >> inheritance.py <<PY
def infer(panel,evidence):
    o=np.full(panel.marker.shape,.5)
    c=np.zeros_like(o)
    v=np.zeros(panel.valid.shape+(13,))
    v[...,0]=1
    if '$fault'=='crash': raise RuntimeError('deliberate failure')
    if '$fault'=='nan': o[0,0,0]=np.nan
    if '$fault'=='mask': v[~panel.valid]=np.eye(13)[1]
    if '$fault'=='shape': return o[:-1],c,v
    return o,c,v
PY
echo "$fault"
bash /tests/test.sh
test "$(cat /logs/verifier/reward.txt)" = 0.0
python3 -c "import json; assert json.load(open('/logs/verifier/results.json'))['counts']['fail']==78"
done
