#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=bme-124-iros-cressim-mpm-a-material-point
docker run --rm -i --network none --cpus 2 --memory 3g -v "$PWD/../../../../tasks/$id/tests:/tests:ro" bmebench-b-$id:verify bash -ec '
sed -i "/^\\/\\/ Extension point/,\$d" core/{constitutive_models,mpm_rigid_contact}.h
cat /tests/reference.inc >> operators.cpp
cp /tests/observer.cpp .
bash build.sh
python3 -B -' > transfer.json <<'PY'
import sys,json,subprocess
sys.path.insert(0,'/tests')
import grade
out=[]
for i in range(12):
 d=json.load(open('/tests/%d.json'%i))
 def run(p):
    return list(map(float,subprocess.check_output(['./bench'],input=(d['replay']+' '.join(map(str,p))+'\n').encode()).split()))
 assert run(grade.mid)==d['mid'] and run(d['target'])==d['truth']
 out.append(grade.scores(d,d['cal'],d['phase'],run(d['cal'])))
print(json.dumps(out))
PY
