#!/bin/bash
set -eu
id=bme-104-ieeetmi-landmark-free-preoperative
docker run --rm -i --network none --memory 4g --cpus 2 -v "$PWD/tasks/$id/tests:/frozen:ro" -v "$PWD/tasks/$id/solution:/reference:ro" "bmebench-b-$id:verify" bash -es <<'IN'
cp -r /frozen /tests
bash /reference/solve.sh
cp models/deform.py /tmp/clean.py
for code in 'frame["V"][0,0]+=1' 'return np.nan,np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)' 'return 1.,np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(15)' 'return 1.,np.zeros(3),np.zeros(3),np.zeros(6),np.full(16,4.1)'; do
 sed "/def register/a\        $code" /tmp/clean.py > models/deform.py
 echo "$code"
 bash /tests/test.sh
 test "$(cat /logs/verifier/reward.txt)" = 0.0
 python3 -c 'import json; assert json.load(open("/logs/verifier/results.json"))["counts"]["pass"]==1'
done
IN
