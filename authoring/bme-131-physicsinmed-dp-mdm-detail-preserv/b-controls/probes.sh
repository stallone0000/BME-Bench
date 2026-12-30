#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
docker run -i --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/hidden:ro" bmebench-b-$id:verify bash -es <<'IN'
cp -r /hidden /tests
cp sampling.py /tmp/base
for code in 'raise RuntimeError("probe")' 'return image*np.nan' 'print("probe"); return image' 'return image[:-1]'; do
    sed "s/^        return image$/        $code/" /tmp/base > sampling.py
    /tests/test.sh
    python3 -c 'import json; r=json.load(open("/logs/verifier/results.json")); assert float(open("/logs/verifier/reward.txt").read())==0 and r["counts"]["pass"]==0; print(r["counts"],r["cases"][0]["failures"][0][-80:])'
done
IN
