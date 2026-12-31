#!/bin/bash
# usage: run_control.sh <control-name>   (files in b-controls/<name>/ are copied over /workspace)
set -u
B=/data/shared/benchmarks/bme-bench
T=$B/tasks/bme-351-npjdigitalme-scaling-recurrence-aw
C=$B/authoring/bme-351-npjdigitalme-scaling-recurrence-aw/b-controls
name=$1
rm -rf $C/logs/$name; mkdir -p $C/logs/$name
docker rm -f b351-ctl-$name >/dev/null 2>&1
timeout 3000 docker run --rm --name b351-ctl-$name --cpus=2 --memory=4g -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e TORCH_NUM_THREADS=2 \
  --network none -v $T/tests:/tests:ro -v $C/$name:/ctrl:ro -v $C/logs/$name:/logs/verifier \
  bmebench-b-bme-351-npjdigitalme-scaling-recurrence-aw:verify bash -c 'cp -r /ctrl/. /workspace/ 2>/dev/null; if [ -x /ctrl/solve.sh ]; then cd /workspace && bash /ctrl/solve.sh; fi; bash /tests/test.sh' > $C/logs/$name/stdout.log 2>&1
docker rm -f b351-ctl-$name >/dev/null 2>&1
echo "$name reward=$(cat $C/logs/$name/reward.txt)"; grep -E "^(FAIL|TOTAL)" $C/logs/$name/stdout.log | head -40
