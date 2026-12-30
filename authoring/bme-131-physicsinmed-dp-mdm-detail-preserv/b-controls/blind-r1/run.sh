#!/bin/bash
set -eu
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=$PWD/authoring/$id/b-controls/blind-r1
mkdir -p "$b/results/$1"
docker run --rm --network none --cpus 2 --memory 4g -v "$PWD/tasks/$id/tests:/source:ro" -v "$b/$1:/solution:ro" -v "$b/results/$1:/logs/verifier" bmebench-b-$id:verify bash -ec 'cp -r /source /tests; sh /solution/solve.sh; bash /tests/test.sh; cat /logs/verifier/reward.txt'
